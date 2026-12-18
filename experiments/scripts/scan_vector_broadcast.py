"""Re-emit both M300 broadcast implementations from each feasible example's identical IR."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re

from audit_round3 import BUDGET, DATA, read
from common import Records


def digest(s: str) -> str:
    return sha256(s.encode()).hexdigest()


def layouts():
    return [r for r in read(DATA / "dma-scan.jsonl") if r.get("group") == "examples"]


def scan(output: Path) -> None:
    import tilelang
    from tilelang import tvm
    from tilelang.engine.lower import device_codegen

    from bench_ub_split import DMA, SPLIT
    from scan_ub import example, options

    records = Records(output)
    rows = layouts()
    records.add(
        "run",
        cases=len(rows),
        library_sha256=sha256(Path(tilelang._LIB_PATH).read_bytes()).hexdigest(),
    )
    for i, row in enumerate(rows):
        layout = row["split"]
        if layout["status"] != "fits":
            continue
        family = row["family"]
        prim, cfg = example(family, tuple(row["args"]))
        opts = options({**cfg, SPLIT: True, DMA: True}, "loop", BUDGET)
        with tvm.transform.PassContext(opt_level=3, config=opts):
            try:
                lowered = tilelang.lower(prim, target="ascendc", platform="M300")
            except tvm.error.TVMError as exc:
                # Planning alone does not guarantee subsequent code generation.
                records.add(
                    "lower_error", index=i, family=family, message=str(exc).splitlines()[-1]
                )
                continue
        ((_, func),) = lowered.device_mod.functions_items()
        assert int(func.attrs["tl.ascend_ub_bytes"]) == layout["peak"]
        default = lowered.kernel_source
        if "source_sha256" in layout:
            assert digest(default) == layout["source_sha256"]
        opts["tl.ascend_ub_vector_broadcast"] = True
        with tvm.transform.PassContext(opt_level=3, config=opts):
            enabled = device_codegen(lowered.device_mod, func.attrs["target"], "M300").get_source()
        assert default == enabled.replace(
            "tl::ascend::M300VectorBroadcast<", "tl::ascend::Broadcast<"
        )
        prefix = "tl::ascend::M300VectorBroadcast<float, 2, "
        records.add(
            "source",
            index=i,
            family=family,
            broadcasts=default.count("tl::ascend::Broadcast<"),
            axis0=enabled.count(prefix + "0, false>"),
            axis1=enabled.count(prefix + "1, false>"),
            scalar=digest(default),
            vector=digest(enabled),
        )
        if i % 25 == 0:
            print(i, family, flush=True)
    records.add("end")


def audit(path: Path) -> dict:
    rows, results = layouts(), read(path)
    assert results[0]["cases"] == len(rows) == 248
    assert re.fullmatch("[0-9a-f]{64}", results[0]["library_sha256"])
    expected = [i for i, r in enumerate(rows) if r["split"]["status"] == "fits"]
    assert [r["index"] for r in results[1:-1]] == expected and len(expected) == 227
    generated, seen, selected, errors = Counter(), Counter(), Counter(), Counter()
    totals = Counter()
    for row in results[1:-1]:
        base = rows[row["index"]]
        family = base["family"]
        assert family == row["family"]
        if row["kind"] == "lower_error":
            assert row["message"]
            errors[family] += 1
            continue
        assert row["kind"] == "source"
        generated[family] += 1
        assert all(type(row[k]) is int and row[k] >= 0 for k in ("broadcasts", "axis0", "axis1"))
        assert all(re.fullmatch("[0-9a-f]{64}", row[k]) for k in ("scalar", "vector"))
        n = row["axis0"] + row["axis1"]
        assert 0 <= n <= row["broadcasts"]
        assert (row["scalar"] != row["vector"]) == bool(n)
        if "source_sha256" in base["split"]:
            assert row["scalar"] == base["split"]["source_sha256"]
        if row["broadcasts"]:
            seen[family] += 1
        if n:
            selected[family] += 1
        totals.update({k: row[k] for k in ("broadcasts", "axis0", "axis1")})
    return dict(
        generated=sum(generated.values()),
        errors=errors,
        seen=seen,
        selected=selected,
        totals=totals,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Re-run lowering and codegen to a fresh file")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Keep assertions enabled")
    if args.output:
        scan(args.output)
    print(audit(args.output or DATA / "vector-scan.jsonl"))
