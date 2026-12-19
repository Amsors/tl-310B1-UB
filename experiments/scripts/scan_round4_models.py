"""Replay real TileLang model specializations without weights or device launches."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from audit_round4 import HASH, header
from common import Records
from round4_cases import ARMS, BASE, BUDGET, DATA, read

MANIFEST = DATA / "model-cases.json"


def cases():
    for group, entry in json.loads(MANIFEST.read_text()).items():
        for factory, args in entry["calls"]:
            yield group, factory, tuple(args)


def run(folder):
    import tilelang
    from tilelang import tvm
    from tilelang.transform.pass_config import process_default_pass_config
    from ub_transfer import bert, classifier, resnet

    from bench_ub import CASES, init_bytes
    from scan_round4 import config
    from scan_ub import capture_input

    records = Records(folder / "models.jsonl")
    records.add(
        "run",
        library_sha256=sha256(Path(tilelang._LIB_PATH).read_bytes()).hexdigest(),
        manifest=sha256(MANIFEST.read_bytes()).hexdigest(),
        budget=BUDGET,
        base=BASE,
        arms=ARMS,
        auto_sync=True,
    )
    for group, name, args in cases():
        if group == "Qwen":
            assert CASES[name].args == args
            factory = CASES[name].factory
        else:
            module = bert if group == "BERT-Tiny" else resnet
            factory = getattr(module if hasattr(module, name) else classifier, name)
        opts = process_default_pass_config("ascendc", factory.__jit_impl__.pass_configs)
        opts["tl.ascend_auto_sync"] = True
        prim = factory.__wrapped__(*args)
        before, _ = capture_input(prim, opts)
        ((_, func),) = before.functions_items()
        ops = Counter()

        def count(node):
            call = node.value
            if isinstance(call, tvm.tir.Call) and hasattr(call.op, "name"):
                ops[call.op.name] += 1
            return node

        tvm.tir.stmt_functor.ir_transform(func.body, None, count, ["tir.Evaluate"])
        variants = {}
        for arm in ("r3", "both"):
            with tvm.transform.PassContext(opt_level=3, config=config(opts, arm)):
                after = tilelang.transform.AscendMemoryPlanning()(before)
                artifact = tilelang.lower(prim, target="ascendc", platform="M300")
            ((_, planned),) = after.functions_items()
            attrs = planned.attrs
            peak = int(attrs["tl.ascend_ub_bytes"])
            live = int(attrs["tl.ascend_ub_live_bytes"])
            source = artifact.kernel_source
            ((_, lowered),) = artifact.device_mod.functions_items()
            assert int(lowered.attrs["tl.ascend_ub_bytes"]) == peak
            if peak:
                assert init_bytes(source) == peak
            else:
                assert "ascend_ub.GetWithOffset" not in source
            if arm == "r3":
                ref = planned
            else:
                tvm.ir.assert_structural_equal(ref, planned)
            variants[arm] = dict(
                peak=peak,
                live=live,
                versions=len(attrs.get("tl.ascend_ub_split_origins", {})),
                fused=int(attrs.get("tl.ascend_ub_fused_muls", 0)),
                source=sha256(source.encode()).hexdigest(),
            )
        assert variants["r3"] == variants["both"]
        records.add(
            "model",
            group=group,
            factory=name,
            args=args,
            broadcasts=ops["tl.ascend_broadcast"],
            variants=variants,
        )
        print(group, name, args, peak)
    records.add("end")


def audit_models(folder, library=None):
    rows = read(folder / "models.jsonl")
    header(rows[0])
    assert rows[0]["manifest"] == sha256(MANIFEST.read_bytes()).hexdigest()
    archived = folder / MANIFEST.name
    if archived.exists():
        assert archived.read_bytes() == MANIFEST.read_bytes()
    assert rows[0]["auto_sync"] is True
    if library:
        assert rows[0]["library_sha256"] == library
    manifest = list(cases())
    assert len(manifest) == len(set(manifest)) == len(rows) - 2 == 73
    result = defaultdict(Counter)
    for (group, name, args), row in zip(manifest, rows[1:-1]):
        assert row["kind"] == "model" and row["group"] == group and row["factory"] == name
        assert tuple(row["args"]) == args
        info = row["variants"]["both"]
        assert info == row["variants"]["r3"] and HASH.fullmatch(info["source"])
        assert 0 <= info["live"] <= info["peak"] <= BUDGET and not info["fused"]
        assert row["broadcasts"] >= 0
        result[group].update(
            cases=1,
            with_ub=int(info["peak"] > 0),
            broadcasts=row["broadcasts"],
            with_splits=int(info["versions"] > 0),
        )
    return dict(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=DATA)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Keep assertions enabled")
    if args.run:
        run(args.folder)
    print(json.dumps(audit_models(args.folder), indent=2))
