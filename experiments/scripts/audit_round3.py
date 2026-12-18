"""Audit published round-three layouts and output checks using just the standard library."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median

from audit_round2 import check_buffers
from common import EXPERIMENTS

DATA = EXPERIMENTS / "round3"
BUDGET = 196352


def read(path: Path) -> list:
    with path.open() as f:
        rows = list(map(json.loads, f))
    assert rows[0]["kind"] == "run" and rows[-1]["kind"] == "end"
    return rows


def check_status(row: dict) -> None:
    if row["status"] == "fits":
        assert 0 < row["live"] <= row["peak"] <= BUDGET
        if "buffers" in row:
            check_buffers(row)
        if row.get("origins"):
            assert re.fullmatch(r"[0-9a-f]{64}", row["source_sha256"])
    elif row["status"] == "error":
        assert "Overlapping fixed UB buffers" in row["error"]
    else:
        assert row["status"] == "capacity" and row["attempted"] >= row["live"] > BUDGET


def audit_scan(path: Path, replay: bool = True) -> dict:
    rows = read(path)
    assert rows[0]["budget"] == BUDGET and rows[-1]["cases"] == len(rows) - 2 == 373
    assert rows[0].get("dma", False) is (not replay)
    prior = {tuple(r["args"]): r for r in read(EXPERIMENTS / "research/quant.jsonl")[1:-1]}
    plain = [] if replay else read(DATA / "scan.jsonl")
    groups = defaultdict(dict)
    for index, row in enumerate(rows[1:-1], 1):
        group, args = row["group"], tuple(row["args"])
        key = row["family"], args
        assert row["kind"] == "layout" and key not in groups[group]
        a, b = row["original"], row["split"]
        if plain:
            previous = plain[index]
            for field in ("group", "family", "args", "original"):
                assert row[field] == previous[field], (index, field)
            prev = previous["split"]
            if b != prev:
                assert row["family"] == "quant_norm"
                assert b.get("peak", b.get("attempted")) < prev.get("peak", prev.get("attempted"))
                if b["status"] == "fits":
                    assert sorted(b["origins"].values()) == [
                        "in0_ub",
                        "in1_ub",
                        "tmp_fp32",
                        "tmp_fp32",
                    ]
        for side in (a, b):
            check_status(side)
        if a["status"] == "fits":
            assert b["status"] == "fits" and b["peak"] <= a["peak"]
        elif a["status"] == "error":
            assert a == b and row["family"] == "flash"
        if b["status"] == "fits":
            assert bool(b.get("origins")) == (a.get("peak", BUDGET + 1) > b["peak"])
        if group == "replay" and replay:
            hand = prior.pop(args)
            for x, y in ((a, hand["original"]), (b, hand["manual"])):
                for field in ("status", "live", "peak", "attempted"):
                    assert x.get(field) == y.get(field), (key, field)
        groups[group][key] = (a, b)
    assert not replay or not prior
    assert {k: len(v) for k, v in groups.items()} == {"examples": 248, "replay": 32, "extra": 93}
    assert len({family for family, _ in groups["examples"]}) == 16
    assert set(groups["extra"]) == {
        ("quant_norm", (m, 3 * w, m, 3 * w, m, w, 1e-6, "float16"))
        for m in (16, 32, 64)
        for w in range(64, 1025, 32)
    }
    result = {}
    for name, layouts in groups.items():
        old = sum(a["status"] == "fits" for a, b in layouts.values())
        new = sum(b["status"] == "fits" for a, b in layouts.values())
        gains = [
            100 * (1 - b["peak"] / a["peak"])
            for a, b in layouts.values()
            if "peak" in a and b["peak"] < a["peak"]
        ]
        recovered = [
            args[:2] + args[4:6]
            for (_, args), (a, b) in layouts.items()
            if "peak" not in a and "peak" in b
        ]
        assert new == old + len(recovered)
        result[name] = dict(
            cases=len(layouts),
            baseline=old,
            fits=new,
            smaller=len(gains),
            median_pct=round(median(gains), 3),
            recovered=recovered,
        )
    return result


def check_dma(shape: tuple, variants: dict) -> None:
    m, n, width = shape
    required = {"original", "split", "dma", "dma_off"}
    assert required <= variants.keys(), (shape, required - variants.keys())
    if variants["split"]["status"] == "capacity":
        required.add("manual" if n == width else "serial")
    assert set(variants) == required, (shape, required ^ variants.keys())
    original, plain, dma, off = (variants[v] for v in ("original", "split", "dma", "dma_off"))
    assert dma["peak"] < plain.get("peak", plain.get("attempted"))
    assert sorted(dma["origins"].values()) == ["in0_ub", "in1_ub", "tmp_fp32", "tmp_fp32"]
    assert dma["compiler_flags"] == ["-O2"]
    assert off["compiler_flags"] == ["-O2", "--cce-auto-sync=off"]
    for k in ("source_sha256", "buffers", "peak", "live", "origins", "events", "barriers"):
        assert dma[k] == off[k], (shape, k)
    assert dma["binary_sha256"] != off["binary_sha256"]
    if plain["status"] == "capacity":
        assert original["status"] == "capacity"
        if n == width:
            assert dma["peak"] == variants["manual"]["peak"]
        else:
            assert "in1_ub" not in variants["serial"]["buffers"]
            assert dma["peak"] < variants["serial"]["peak"]
    else:
        assert plain["origins"] and plain["peak"] < original.get("peak", BUDGET + 1)
    if m == 16 and n > width == 1024:
        assert (original["live"], plain["live"], dma["peak"]) == (219808, 207520, 187040)
    for key in ("in0_ub", "in1_ub"):
        assert dma["buffers"][key][1] == m * width  # half the rows, two bytes per element


def audit_device(path: Path, suite: str) -> dict:
    rows = read(path)
    assert rows[0].get("suite", "qwen") == suite  # First Qwen archive predates the suite flag.
    assert rows[0]["budget"] == BUDGET and rows[0]["seeds"] == 101
    kernels, checks = defaultdict(dict), {}
    for r in rows[1:-1]:
        shape = tuple(r["shape"])
        if r["kind"] == "kernel":
            assert r["variant"] not in kernels[shape]
            kernels[shape][r["variant"]] = r
            check_status(r)
            if r["status"] == "fits":
                for key in ("source_sha256", "binary_sha256"):
                    assert re.fullmatch("[a-f0-9]{64}", r[key])
                for new, old in r["origins"].items():
                    assert r["buffers"][new][1] == r["buffers"][old][1]
        else:
            assert r["kind"] == "checks" and shape not in checks
            assert r["seeds"] == 101 and r["bitwise"] is True
            assert re.fullmatch("[a-f0-9]{64}", r["sha256"])
            checks[shape] = r
    assert (
        kernels.keys() == checks.keys()
        and len(checks) == {"qwen": 1, "quant": 12, "dma": 15}[suite]
    )
    if suite == "dma":
        expected = {
            (m, n, n)
            for m, n in ((16, 1024), (16, 1088), (32, 512), (32, 576), (64, 256), (64, 288))
        }
        expected.update((16, t * 1024, 1024) for t in range(2, 6))
        expected.update(
            {(32, 1024, 512), (64, 512, 256), (16, 1792, 896), (16, 1920, 960), (32, 896, 448)}
        )
        assert checks.keys() == expected
    for shape, variants in kernels.items():
        assert {"original", "split"} <= variants.keys()
        a, b = variants["original"], variants["split"]
        assert not a.get("origins")
        if suite == "dma":
            check_dma(shape, variants)
        else:
            assert b["origins"] and b["peak"] < a.get("peak", BUDGET + 1)
        if suite == "qwen":
            assert (a["peak"], b["peak"], variants["manual"]["peak"]) == (2336, 1824, 1824)
            assert b["buffers"]["scratch"] == b["buffers"]["gate"]
            assert b["buffers"]["scratch_ubv1"] == b["buffers"]["scale"]
            assert checks[shape]["cpu_max_abs"] <= 0.002
        elif suite == "quant":
            if shape[1] in (1920, 2880, 4800):
                assert a["live"] == 206368 and b["peak"] == variants["manual"]["peak"] == 194848
                assert set(variants) == {"original", "split", "manual"}
            else:
                assert a["status"] == "fits" and set(variants) == {"original", "split"}
        if suite != "qwen":
            check = checks[shape]
            assert check["max_sum_error"] == 0 and check["max_int_error"] <= 1
            assert 0 <= check["max_midpoint_distance"] < 1e-4
    result = dict(shapes=len(checks), pairs=sum(c["seeds"] for c in checks.values()))
    if suite != "qwen":
        result.update(
            changed=sum(c["cpu_int8_changed"] for c in checks.values()),
            int8=sum(m * n * 101 for m, n, _ in checks),
            max_scale=max(c["max_scale_error"] for c in checks.values()),
        )
    return result


def audit_traces(path: Path) -> None:
    expected = json.loads((DATA / "stress.json").read_text())
    rows = read(path)
    assert sha256(path.read_bytes()).hexdigest() == expected["sha256"]
    assert len(rows) == expected["cases"] + 2 and rows[0]["seed"] == expected["seed"]
    savings, totals = {}, defaultdict(int)
    for i, row in enumerate(rows[1:-1]):
        a, b = row["original"], row["split"]
        assert i == row["index"] and a["reads"] == b["reads"] and a["bound"] == b["bound"]
        for side in (a, b):
            assert 0 < side["bound"] <= side["live"] <= side["peak"] <= BUDGET
        assert b["peak"] <= a["peak"] and bool(b["added"]) == (b["peak"] < a["peak"])
        if b["added"]:
            savings[i] = 100 * (1 - b["peak"] / a["peak"])
        totals["loops"] += row["loops"]
        for k in ("conflicts", "added", "reads"):
            totals[k] += b[k]
    assert sorted(savings) == expected["improved_indices"]
    assert median(savings.values()) == expected["median_improved_percent"]
    assert len(savings) == expected["improved"]
    for k, v in totals.items():
        assert v == expected[k] == rows[-1][k]


def audit_page(path: Path) -> None:
    """Check all static reference spans and their link to the measured kernels."""
    text = path.read_text()
    payload = text.split('<script id="trace" type="application/json">')[1].split("</script>")[0]
    data = json.loads(payload)
    assert data["budget"] == BUDGET
    for example, suite in (("qwen", "qwen"), ("quant", "dma")):
        group = data[example]
        assert set(group) == (
            {"original", "split"} if suite == "qwen" else {"original", "split", "dma"}
        )
        rows = [r for r in read(DATA / f"{suite}.jsonl") if r["kind"] == "kernel"]
        if suite == "dma":
            edge = {r["variant"]: r for r in rows if r["shape"] == [16, 2048, 1024]}
            assert data["boundary"] == [
                edge["original"]["live"],
                edge["split"]["live"],
                edge["dma"]["peak"],
            ]
            rows = [r for r in rows if r["shape"] == [16, 1792, 896]]
        measured = {r["variant"]: r for r in rows}
        for name, plan in group.items():
            for key in ("origins", "buffers", "peak", "events", "barriers"):
                assert plan[key] == measured[name][key]
            refs = defaultdict(list)
            restored = []
            for idx, (phase, op, variables) in enumerate(plan["ops"], 1):
                for variable in variables:
                    refs[variable].append(idx)
                restored.append([phase, op, [plan["origins"].get(v, v) for v in variables]])
            assert len(restored) == (26 if example == "qwen" else 47)
            assert restored == group["original"]["ops"]
            assert refs.keys() == plan["buffers"].keys()
            # For these examples the plotted first/last reference rectangles
            # must never intersect both in instruction index and in bytes.
            prior = []
            for v, indices in refs.items():
                start, size = plan["buffers"][v]
                for a, end, lo, hi in prior:
                    assert (
                        end <= start or start + size <= a or hi < indices[0] or indices[-1] < lo
                    ), (example, name, v)
                prior.append((start, start + size, indices[0], indices[-1]))


def audit_decoder(path: Path) -> dict:
    rows = read(path)
    assert rows[0]["budget"] == BUDGET and rows[0]["capacity"] == 512
    assert rows[0]["block"] == 8 and rows[0]["delta_rows"] == 16
    assert len(rows) == 14
    assert rows[3] == dict(kind="model", layers=24, delta_layers=18)
    known = read(DATA / "qwen.jsonl")
    for kernel, policy, variant in zip(rows[1:3], ("base", "split"), ("original", "split")):
        assert kernel["kind"] == "kernel" and kernel["policy"] == policy
        reference = next(r for r in known if r.get("variant") == variant)
        assert kernel["args"] == reference["shape"]
        for field in ("peak", "live", "source_sha256"):
            assert kernel[field] == reference[field]
    tokens = calls = agree = 0
    max_abs = 0
    for i, name in enumerate(("long-en", "eos-en", "real-zh")):
        a, b, check = rows[4 + 3 * i : 7 + 3 * i]
        assert a["kind"] == b["kind"] == "device" and check["kind"] == "check"
        assert a["case"] == b["case"] == check["case"] == name
        assert {a["policy"], b["policy"]} == {"base", "split"}
        assert {k: v for k, v in a.items() if k != "policy"} == {
            k: v for k, v in b.items() if k != "policy"
        }
        steps = len(a["tokens"])
        assert 0 < steps <= check["planned_tokens"] and check["bitwise"] is True
        assert steps == check["planned_tokens"] or a["tokens"][-1] == 248044
        assert a["logits_shape"] == [steps, 248320] and re.fullmatch(
            r"[0-9a-f]{64}", a["logits_sha256"]
        )
        assert a["prefill"]["position"] == len(check["input_ids"]) - 1
        assert a["final"]["position"] == a["prefill"]["position"] + steps
        assert a["calls"] == 18 * a["final"]["position"]
        for stage in ("prefill", "final"):
            for key in ("history", "recurrent", "keys", "values"):
                assert re.fullmatch(r"[0-9a-f]{64}", a[stage][key])
        assert check["cpu_agree"] == (a["tokens"] == check["cpu_ids"])
        agree += int(check["cpu_agree"])
        tokens += steps
        calls += a["calls"]
        max_abs = max(max_abs, check["cpu_max_abs"])
    return dict(tokens=tokens, calls_per_policy=calls, cpu_agree=agree, max_abs=max_abs)


def audit_experiments() -> None:
    """Rebuild the fixed-address proofs, four timing summaries and broadcast page."""
    import gzip

    import audit_broadcast_sources
    import audit_split_tiles
    import audit_ub_holes
    import check_vector_rms
    import scan_vector_broadcast
    import view_split_tiles

    proofs = audit_ub_holes.audit()
    assert sum(r["single"] > BUDGET for r in proofs) == 3
    print("Fixed-address bounds", len(proofs))
    for name in ("timing", "rows"):
        folder = DATA / name
        stats = audit_split_tiles.audit(audit_split_tiles.evidence(folder))
        assert stats == json.loads((folder / "summary.json").read_text())
        print(name, stats["kernel_count"], "kernels", stats["tasks"], "device tasks")

    scan = DATA / "vector-scan.jsonl"
    inventory = scan_vector_broadcast.audit(scan)
    assert inventory["generated"] == 227 and sum(inventory["selected"].values()) == 180
    print("Broadcasts", inventory["totals"])
    print("RMSNorm", check_vector_rms.audit(DATA / "vector-rms.jsonl", scan))
    records = audit_broadcast_sources.index()
    sources = json.loads(gzip.decompress(audit_broadcast_sources.ARCHIVE.read_bytes()))
    audit_broadcast_sources.audit(records, sources)
    assert len(records) == 88 and len(sources) == 76
    assert len({r["binary_sha256"] for r in records.values()}) == len(sources)
    assert len({(r["source_sha256"], r["binary_sha256"]) for r in records.values()}) == len(sources)
    print("Verified", len(sources), "sources in", len(records), "measurement arms")
    # The chart rebuilds both broadcast summaries from the individual batches.
    view_split_tiles.verify_page()
    for name in ("vector-columns", "vector-rows"):
        with gzip.open(DATA / name / "tiles-prep.jsonl.gz") as f:
            assert json.loads(f.readline())["library_sha256"] == read(scan)[0]["library_sha256"]
        stats = json.loads((DATA / name / "summary.json").read_text())
        print(name, stats["kernel_count"], "kernels", stats["tasks"], "device tasks")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, help="Also check the full local stress replay")
    parser.add_argument(
        "--all", action="store_true", help="Include all published timing and code audits"
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Keep assertions enabled")
    scan = audit_scan(DATA / "scan.jsonl")
    assert [scan[g]["fits"] for g in ("examples", "replay", "extra")] == [221, 20, 49]
    print("Scan", scan)
    dma = audit_scan(DATA / "dma-scan.jsonl", replay=False)
    assert [dma[g]["fits"] for g in ("examples", "replay", "extra")] == [227, 22, 53]
    print("DMA scan", dma)
    for suite in ("qwen", "quant", "dma"):
        print(suite, audit_device(DATA / f"{suite}.jsonl", suite))
    audit_page(DATA / "addresses.html")
    print("Decoder", audit_decoder(DATA / "decoder.jsonl"))
    if args.traces:
        audit_traces(args.traces)
        print("Validated all 2048 stress records")
    if args.all:
        audit_experiments()


if __name__ == "__main__":
    main()
