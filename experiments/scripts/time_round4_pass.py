"""Measure just AscendMemoryPlanning on the same pre-pass IR in both arms."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import median, quantiles
from time import perf_counter_ns

from audit_round4 import audit_scan
from common import Records
from round4_cases import DATA, read

SEED = 4104
REPEATS = 11
ARMS = ("r3", "both")


def cases(scan):
    samples = [
        r for r in scan[1:-1] if r["group"] == "examples" and r["arms"]["r3"]["status"] == "fits"
    ]
    assert len(samples) == 227
    rng = random.Random(SEED)
    rng.shuffle(samples)
    for sample in samples:
        yield sample, [rng.sample(ARMS, len(ARMS)) for _ in range(REPEATS + 1)]


def run(folder):
    import tilelang
    from tilelang import tvm

    from scan_round4 import config
    from scan_ub import capture_input, example

    scan = read(folder / "scan.jsonl")
    sha = sha256(Path(tilelang._LIB_PATH).read_bytes()).hexdigest()
    assert sha == scan[0]["library_sha256"]
    records = Records(folder / "pass.jsonl")
    records.add("run", seed=SEED, repeats=REPEATS, library_sha256=sha)
    planner = tilelang.transform.AscendMemoryPlanning()
    for i, (sample, orders) in enumerate(cases(scan), 1):
        family, args = sample["family"], tuple(sample["args"])
        prim, cfg = example(family, args)
        before, _ = capture_input(prim, cfg)
        original = tvm.ir.structural_hash(before)
        flags = {arm: config(cfg, arm) for arm in ARMS}
        durations = []
        signatures = {}
        for order in orders:
            pair = {}
            for arm in order:
                with tvm.transform.PassContext(opt_level=3, config=flags[arm]):
                    start = perf_counter_ns()
                    after = planner(before)
                    pair[arm] = perf_counter_ns() - start
                ((_, func),) = after.functions_items()
                attrs = func.attrs
                expected = sample["arms"][arm]
                assert int(attrs["tl.ascend_ub_bytes"]) == expected["peak"]
                assert int(attrs["tl.ascend_ub_live_bytes"]) == expected["live"]
                addresses = sorted((v.name, int(x)) for v, x in attrs["address_map"].items())
                key = (tvm.ir.structural_hash(func.body), addresses)
                assert signatures.setdefault(arm, key) == key
                del after
            durations.append(pair)
        assert tvm.ir.structural_hash(before) == original
        identical = signatures["r3"] == signatures["both"]
        assert identical == (sample["arms"]["r3"]["peak"] == sample["arms"]["both"]["peak"])
        records.add("measure", family=family, args=args, identical=identical, times_ns=durations)
        if i % 20 == 0:
            print("Measured", i, "configurations", flush=True)
    records.add("end")


def audit_pass(folder):
    _, library, _ = audit_scan(folder / "scan.jsonl")
    expected = list(cases(read(folder / "scan.jsonl")))
    records = read(folder / "pass.jsonl")
    assert records[0]["library_sha256"] == library and records[0]["seed"] == SEED
    assert records[0]["repeats"] == REPEATS and len(records) == len(expected) + 2
    groups = defaultdict(list)
    for row, (sample, orders) in zip(records[1:-1], expected):
        assert row["kind"] == "measure" and row["family"] == sample["family"]
        assert row["args"] == sample["args"] and len(row["times_ns"]) == len(orders)
        for pair, order in zip(row["times_ns"], orders):
            assert list(pair) == order
            assert all(type(ns) is int and ns > 0 for ns in pair.values())
        identical = sample["arms"]["r3"]["peak"] == sample["arms"]["both"]["peak"]
        assert row["identical"] is identical
        # Drop one untimed-for-analysis warm-up pair for every shape.
        a, b = [median(t[k] for t in row["times_ns"][1:]) / 1000 for k in ARMS]
        groups["unchanged" if identical else row["family"]].append((a, b))
    result = {}
    for name, timings in groups.items():
        base, new = zip(*timings)
        extra = [b - a for a, b in timings]
        result[name] = dict(
            cases=len(timings),
            r3_us=round(median(base), 2),
            both_us=round(median(new), 2),
            extra_us=round(median(extra), 2),
            p95_extra_us=round(quantiles(extra, n=20, method="inclusive")[18], 2),
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=DATA)
    parser.add_argument("--run", action="store_true", help="Measure on the board before auditing")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Keep assertions enabled")
    if args.run:
        run(args.folder)
    print(json.dumps(audit_pass(args.folder), indent=2))
