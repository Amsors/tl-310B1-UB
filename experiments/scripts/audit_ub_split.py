"""Check the UB research snapshot offline, optionally against reruns and local archives."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median

from audit_round2 import check_buffers, loop_traces, scan
from common import EXPERIMENTS, ROOT
from stress_ub_loops import interference

RESEARCH = EXPERIMENTS / "research"


def read_records(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def check_quant(rows):
    meta = rows[0]
    budget = meta["budget"]
    assert meta["kind"] == "run" and budget == 196352
    assert meta["strategy"] == "loop" and meta["mapping"] == "M300 single_vector"
    assert meta["source_sha256"] == sha256((ROOT / meta["source"]).read_bytes()).hexdigest()
    assert len(rows) == 34 and rows[-1] == {"kind": "end", "cases": 32}

    expected = {(m, n) for m in (16, 32) for n in range(128, 1089, 64)}
    changes, rescued, lost, savings = [], [], [], []
    for row in rows[1:-1]:
        m, n, mp, np, bm, bn, eps, dtype = row["args"]
        expected.remove((m, bn))
        assert m == mp == bm and n == np == 2 * bn and eps == 1e-6 and dtype == "float16"
        assert row["kind"] == "layout" and row["same_body_after_undoing_names"] is True
        a, b = row["original"], row["manual"]
        for side in (a, b):
            if side["status"] == "fits":
                check_buffers(side)
                assert side["peak"] <= budget
            else:
                assert side["status"] == "capacity" and side["attempted"] >= side["live"] > budget
        if a["status"] == b["status"] == "fits":
            savings.append(100 * (1 - b["peak"] / a["peak"]))
        elif a["status"] != b["status"]:
            if b["status"] == "fits":
                assert re.fullmatch("[0-9a-f]{64}", b["source_sha256"])
                rescued.append([m, n, bn, a["live"], b["peak"]])
            else:
                lost.append([m, n, bn])
        changes.append(
            [
                m,
                n,
                bn,
                budget,
                a["status"],
                a["live"],
                a.get("peak", ""),
                b["status"],
                b["live"],
                b.get("peak", ""),
            ]
        )
    assert not expected
    with (RESEARCH / "quant.csv").open(newline="") as stream:
        reader = csv.reader(stream)
        assert next(reader) == [
            "M",
            "N",
            "block_N",
            "budget_B",
            "old_status",
            "old_bound_B",
            "old_span_B",
            "manual_status",
            "manual_bound_B",
            "manual_span_B",
        ]
        assert list(reader) == [list(map(str, r)) for r in changes]
    return dict(
        total=len(changes),
        old_fit=len(savings) + len(lost),
        new_fit=len(savings) + len(rescued),
        paired_fit=len(savings),
        paired_smaller=sum(v > 0 for v in savings),
        rescued=rescued,
        lost=lost,
        median_paired_reduction_pct=median(savings),
        min_pct=min(savings),
        max_pct=max(savings),
    )


def check_archives(paths, evidence, rows):
    qwen, scan_file, trace_file = paths
    layouts = {
        r["case"]: r["layouts"]["compact"]
        for r in read_records(qwen)
        if r["kind"] == "layout" and r["case"] in evidence["qwen"]
    }
    assert layouts == evidence["qwen"]

    samples = read_records(scan_file)
    totals = scan(samples)["counts"]
    for method in ("compact", "search", "loop"):
        assert totals[method] == evidence["scan"][method]
    rejected = Counter(r["family"] for r in samples[1:] if r["plans"]["loop"]["status"] != "fits")
    assert rejected == evidence["scan"]["loop_rejected_by_family"]
    saved = {
        tuple(r["args"]): r["plans"]["loop"] for r in samples[1:] if r["family"] == "quant_norm"
    }
    for row in rows[1:-1]:
        ref = saved[tuple(row["args"])]
        for key in ("peak", "attempted", "live", "status"):
            assert row["original"].get(key) == ref.get(key), (row["args"], key)

    traces = read_records(trace_file)
    stats = loop_traces(traces)
    excess_live = excess_layout = 0
    matches = Counter()
    for r in traces[1:-1]:
        sizes, loops, outputs = r["sizes"], r["loops"], r["outputs"]
        full = interference(sizes, loops, outputs)
        excess_live += r["loop"]["live"] > r["bound"]
        excess_layout += r["loop"]["peak"] > r["loop"]["live"]
        for cap in (1, 2):
            short = [(min(k, cap), body) for k, body in loops]
            matches[cap] += interference(sizes, short, outputs) == full
    assert evidence["trace"] == dict(
        total=stats["cases"],
        loops=stats["loops"],
        conflicts=stats["conflicts"],
        conservative_bound_gt_trace=excess_live,
        span_gt_conservative_bound=excess_layout,
        one_iteration_exact=matches[1],
        two_iterations_exact=matches[2],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, help="Compare a fresh probe_ub_split.py run")
    parser.add_argument(
        "--archives",
        type=Path,
        nargs=3,
        metavar=("QWEN", "SCAN", "LOOPS"),
        help="Also verify historical layout, scan, and loop records",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable Python assertions for this audit")
    rows = read_records(RESEARCH / "quant.jsonl")
    evidence = json.loads((RESEARCH / "evidence.json").read_text())
    assert check_quant(rows) == evidence["quant"]
    for entry in evidence["qwen"].values():
        check_buffers(dict(entry, budget=rows[0]["budget"]))
    print("Verified published quantization table, summary and Qwen layouts")
    if args.replay:
        replay = read_records(args.replay)
        assert len(replay) == len(rows)
        for i, (expected, actual) in enumerate(zip(rows, replay), 1):
            assert expected == actual, f"Replay differs on line {i}"
        print("Verified all 32 replayed pairs")
    if args.archives:
        check_archives(args.archives, evidence, rows)
        print("Verified Qwen, 248 scanned kernels and 2048 loop traces against archives")


if __name__ == "__main__":
    main()
