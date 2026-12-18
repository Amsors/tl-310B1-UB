"""Reconstruct the paired latency tables and join the msprof task stream to launch order."""

import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
import gzip
import io
import json
from math import isfinite
from pathlib import Path
import random
import re
from statistics import median

from audit_round2 import paired_ms
from audit_round3 import BUDGET, DATA, read

CASES = (
    "qwen",
    "16x1024",
    "16x1920",
    "16x2048",
    "128x1024",
    "128x1792",
    "128x1920",
    "128x2048",
    "128x4096",
    "128x8192",
)
ROW_CASES = ("32x1024", "64x512", "128x512", "128x1024", "128x2048", "128x4096")
COPIES = 3
HASH = re.compile("[a-f0-9]{64}")


def control(policy):
    return "base" if policy == "vector" else policy.removeprefix("vector_")


def expected(case, axis="columns", broadcast=False):
    if broadcast:
        assert case != "qwen"
        scalar = {
            k: w for k, w in expected(case, axis).items() if k == "base" or k.startswith("dma")
        }
        return {
            **scalar,
            **{("vector" if k == "base" else "vector_" + k): v for k, v in scalar.items()},
        }
    if case == "qwen":
        return {"base": None, "split": None}
    n = int(case.split("x")[1])
    if axis == "rows":
        return dict.fromkeys(("base", "split", "dma", "dma_rows"), 256 if n == 512 else 512)
    narrow = {1792: 896, 1920: 640}.get(n, 512)
    widths = dict(base=narrow, split=narrow, dma=narrow)
    if n == 1920:
        widths.update(split_wide=960, dma_wide=960)
    elif n != 1792:
        widths["dma_wide"] = 1024
    return widths


def check_choice(row, axis="columns"):
    case, name = row["case"], control(row["policy"])
    width = expected(case, axis)[name]
    assert row["width"] == width
    assert 0 < row["live"] <= row["peak"] <= BUDGET and row["peak"] % 32 == 0
    assert HASH.fullmatch(row["source_sha256"]) and HASH.fullmatch(row["binary_sha256"])
    assert row["jit_ms"] >= 0
    if case == "qwen":
        assert row["args"] == [16, 128, 8320, 1e-6] and not row["rejected"]
        assert row["peak"] == (2336 if name == "base" else 1824)
        return
    m, n = map(int, case.split("x"))
    if axis == "rows":
        small = 8192 // width
        large = small * 2
        assert row["args"] == [m, n, width, large if name == "dma_rows" else small]
        rejected = [[m, n, width, large]] if name in ("base", "split") else []
        assert [args for args, _, _ in row["rejected"]] == rejected
        assert all(span >= live > BUDGET for _, span, live in row["rejected"])
        return
    assert row["args"] == [m, n, width] and n % width == 0
    # A fixed-width arm bypasses selection only when its corresponding
    # unrestricted policy actually chose a larger tile.
    requested = (
        [width]
        if name + "_wide" in expected(case)
        else [k for k in range(1024, 63, -64) if n % k == 0]
    )
    assert [x[0][-1] for x in row["rejected"]] == requested[: requested.index(width)]
    for args, span, live in row["rejected"]:
        assert args[:2] == [m, n] and span >= live > BUDGET


def known_sources():
    """Tie the timing arms back to the fixed-width tests when the shapes coincide."""
    result = {}
    for suite in ("qwen", "quant", "dma"):
        for r in read(DATA / f"{suite}.jsonl")[1:-1]:
            if r["kind"] != "kernel" or r["status"] != "fits":
                continue
            name = r["variant"]
            if name not in ("original", "split", "dma"):
                continue
            if suite == "qwen":
                case, width = "qwen", None
            else:
                m, n, width = r["shape"]
                if m != 16:
                    continue
                case = f"{m}x{n}"
            key = (case, "base" if name == "original" else name, width)
            value = (r["source_sha256"], r["peak"])
            assert result.setdefault(key, value) == value
    return result


def signature(row):
    return {k: v for k, v in row.items() if k != "jit_ms"}


def check_validation(row, trials, axis="columns", broadcast=False):
    case = row["case"]
    widths = expected(case, axis, broadcast)
    assert row["seeds"] == trials and row["same_width_bitwise"] is True
    assert row["digest"].keys() == widths.keys()
    hashes = {}
    for name, w in widths.items():
        digest = row["digest"][name]
        assert HASH.fullmatch(digest) and hashes.setdefault(w, digest) == digest
    assert 0 <= row["max_int"] <= 1 and 0 <= row["max_cpu_int"] <= 1
    assert row["max_int"] == int(row["changed"] > 0)
    assert row["max_cpu_int"] == int(any(row["cpu_changed"].values()))
    assert row["cpu_changed"].keys() == {str(w) for w in hashes}
    assert (row["max_scale"] > 0) == (row["scale_changed"] > 0)
    for key in ("max_scale", "max_cpu_scale", "max_cpu_error"):
        assert isfinite(row[key]) and row[key] >= 0
    if len(hashes) == 1:
        assert not row["changed"] and not row["scale_changed"] and row["max_scale"] == 0
    else:
        assert (len(set(hashes.values())) == 2) == bool(row["changed"] or row["scale_changed"])
    if case == "qwen":
        assert not row["max_cpu_int"] and not row["max_cpu_scale"]
    else:
        m, n = map(int, case.split("x"))
        assert not row["max_cpu_error"]
        assert all(0 <= v <= trials * m * n for v in row["cpu_changed"].values())
        assert 0 <= row["changed"] <= trials * m * n
        assert 0 <= row["scale_changed"] <= trials * m


class Tasks:
    """Advance once per measured kernel, including validation launches and warmups."""

    def __init__(self, data):
        self.rows = iter(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
        self.last = self.count = 0
        self.stream = None
        self.ratios = defaultdict(lambda: defaultdict(list))
        self.missing = 0

    def get(self, case, count, tile_rows, policy=None):
        total = 0.0
        op = "main_kernel" if case == "qwen" else "tilelang_add_rms_norm_dynamic_quant_kernel"
        blocks = 16 if case == "qwen" else 2 * int(case.split("x")[0]) // tile_rows
        for _ in range(count):
            r = next(self.rows, None)
            assert r and r["Device_id"] == "0" and r["OP Type"] == op, (self.count, case, r)
            assert r["Task Type"] == "AI_CORE"
            # Some CANN rows have a duration but no static metadata. Do not
            # attribute their incomplete pipeline counters to any policy.
            if r["OP State"] == "N/A":
                assert int(r["Block Num"]) == 0
                self.missing += 1
            else:
                assert r["OP State"] == "static" and int(r["Block Num"]) == blocks
                if policy is not None:
                    values = [float(r[p + "_exe_ratio"]) for p in ("scalar", "vec")]
                    assert all(isfinite(v) and v >= 0 for v in values)
                    self.ratios[case][policy].append(values)
            if self.stream is None:
                self.stream = r["Stream ID"]
            assert self.stream == r["Stream ID"]
            start = Decimal(r["Task Start Time(us)"].strip())
            assert start > self.last
            self.last = start
            us = float(r["Task Duration(us)"])
            assert isfinite(us) and us > 0
            total += us
            self.count += 1
        return total / (1000 * count)

    def finish(self):
        assert next(self.rows, None) is None, "Unmatched trailing device task"
        return self.count

    def counters(self):
        return {
            case: {
                policy: {
                    "tasks": len(pairs),
                    "scalar_exe_ratio": median(x for x, _ in pairs),
                    "vec_exe_ratio": median(y for _, y in pairs),
                }
                for policy, pairs in arms.items()
            }
            for case, arms in self.ratios.items()
        }


def check_run(rows, tasks=None, cases=None):
    header = rows[0]
    axis = header.get("axis", "columns")
    broadcast = header.get("broadcast", False)
    assert isinstance(broadcast, bool)
    assert axis in ("columns", "rows")
    cases = cases or (ROW_CASES if axis == "rows" else CASES)
    if broadcast:
        cases = [c for c in cases if c != "qwen"]
    assert header["kind"] == "run" and rows[-1]["kind"] == "end"
    assert header["budget"] == BUDGET and not header["prepare"]
    rng = random.Random(header["seed"])
    order = list(cases)
    rng.shuffle(order)
    assert header["cases"] == order
    assert HASH.fullmatch(header["library_sha256"])
    batch, trials = header["batch"], header["trials"]
    assert min(batch, trials, header["repeats"], header["warmup"]) > 0
    known = known_sources()
    binaries, loads, checks, timings = {}, Counter(), {}, {}
    rows = iter(rows[1:-1])
    for case in header["cases"]:
        kernels = {}
        for _ in expected(case, axis, broadcast):
            row = next(rows)
            assert row["kind"] == "kernel" and row["case"] == case
            check_choice(row, axis)
            policy = row["policy"]
            key = (case, policy.removesuffix("_wide").removesuffix("_rows"), row["width"])
            if key in known:
                assert known[key] == (row["source_sha256"], row["peak"])
            assert policy not in kernels
            kernels[policy] = signature(row)
            loads[row["source_sha256"], row["binary_sha256"]] += 1
        assert kernels.keys() == expected(case, axis, broadcast).keys()
        if broadcast:
            assert kernels["base"]["peak"] > kernels["dma"]["peak"]
            for policy, fast in kernels.items():
                if not policy.startswith("vector"):
                    continue
                ref = kernels[control(policy)]
                assert fast["restored_sha256"] == ref["source_sha256"]
                for k in ("source_sha256", "binary_sha256"):
                    assert fast[k] != ref[k]
                for k in ("args", "rejected", "live", "peak", "events", "barriers"):
                    assert fast[k] == ref[k]
        else:
            assert kernels["base"]["peak"] > kernels["split"]["peak"]
            if case != "qwen":
                assert kernels["split"]["peak"] > kernels["dma"]["peak"]
        binaries[case] = kernels

    targets = [(case, name) for case in order for name in binaries[case]]
    rng.shuffle(targets)
    for case, name in targets:
        row = next(rows)
        assert row["kind"] == "loads" and row["distinct"] == COPIES
        h = row["library_sha256"]
        assert len(h) == COPIES and len(set(h)) == 1
        assert row["source_sha256"] == binaries[case][name]["source_sha256"]
        assert h[0] == binaries[case][name]["binary_sha256"]
        loads[row["source_sha256"], h[0]] -= 1
    assert not any(loads.values())

    for case in header["cases"]:
        row = next(rows)
        assert row["kind"] == "validation" and row["case"] == case
        check_validation(row, trials, axis, broadcast)
        checks[case] = row
        tile_rows = {
            name: k["args"][3] if axis == "rows" else 16 for name, k in binaries[case].items()
        }
        if tasks:
            for seed in range(trials):
                for name in binaries[case]:
                    tasks.get(case, COPIES if seed == 0 else 1, tile_rows[name])
        samples = defaultdict(dict)
        schedule = [(k, i) for k in binaries[case] for i in range(COPIES)]
        for repeat in range(-header["warmup"], header["repeats"]):
            row = next(rows)
            assert (row["kind"], row["case"], row["repeat"]) == ("batch", case, repeat)
            rng.shuffle(schedule)
            assert [(name, index) for name, index, _ in row["times_ns"]] == schedule
            for name, index, ns in row["times_ns"]:
                assert isinstance(ns, int) and ns > 0
                ms = (
                    tasks.get(case, batch, tile_rows[name], name if repeat >= 0 else None)
                    if tasks
                    else ns / (batch * 1e6)
                )
                if repeat >= 0:
                    samples[name][repeat, index] = ms
        timings[case] = samples
    assert next(rows, None) is None
    return binaries, checks, timings


def summarize(timings):
    """Pair within repeat after taking the median across three independent handles."""
    out = {}
    for case in sorted(timings):
        samples = timings[case]
        centered = {}
        for name, values in samples.items():
            centered[name] = {
                rep: median(values[rep, i] for i in range(COPIES))
                for rep in range(len(values) // COPIES)
            }
        result = {}
        for name, center in centered.items():
            pair = paired_ms(center, centered["base"])
            medians = [
                median(v for (_, c), v in samples[name].items() if c == i) for i in range(COPIES)
            ]
            row = dict(
                us=round(1000 * pair["median_ms"], 3),
                vs_base_pct=[round(v, 3) for v in [pair["delta_pct"], *pair["interval_pct"]]],
                spread_pct=round(100 * (max(medians) / min(medians) - 1), 3),
            )
            if name.endswith(("_wide", "_rows")):
                fixed = paired_ms(center, centered[name.rsplit("_", 1)[0]])
                row["vs_fixed_pct"] = [
                    round(v, 3) for v in (fixed["delta_pct"], *fixed["interval_pct"])
                ]
            if name.startswith("vector"):
                scalar = paired_ms(center, centered[control(name)])
                row["vs_scalar_pct"] = [
                    round(v, 3) for v in (scalar["delta_pct"], *scalar["interval_pct"])
                ]
                if name == "vector_dma":
                    layout = paired_ms(center, centered["vector"])
                    row["vs_vector_pct"] = [
                        round(v, 3) for v in (layout["delta_pct"], *layout["interval_pct"])
                    ]
            result[name] = row
        out[case] = result
    return out


def evidence(folder):
    files = {}
    for name in (
        "tiles-prep.jsonl",
        "tiles-main.jsonl",
        "tiles-repeat.jsonl",
        "tiles-profile.jsonl",
        "op_summary.csv",
    ):
        raw = folder / name
        archive = folder / (name + ".gz")
        if raw.exists():
            files[name] = raw.read_bytes()
        elif archive.exists():
            files[name] = gzip.decompress(archive.read_bytes())
        elif name == "op_summary.csv":
            (csv_file,) = (folder / "tiles-profile").rglob("op_summary_*.csv")
            files[name] = csv_file.read_bytes()
        else:
            raise FileNotFoundError(raw)
    return files


def preparation(data, header, binaries):
    """Check that the compiled specializations are the ones used in all three processes."""
    rows = list(map(json.loads, data.splitlines()))
    run = rows[0]
    assert run["kind"] == "run" and run["prepare"] and rows[-1]["kind"] == "end"
    assert run["budget"] == BUDGET and run["library_sha256"] == header["library_sha256"]
    assert run.get("axis", "columns") == header.get("axis", "columns")
    assert run.get("broadcast", False) == header.get("broadcast", False)
    assert sorted(run["cases"]) == sorted(binaries)
    expected_order = [(case, policy) for case in run["cases"] for policy in binaries[case]]
    assert [(r["case"], r["policy"]) for r in rows[1:-1]] == expected_order
    times = defaultdict(list)
    for row in rows[1:-1]:
        case, name = row["case"], row["policy"]
        assert signature(row) == binaries[case][name]
        assert isfinite(row["jit_ms"]) and row["jit_ms"] > 0
        times["qwen_" + name if case == "qwen" else name].append(row["jit_ms"])
    return {k: round(median(v), 3) for k, v in times.items()}


def check_controls(axis, kernels, checks):
    """Independently match the earlier scalar sources and outputs for all shared arms."""
    previous = DATA / ("rows" if axis == "rows" else "timing") / "tiles-main.jsonl.gz"
    rows = list(map(json.loads, gzip.decompress(previous.read_bytes()).splitlines()))
    scalar, validation, _ = check_run(rows)
    for case, arms in kernels.items():
        for name, kernel in arms.items():
            if name.startswith("vector"):
                continue
            old = scalar[case][name]
            for key in old.keys() - {"binary_sha256"}:
                assert kernel[key] == old[key], (case, name, key)
            if validation[case]["seeds"] == checks[case]["seeds"]:
                assert checks[case]["digest"][name] == validation[case]["digest"][name]


def audit(files):
    tasks = Tasks(files["op_summary.csv"])
    results = {}
    runs = {}
    for name in ("main", "repeat", "profile"):
        rows = [json.loads(line) for line in files[f"tiles-{name}.jsonl"].splitlines()]
        header = rows[0]
        runs[name] = header
        binaries, checks, timings = check_run(rows, tasks if name == "profile" else None)
        if name == "main":
            axis = header.get("axis", "columns")
            first, validation = binaries, checks
        else:
            assert axis == header.get("axis", "columns")
            assert binaries == first, "Kernels differ across processes"
            assert runs["main"]["library_sha256"] == header["library_sha256"]
            assert checks == validation, "Outputs differ across processes"
            if name == "repeat":
                for k in ("batch", "repeats", "warmup", "trials"):
                    assert header[k] == runs["main"][k]
        results[name] = summarize(timings)
    assert len({r["seed"] for r in runs.values()}) == 3
    assert runs["main"]["cases"] != runs["repeat"]["cases"]
    if runs["main"].get("broadcast"):
        check_controls(axis, first, validation)
    quant = [c for c in validation if c != "qwen"]
    widened = [c for c in quant if len(set(expected(c, axis).values())) > 1]
    trials = runs["main"]["trials"]
    changed = dict(
        int8=sum(validation[c]["changed"] for c in widened),
        elements=trials * sum(int(c.split("x")[0]) * int(c.split("x")[1]) for c in widened),
        scales=sum(validation[c]["scale_changed"] for c in widened),
        rows=trials * sum(int(c.split("x")[0]) for c in widened),
        max_int=max((validation[c]["max_int"] for c in widened), default=0),
        max_scale=max((validation[c]["max_scale"] for c in widened), default=0),
    )
    return dict(
        axis=axis,
        prepare_median_ms=preparation(files["tiles-prep.jsonl"], runs["main"], first),
        cases_checked=trials * len(validation),
        quant_elements=trials * sum(int(c.split("x")[0]) * int(c.split("x")[1]) for c in quant),
        quant_max_cpu_scale=max(validation[c]["max_cpu_scale"] for c in quant),
        quant_max_cpu_int=max(validation[c]["max_cpu_int"] for c in quant),
        kernel_count=sum(map(len, first.values())),
        tasks=tasks.finish(),
        missing_metadata=tasks.missing,
        counters=tasks.counters(),
        different_widths=changed,
        runs={
            k: {f: r[f] for f in ("seed", "repeats", "batch", "warmup", "trials")}
            for k, r in runs.items()
        },
        measurements=results,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=DATA / "timing")
    parser.add_argument(
        "--pack", type=Path, help="Store a verified run and summaries in a new folder"
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Keep assertions enabled")
    files = evidence(args.folder)
    result = audit(files)
    if args.pack:
        args.pack.mkdir(parents=True, exist_ok=False)
        for key, data in files.items():
            (args.pack / (key + ".gz")).write_bytes(gzip.compress(data, mtime=0))
        (args.pack / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    summary = args.folder / "summary.json"
    if summary.exists():
        assert json.loads(summary.read_text()) == result
    print("Kernels", result["kernel_count"], "tasks", result["tasks"], result["different_widths"])
    for mode, cases in result["measurements"].items():
        for case, values in cases.items():
            print(mode, case, {k: (r["us"], r["vs_base_pct"][0]) for k, r in values.items()})


if __name__ == "__main__":
    main()
