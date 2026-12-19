"""Match every profiled task to a validated M300 launch using only the standard library."""

import argparse
from collections import defaultdict
import csv
from decimal import Decimal
import gzip
import io
import json
from math import isfinite
from pathlib import Path
import random
from statistics import median

from audit_round2 import paired_ms
from audit_round4 import HASH, check_board, check_kernel, header
from round4_cases import BUDGET, DATA, read
from round4_timing import OPS, STAGES, SUITES, settings, suite


def evidence(folder, name):
    path = folder / name
    if path.exists():
        return path.read_bytes()
    archive = path.with_suffix(path.suffix + ".gz")
    if archive.exists():
        return gzip.decompress(archive.read_bytes())
    if name.endswith(".csv"):
        (trace,) = (folder / name.split(".")[0]).rglob("op_summary_*.csv")
        return trace.read_bytes()
    raise FileNotFoundError(path)


class Tasks:
    def __init__(self, raw, ops=OPS):
        self.ops = ops
        self.rows = iter(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
        self.count = self.missing = self.last = 0
        self.stream = None
        self.counters = defaultdict(list)
        self.incomplete = defaultdict(set)
        self.missing_by_phase = defaultdict(int)

    def get(self, variant, batch, key=None, *, phase="unspecified"):
        total = 0.0
        for _ in range(batch):
            r = next(self.rows, None)
            assert r and r["Device_id"] == "0" and r["Task Type"] == "AI_CORE"
            assert r["OP Type"] == self.ops[variant.family], (self.count, variant, r["OP Type"])
            start = Decimal(r["Task Start Time(us)"].strip())
            assert start > self.last
            self.last = start
            if self.stream is None:
                self.stream = r["Stream ID"]
            assert r["Stream ID"] == self.stream
            if r["OP State"] == "N/A":
                assert int(r["Block Num"]) == 0
                self.missing += 1
                self.missing_by_phase[phase] += 1
            else:
                assert r["OP State"] == "static" and int(r["Block Num"]) == variant.blocks
                if key is not None:
                    counters = tuple(float(r[k + "_exe_ratio"]) for k in ("scalar", "vec"))
                    assert all(isfinite(x) and x >= 0 for x in counters)
                    self.counters[key].append(counters)
            elapsed = float(r["Task Duration(us)"])
            assert isfinite(elapsed) and elapsed > 0
            total += elapsed
            self.count += 1
        return total / batch

    def finish(self):
        assert next(self.rows, None) is None, "Unmatched profiler tasks"
        return self.count, self.missing


def check_output(row, case, variants, trials=7):
    assert row["kind"] == "check" and row["case"] == case
    assert list(row["output"]) == [v.name for v in variants]
    widths = {}
    for v in variants:
        digest = row["output"][v.name]
        assert HASH.fullmatch(digest) and widths.setdefault(v.width, digest) == digest
    if len(widths) == 1:
        assert row["changed"] == row["scale_changed"] == 0
    metrics = row["worst"]
    assert all(isfinite(x) and x >= 0 for x in metrics.values())
    if variants[0].family == "quant_norm":
        m, n = variants[0].args[:2]
        assert metrics["max_int_error"] <= 1 and metrics["max_sum_error"] == 0
        assert metrics["max_midpoint_distance"] <= 0.001
        assert 0 <= row["changed"] <= (len(widths) - 1) * trials * m * n
        assert 0 <= row["scale_changed"] <= (len(widths) - 1) * trials * m
    elif variants[0].family == "lstm":
        assert metrics["cell"] < 2e-5 and metrics["hidden"] < 2e-5
    else:
        assert metrics["max_error"] <= (2e-3 if variants[0].args[5] == "float16" else 2e-5)


def read_stage(folder, tag, stage, tasks=None):
    data = list(map(json.loads, evidence(folder, stage + ".jsonl").splitlines()))
    run = data[0]
    header(run)
    check_board(data)
    assert run["suite"] == tag and run["stage"] == stage and data[-1]["kind"] == "end"
    opts = settings(tag, stage)
    assert all(run[key] == value for key, value in opts.items())
    if tag == "alignment":
        from quant_tile_cost import alignment_predictions, load_models

        models = load_models(folder.parent / "selection.jsonl")
        assert run["predictions"] == alignment_predictions(models)
    variants = suite(tag)
    rng = random.Random(run["seed"])
    cases = list(variants)
    rng.shuffle(cases)
    assert run["cases"] == cases
    stream = iter(data[1:-1])
    signatures, checks, samples = {}, {}, {}
    for case in cases:
        for v in variants[case]:
            row = next(stream)
            assert row["case"] == case
            assert row.get("half_row", False) is v.half
            check_kernel(row, v.family, v.kernel_args, v.arm, False, {})
            signatures[case, v.name] = (row["source_sha256"], row["binary_sha256"], row["peak"])
    if stage == "prepare":
        if opts["trials"] > 7:
            for case in cases:
                checks[case] = next(stream)
                check_output(checks[case], case, variants[case], opts["trials"])
        assert next(stream, None) is None
        return run["library_sha256"], signatures, checks, samples
    checks, samples = read_batches(stream, run, signatures, variants, rng, tasks)
    return run["library_sha256"], signatures, checks, samples


def read_batches(stream, run, signatures, variants, rng, tasks):
    """Replay library, case and per-round order for the common three-handle protocol."""
    cases = run["cases"]
    checks, samples = {}, {}
    targets = list(signatures)
    rng.shuffle(targets)
    for key in targets:
        row = next(stream)
        assert row["kind"] == "loads" and row["distinct"] == 3
        source, binary, _ = signatures[key]
        assert row["source_sha256"] == source and row["library_sha256"] == [binary] * 3
    for case in cases:
        group = variants[case]
        by_name = {v.name: v for v in group}
        checks[case] = next(stream)
        check_output(checks[case], case, group)
        order = [(v.name, j) for v in group for j in range(3)]
        if tasks:
            for _ in range(run["trials"]):
                for v in group:
                    tasks.get(v, 3, phase="check")
        for rep in range(-run["warmup"], run["repeats"]):
            rng.shuffle(order)
            row = next(stream)
            assert row["kind"] == "batch" and row["case"] == case and row["repeat"] == rep
            assert [(n, i) for n, i, _ in row["times_ns"]] == order
            for name, index, ns in row["times_ns"]:
                assert isinstance(ns, int) and ns > 0
                key = (case, name)
                if tasks:
                    missing = tasks.missing
                    us = tasks.get(
                        by_name[name],
                        run["batch"],
                        key if rep >= 0 else None,
                        phase="timed" if rep >= 0 else "warmup",
                    )
                    if rep >= 0 and tasks.missing != missing:
                        tasks.incomplete[key].add(rep)
                else:
                    us = ns / (1000 * run["batch"])
                if rep >= 0:
                    values = samples.setdefault(key, defaultdict(dict))
                    values[rep][index] = us
    assert next(stream, None) is None
    return checks, samples


def summary(folder, tag):
    """One observation per round after taking the median over three library handles."""
    folder = Path(folder) / tag
    lib, binaries, extra, _ = read_stage(folder, tag, "prepare")
    if tag == "hidden":
        reference = {
            row["case"]: row for row in read(folder.parent / "lstm.jsonl") if row["kind"] == "check"
        }
        for case, check in extra.items():
            ref = reference[case.removeprefix("hidden-")]
            assert ref["seeds"] == 101 and ref["outputs"] == 8 and ref["parts"] == 2
            assert set(check["output"].values()) == set(ref["digests"]) == {ref["digests"][0]}
    results = {
        case: {v.name: {"bytes": binaries[case, v.name][2]} for v in vs}
        for case, vs in suite(tag).items()
    }
    validations = None
    task_counts = {}
    for stage in STAGES[1:]:
        tasks = Tasks(evidence(folder, stage + ".csv")) if stage.startswith("profile") else None
        sha, observed, checks, samples = read_stage(folder, tag, stage, tasks)
        assert sha == lib and binaries == observed
        if validations is None:
            validations = checks
            for case, extended in extra.items():
                assert extended["first_seven"] == checks[case]["output"]
        assert checks == validations
        if tasks:
            task_counts[stage] = tasks.finish()
            opts = settings(tag, stage)
            assert task_counts[stage][0] == len(binaries) * 3 * (
                opts["trials"] + (opts["warmup"] + opts["repeats"]) * opts["batch"]
            )
        summarize_samples(results, samples, stage, tasks)
    return dict(
        library=lib,
        tasks=task_counts,
        checks=validations,
        cases=results,
        binaries=binaries,
        extended=extra,
    )


def summarize_samples(results, samples, stage, tasks):
    """Collapse three handles within each round, retaining metadata loss by round."""
    for (case, name), series in samples.items():
        center = {i: median(d.values()) for i, d in series.items()}
        handles = [median(d[j] for d in series.values()) for j in range(3)]
        record = {
            "us": median(center.values()),
            "paired": center,
            "handles": handles,
            "spread_pct": 100 * (max(handles) / min(handles) - 1),
        }
        if tasks:
            # Discard a whole matched round for the sensitivity check
            # even if only one launch lacked block/counter metadata.
            record["incomplete"] = sorted(tasks.incomplete[case, name])
        if tasks and tasks.counters[case, name]:
            rates = tasks.counters[case, name]
            record.update(scalar=median(v[0] for v in rates), vector=median(v[1] for v in rates))
        results[case][name][stage] = record


def center(row, profile=True):
    stages = ("profile", "profile2") if profile else ("main", "repeat")
    return median(row[s]["us"] for s in stages)


def handle_spread(data):
    """Range of the three loaded copies' medians within each profiler process."""
    samples = [
        (record[s]["spread_pct"], case, name, s)
        for case, arms in data["cases"].items()
        for name, record in arms.items()
        for s in ("profile", "profile2")
    ]
    largest, case, name, stage = max(samples)
    return dict(
        median_pct=round(median(v[0] for v in samples), 3),
        largest_pct=round(largest, 3),
        case=case,
        name=name,
        stage=stage,
    )


def metadata_sensitivity(data):
    """Report median drift after dropping rounds with incomplete task metadata."""
    changes = []
    for case, rows in data["cases"].items():
        for name, values in rows.items():
            for stage in ("profile", "profile2"):
                series = values[stage]
                skipped = series["incomplete"]
                if not skipped:
                    continue
                kept = [x for rep, x in series["paired"].items() if rep not in skipped]
                assert kept, (case, name, stage)
                delta = 100 * (median(kept) / series["us"] - 1)
                changes.append((abs(delta), case, name, stage, len(skipped)))
    result = dict(discarded_rounds=sum(item[-1] for item in changes), largest_drift_pct=0.0)
    if changes:
        drift, case, name, stage, _ = max(changes)
        result.update(largest_drift_pct=round(drift, 5), case=case, name=name, stage=stage)
    return result


def repeated_controls(folder, groups):
    """Link overlapping arms across accuracy, fixed, calibration and held-out runs."""
    signatures = {}
    outputs = {}
    counts = {}
    large = {
        tuple(r["args"]): r["arms"]
        for r in read(folder / "scan.jsonl")[1:-1]
        if r["group"] == "rows"
    }
    for case, variants in suite("fixed").items():
        if case.startswith("rows-"):
            last = variants[-1]
            arms = large[last.args]
            assert arms["r3"]["status"] == "capacity"
            source, _, size = groups["fixed"]["binaries"][case, last.name]
            assert (source, size) == (arms[last.arm]["source"], arms[last.arm]["peak"])
    for family in ("quant", "lstm", "rms"):
        for row in read(folder / (family + ".jsonl"))[1:-1]:
            if row["kind"] != "kernel" or row["off"]:
                continue
            kind = "quant_norm" if family == "quant" else family
            key = kind, tuple(row["args"]), row["arm"]
            identity = row["source_sha256"], row["binary_sha256"], row["peak"]
            assert signatures.setdefault(key, identity) == identity
    for tag in SUITES:
        counts[tag] = 0
        for case, variants in suite(tag).items():
            for v in variants:
                key = v.family, v.kernel_args, v.arm
                identity = groups[tag]["binaries"][case, v.name]
                counts[tag] += key in signatures
                assert signatures.setdefault(key, identity) == identity
                digest = groups[tag]["checks"][case]["output"][v.name]
                assert outputs.setdefault(key, digest) == digest
    return counts


def compare(row, control, profile=True):
    stages = ("profile", "profile2") if profile else ("main", "repeat")

    def pairs(record):
        return {(s, i): x for s in stages for i, x in record[s]["paired"].items()}

    stats = paired_ms(pairs(row), pairs(control))
    return [round(x, 3) for x in (stats["delta_pct"], *stats["interval_pct"])]


def fixed_effects(data):
    result = {}
    for case, items in data["cases"].items():
        names = list(items)
        rows = {}
        for index, (name, record) in enumerate(items.items()):
            base = items[names[0]]
            target = dict(
                us=round(center(record), 3),
                peak=record["bytes"],
                profiles=[round(record[s]["us"], 3) for s in ("profile", "profile2")],
                device=compare(record, base),
                host=compare(record, base, False),
            )
            if case.startswith(("rows-", "hidden-")) and index == 2:
                target["vs_fixed"] = compare(record, items[names[1]])
            if case.startswith("fixed-") and index >= 2:
                target["vs_broadcast"] = compare(record, items[names[1]])
            rows[name] = target
        result[case] = rows
    return result


def alignment_effects(folder, data):
    """Compare each predeclared choice with alternatives for the same row count."""
    from quant_tile_cost import alignment_predictions, load_models

    decisions = alignment_predictions(load_models(Path(folder) / "selection.jsonl"))
    result = {}
    for case, policies in decisions.items():
        result[case] = {}
        rows = data["cases"][case]
        for arm, labels in policies.items():
            names = [name for name in rows if name.startswith(arm + "_")]
            best = min(names, key=lambda name: center(rows[name]))
            current, preferred = [rows[labels[k]] for k in ("original", "prefer_64")]
            assert current["bytes"] <= BUDGET and preferred["bytes"] <= BUDGET
            result[case][arm] = dict(
                **labels,
                best=best,
                us={name: round(center(rows[name]), 3) for name in names},
                gap_pct={
                    key: round(100 * (center(rows[name]) / center(rows[best]) - 1), 3)
                    for key, name in labels.items()
                    if name is not None
                },
                device=compare(preferred, current),
                host=compare(preferred, current, False),
            )
    return result


def calibration_steps(data):
    """Change one factor at each step, under the same input and task sampler."""
    (items,) = data["cases"].values()
    result = {}
    previous = None
    for name in ("r3_16x1024", "r3_16x128", "r3_128x128", "axis0_128x128"):
        record = items[name]
        result[name] = dict(
            us=round(center(record), 3),
            peak=record["bytes"],
            scalar=[record[s]["scalar"] for s in ("profile", "profile2")],
            vector=[record[s]["vector"] for s in ("profile", "profile2")],
            vs_previous=compare(record, previous) if previous else None,
        )
        previous = record
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=DATA)
    parser.add_argument("--suite", choices=SUITES)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Keep assertions enabled")
    groups = {}
    for tag in (args.suite,) if args.suite else SUITES:
        groups[tag] = summary(args.folder, tag)
        d = groups[tag]
        print(tag, "cases", len(d["cases"]), "kernels", len(d["binaries"]), "tasks", d["tasks"])
        print("Task metadata sensitivity", metadata_sensitivity(d))
        print("Loaded copy spread", handle_spread(d))
        if tag in ("fixed", "hidden"):
            print(json.dumps(fixed_effects(d), indent=2))
        if tag == "alignment":
            print(json.dumps(alignment_effects(args.folder, d), indent=2))
        if tag == "calibration":
            print(json.dumps(calibration_steps(d), indent=2))
    if not args.suite:
        assert len({g["library"] for g in groups.values()}) == 1
        from quant_tile_cost import audit_selection

        print(json.dumps(audit_selection(args.folder, groups), indent=2))


if __name__ == "__main__":
    main()
