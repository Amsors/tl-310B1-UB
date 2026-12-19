"""Recompute fourth-round coverage and validate the published M300 controls offline."""

import argparse
from collections import Counter, defaultdict
import json
from math import isfinite
from pathlib import Path
import re

from round4_cases import (
    ARMS,
    BASE,
    BUDGET,
    DATA,
    LSTM_SIZES,
    QUANT_CASES,
    QUANT_OFF,
    R3,
    lstm_args,
    quant_args,
    read,
    rms_cases,
    span,
    survey,
    supports_int8_store,
)

HASH = re.compile("[a-f0-9]{64}")
QUANT_OPS = {
    "axis0": [2, 0, 2, 0],
    "axis1": [0, 1, 0, 1],
    "both": [2, 1, 2, 1],
    "fusion_only": [2, 1, 2, 1],
}


def header(row):
    assert row["kind"] == "run" and row["arms"] == ARMS and row["base"] == BASE
    assert row["budget"] == BUDGET and HASH.fullmatch(row["library_sha256"])


def check_board(rows):
    for r in (rows[0], rows[-1]):
        assert "310B1" in r["npu_smi"] and "Health Status" in r["health"]
        assert [int(x) for x in re.findall(r"Error Count\s*:\s*(\d+)", r["ecc"])] == [0, 0]


def check_ops(family, args, arm, stats):
    expected = None
    if family == "quant_norm":
        expected = QUANT_OPS.get(arm)
    if family == "rms" and arm in ("axis1", "both", "fusion_only"):
        expected = [0, 1, 0, 2]
    assert stats.get("ops") == expected, (family, args, arm, stats)
    if family == "lstm":
        h = args[1]
        if arm in ("point", "both"):
            assert span(stats) == 32 * h and stats["versions"] == 19
        else:
            assert span(stats) == 40 * h and not stats["versions"]


def layout(family, args, arm, stats):
    if family == "flash":
        assert stats["status"] == "error" and "Overlapping fixed UB buffers" in stats["error"]
        return
    assert 0 < stats["live"] <= span(stats) and span(stats) % 32 == 0
    if stats["status"] == "fits":
        assert stats["peak"] <= BUDGET and "attempted" not in stats
        check_ops(family, args, arm, stats)
        if "source" in stats or arm == "both" or stats.get("ops"):
            assert HASH.fullmatch(stats["source"])
    else:
        assert stats["attempted"] > BUDGET and "peak" not in stats
        assert stats["status"] == ("capacity" if stats["live"] > BUDGET else "fragmented")
        assert "ops" not in stats and "source" not in stats


def audit_scan(path: Path):
    data = read(path)
    header(data[0])
    cases = list(survey())
    assert len(data) - 2 == data[0]["cases"] == len(cases) == 527
    sources = {r["index"]: r["vector"] for r in read(R3 / "vector-scan.jsonl")[1:-1]}
    fits, counts, improved, rescued = (defaultdict(Counter) for _ in range(4))
    boundaries = defaultdict(dict)
    stores = defaultdict(dict)
    examples = -1
    inventory = {}
    for (group, family, args, prior), row in zip(cases, data[1:-1]):
        assert row["kind"] == "layout" and (row["group"], row["family"]) == (group, family)
        assert tuple(row["args"]) == args and list(row["arms"]) == list(ARMS)
        arms = row["arms"]
        old = arms["r3"]
        if prior:
            for key in ("status", "live", "peak", "attempted"):
                assert prior.get(key) == old.get(key)
        if group == "examples":
            examples += 1
            if examples in sources:
                assert old["source"] == sources[examples]
                if span(arms["both"]) == span(old) and not arms["both"].get("ops"):
                    assert arms["both"]["source"] == old["source"]
        counts[group][family] += 1
        for arm, stats in arms.items():
            layout(family, args, arm, stats)
            if family != "flash" and arm != "fusion_only":
                assert span(stats) <= span(old)
            if stats["status"] == "fits":
                fits[group][arm] += 1
                if group == "boundary":
                    key = (args[4], args[1] // args[5])
                    boundaries[key][arm] = args[5]
                    if supports_int8_store(args):
                        stores[key][arm] = args[5]
                if group not in ("examples",) or family != "quant_norm":
                    item = inventory.setdefault((family, args, arm), stats)
                    assert item == stats
        if arms["both"]["status"] == "fits":
            if old["status"] != "fits":
                rescued[group][family] += 1
            elif span(arms["both"]) < span(old):
                improved[group][family] += 1
    assert sum(fits.values(), Counter()) == Counter(data[-1]["fits"])
    assert len(counts["examples"]) == 16 and sum(counts["examples"].values()) == 248
    assert [fits[g]["r3"] for g in ("examples", "replay", "extra")] == [227, 22, 53]
    result = {
        g: dict(
            total=sum(counts[g].values()), fits=fits[g], recovered=rescued[g], smaller=improved[g]
        )
        for g in counts
    }
    result["last_fit"] = {
        f"rows={r},trips={t}": {k: v.get(k) for k in ("r3", "broadcast", "both")}
        for (r, t), v in boundaries.items()
    }
    result["last_fit_with_int8_pitch"] = {
        f"rows={r},trips={t}": {k: v.get(k) for k in ("r3", "broadcast", "both")}
        for (r, t), v in stores.items()
    }
    return result, data[0]["library_sha256"], inventory


def device_cases(family):
    if family == "lstm":
        for h in LSTM_SIZES:
            for dtype in ("float16", "float"):
                args = lstm_args(h, dtype)
                parts = 1 if h <= 4864 else 2
                arms = [("r3", lstm_args(h // parts, dtype), False), ("point", args, False)]
                if h == 5120:
                    arms.append(("point", args, True))
                yield f"{dtype}-{h}", 8, parts, arms
    elif family == "rms":
        for i, args in enumerate(rms_cases()):
            m, n, rows, _, _, dtype, _ = args
            arms = [("r3", args, False), ("both", args, False)]
            if i in (0, 11):
                arms.append(("both", args, True))
            yield f"{dtype}-{m}x{n}-{rows}", 1, 1, arms
    else:
        assert family == "quant"
        for index, (m, n, rows, width) in enumerate(QUANT_CASES):
            args = quant_args(m, n, rows, width)
            ref = quant_args(m, n, rows if index < 5 or m == 31 else rows // 2, width)
            arms = [("r3", ref, False)]
            if index < 7 or m == 31:
                arms.append(("broadcast", args, False))
            arms.append(("axis0", args, False))
            if index < 7 or m == 31:
                arms.append(("axis1", args, False))
            arms.append(("both", args, False))
            if (m, n) in QUANT_OFF:
                arms.append(("both", args, True))
            yield f"{m}x{n}_{rows}x{width}", 3, 1, arms


def check_kernel(row, family, args, arm, off, inventory):
    assert row["kind"] == "kernel" and row["arm"] == arm
    assert tuple(row["args"]) == args and row["off"] is off
    assert row["status"] == "fits" and 0 < row["live"] <= row["peak"] <= BUDGET
    assert row["compiler_flags"] == ["-O2"] + (["--cce-auto-sync=off"] if off else [])
    assert row["barriers"] > 0 and row["events"] >= 0
    for name in ("jit_ms", "lower_ms"):
        assert isfinite(row[name]) and row[name] > 0
    assert HASH.fullmatch(row["source_sha256"]) and HASH.fullmatch(row["binary_sha256"])
    check_ops(family, args, arm, row)
    if family == "quant_norm":
        assert supports_int8_store(args)
    if (family, args, arm) in inventory:
        layout = inventory[family, args, arm]
        for k in ("peak", "live", "versions", "ops"):
            assert row.get(k) == layout.get(k)
        if layout.get("source"):
            assert row["source_sha256"] == layout["source"]


def audit_device(path, family, library=None, inventory=None):
    data = read(path)
    header(data[0])
    assert data[0]["family"] == family and data[0]["seeds"] == 101
    if library:
        assert data[0]["library_sha256"] == library
    check_board(data)
    stream = iter(data[1:-1])
    total, variants, changed, off_count = 0, 0, 0, 0
    worst = Counter()
    for case, outputs, parts, arms in device_cases(family):
        binaries = set()
        sources = {}
        for arm, args, off in arms:
            row = next(stream)
            assert row["case"] == case
            check_kernel(
                row, "quant_norm" if family == "quant" else family, args, arm, off, inventory or {}
            )
            if off:
                assert row["source_sha256"] == sources[arm]
                off_count += 1
            else:
                sources[arm] = row["source_sha256"]
            binaries.add(row["binary_sha256"])
        assert len(binaries) == len(arms) and len(set(sources.values())) == len(sources)
        check = next(stream)
        assert check["kind"] == "check" and check["case"] == case
        assert check["seeds"] == data[0]["seeds"] and check["outputs"] == outputs
        digests = check["digests"]
        assert len(digests) == len(arms) and len(set(digests)) == 1 and HASH.fullmatch(digests[0])
        limits = check["worst"]
        if family == "lstm":
            assert check["parts"] == parts
            assert limits["hidden"] < 2e-5 and limits["cell"] < 2e-5
            assert limits["reconstructed"] <= 2**-25
        elif family == "quant":
            assert limits["max_int_error"] <= 1 and limits["max_sum_error"] == 0
            assert limits["max_midpoint_distance"] <= 0.001
            assert 0 <= check["changes"] <= args[0] * args[1] * check["seeds"]
            changed += check["changes"]
        else:
            assert limits <= (2e-5 if args[5] == "float" else 2e-3)
            limits = {args[5]: limits}
        assert all(isfinite(v) and v >= 0 for v in limits.values())
        for name, value in limits.items():
            worst[name] = max(worst[name], value)
        total += check["seeds"]
        variants += len(arms)
    assert next(stream, None) is None
    result = dict(
        cases=total // 101,
        inputs=total,
        kernels=variants,
        off=off_count,
        worst=worst,
    )
    if family == "quant":
        result["int8_differences_vs_cpu"] = changed
    return result


def intervals(row):
    """Independent reconstruction for the fixed examples in trace_round4.py."""
    from audit_ub_holes import check_layout

    refs = defaultdict(set)
    loops = defaultdict(list)
    names = row["origins"]
    versions = set(names.values())
    assert all(name.startswith(base + "_ubv") for name, base in names.items())
    assert names.keys() <= row["buffers"].keys() and versions <= row["buffers"].keys()
    for pos, (phase, op, masks) in enumerate(row["ops"], 1):
        if phase:
            loops[phase].append(pos)
        for var, mask in masks.items():
            assert mask in (1, 2, 3)
            refs[var].add(pos)
    for steps in loops.values():
        for var, touches in refs.items():
            inside = set(steps) & touches
            if not inside:
                continue
            _, op, masks = row["ops"][min(inside) - 1]
            base = names.get(var, var)
            full = op in {"cast", "mul", "add", "div", "clamp", "round", "m300_broadcast_mul"}
            copied = op == "copy_gm_to_ub" and base in ("in0_ub", "in1_ub") and base in versions
            expanded = op == "broadcast" and base == "gamma_bc" and base in versions
            if masks[var] != 2 or not (full or copied or expanded):
                touches.update(steps)
    ranges = {v: set(range(min(ts), max(ts) + 1)) for v, ts in refs.items()}
    size = {v: s for v, (_, s) in row["buffers"].items()}
    addresses = {v: a for v, (a, _) in row["buffers"].items()}
    assert check_layout(ranges, size, addresses) == row["peak"]
    live = [
        sum(size[v] for v, steps in ranges.items() if i in steps)
        for i in range(1, len(row["ops"]) + 1)
    ]
    assert max(live) == row["live"], (row["family"], row["arm"], max(live), row["live"])
    return dict(live=live, ranges={v: [min(ts), max(ts)] for v, ts in ranges.items()})


def audit_traces(path, library, inventory):
    data = read(path)
    header(data[0])
    assert data[0]["library_sha256"] == library
    rows = data[1:-1]
    expected = {
        "quant_norm": ["r3", "broadcast", "axis0", "axis1", "both"],
        "lstm": ["r3", "point"],
        "rms": ["r3", "both"],
    }
    assert [(r["family"], r["arm"]) for r in rows] == [
        (f, arm) for f, labels in expected.items() for arm in labels
    ]
    result = {}
    for row in rows:
        key = row["family"], tuple(row["args"]), row["arm"]
        assert row["kind"] == "trace" and HASH.fullmatch(row["source"])
        if key in inventory:
            other = inventory[key]
            for field in ("live", "peak"):
                assert other[field] == row[field]
            if "source" in other:
                assert other["source"] == row["source"]
        counts = Counter(op for _, op, _ in row["ops"])
        assert counts["m300_broadcast_mul"] == {
            "axis0": 2,
            "axis1": 1,
            "both": 3 if key[0] == "quant_norm" else 2,
        }.get(key[2], 0)
        intervals(row)
        result[f"{key[0]}/{key[2]}"] = [row["peak"], row["live"], len(row["ops"])]
    return result


def audit_all(folder, library):
    from statistics import median
    from audit_round4_timing import (
        alignment_effects,
        center,
        fixed_effects,
        handle_spread,
        metadata_sensitivity,
        repeated_controls,
        summary,
    )
    from check_round4_selection import audit_selected
    from quant_tile_cost import audit_selection
    from qwen_round4 import SPECS, audit_qwen
    from round4_timing import SUITES
    from scan_round4_models import audit_models
    from time_round4_pass import audit_pass
    from view_round4 import collect, render

    costs = audit_pass(folder)
    groups = {tag: summary(folder, tag) for tag in SUITES}
    assert all(g["library"] == library for g in groups.values())
    selection = audit_selection(folder, groups)
    choices = selection["choices"]
    selected = audit_selected(folder, choices, groups["validation"])
    extra = dict(
        pass_us=costs,
        repeated_controls=repeated_controls(folder, groups),
        models_replayed=audit_models(folder, library),
        tasks={k: g["tasks"] for k, g in groups.items()},
        sensitivity={k: metadata_sensitivity(g) for k, g in groups.items()},
        handle_spread={k: handle_spread(g) for k, g in groups.items()},
        fixed=fixed_effects(groups["fixed"]),
        hidden_lstm=fixed_effects(groups["hidden"]),
        alignment=alignment_effects(folder, groups["alignment"]),
        qwen={
            tag: audit_qwen(folder, tag, library, groups["validation"])
            for tag in SPECS
            if (folder / f"{tag}.jsonl").is_file()
        },
    )
    if (folder / "replica").is_dir():
        alternate = summary(folder / "replica", "calibration")
        other = audit_selection(folder / "replica", {**groups, "calibration": alternate})
        first = groups["calibration"]
        assert first["checks"] == alternate["checks"]
        assert first["binaries"].keys() == alternate["binaries"].keys()
        same_binary = 0
        changes = []
        for key, signature in first["binaries"].items():
            ref = alternate["binaries"][key]
            assert signature[0] == ref[0] and signature[2] == ref[2]
            same_binary += signature[1] == ref[1]
            case, name = key
            old = center(alternate["cases"][case][name])
            new = center(first["cases"][case][name])
            changes.append(abs(100 * (new / old - 1)))
        extra["replica"] = {
            "tasks": alternate["tasks"],
            "sensitivity": metadata_sensitivity(alternate),
            "handle_spread": handle_spread(alternate),
            "same_binary": same_binary,
            "median_absolute_delta_pct": round(median(changes), 4),
            "matching_choices": {
                arm: sum(pick[arm] == other["choices"][k][arm] for k, pick in choices.items())
                for arm in ("tuned_r3", "tuned_axis0")
            },
        }
    html = render(collect(folder, groups, choices, selected))
    assert (folder / "explore.html").read_text() == html
    return {**extra, **selection}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=DATA)
    parser.add_argument("--all", action="store_true", help="Also verify timings, choices and HTML")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Keep assertions enabled")
    summary, library, layouts = audit_scan(args.folder / "scan.jsonl")
    summary["plans"] = audit_traces(args.folder / "traces.jsonl", library, layouts)
    for family in ("lstm", "rms", "quant"):
        summary[family] = audit_device(args.folder / (family + ".jsonl"), family, library, layouts)
    if args.all:
        summary.update(audit_all(args.folder, library))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
