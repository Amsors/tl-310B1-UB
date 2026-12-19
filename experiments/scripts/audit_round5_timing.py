"""Replay each recorded call, select E from its pilot, then compare on disjoint runs."""

from collections import defaultdict
import json
from math import exp, log
import random
from statistics import median

from audit_round4 import HASH, check_board
from audit_round4_timing import (
    Tasks,
    center,
    check_output,
    compare,
    evidence,
    handle_spread,
    metadata_sensitivity,
    read_batches,
    summarize_samples,
    summary as old_summary,
)
from audit_round5_plans import check_split, digest, gate
from round4_timing import suite as old_suite
from round5_cases import R4, STAGES
from round5_grid import grid_path
from round5_split import settings

DEVICE = ("profile", "profile2")
HOST = ("main", "repeat")
SAMPLED = ("pilot", *DEVICE)


def control_data(folder, stage, lib):
    rows = list(map(json.loads, evidence(folder, stage + ".jsonl").splitlines()))
    run = rows[0]
    assert run["kind"] == "run" and run["stage"] == stage and run["library"] == lib
    assert rows[-1]["kind"] == "end"
    check_board(rows)
    return run, iter(rows[1:-1])


def validate_widths(entry, row, trials):
    sizes = {v.name: v.width for v in entry["variants"]}
    counts = row["vs_D"]
    assert set(counts) == set(map(str, sizes.values()))
    assert counts[str(sizes[entry["picks"]["D"]])] == [0, 0, 0]
    m, n = entry["variants"][0].args[:2]
    first = counts[str(next(iter(sizes.values())))]
    for v in entry["variants"]:
        changed, scale, worst = counts[str(v.width)]
        assert (
            0 <= changed <= m * n * trials
            and 0 <= scale <= m * trials
            and worst == int(changed > 0)
        )
        same = row["output"][v.name] == row["output"][entry["picks"]["D"]]
        assert same == (changed == scale == 0)
    # If D uses the first width, the two independently recorded comparisons must agree.
    if first[:2] == [0, 0]:
        assert sum(t[0] for t in counts.values()) == row["changed"]
        assert sum(t[1] for t in counts.values()) == row["scale_changed"]


def read_stage(folder, tag, stage, lib, plans, tasks):
    run, stream = control_data(folder, stage, lib)
    assert run["suite"] == tag and run["flags"] == ["-O2"]
    assert run["grid"] == digest(grid_path(folder.parent, tag))
    opts = settings(tag, stage)
    assert all(run[k] == v for k, v in opts.items())
    rng = random.Random(opts["seed"])
    cases = list(plans)
    rng.shuffle(cases)
    assert run["cases"] == cases
    signatures = {}
    variants = {k: v["variants"] for k, v in plans.items()}
    for case in cases:
        seen = set()
        for v in variants[case]:
            row = next(stream)
            expected = plans[case]["selected"][v.name]
            assert row["kind"] == "kernel" and (row["case"], row["name"]) == (case, v.name)
            assert row["source"] == expected["source"] and row["peak"] == expected["peak"]
            assert row["blocks"] == v.blocks
            assert HASH.fullmatch(row["binary"]) and row["binary"] not in seen
            seen.add(row["binary"])
            signatures[case, v.name] = row["source"], row["binary"], row["peak"]
    if stage == "prepare":
        checks = {}
        for case in cases:
            checks[case] = row = next(stream)
            check_output(row, case, variants[case], opts["trials"])
            if tag == "width":
                validate_widths(plans[case], row, opts["trials"])
        assert next(stream, None) is None
        return signatures, checks, {}
    assert (tasks is not None) == (stage in SAMPLED)
    checks, samples = read_batches(stream, run, signatures, variants, rng, tasks)
    assert set(samples) == set(signatures)
    return signatures, checks, samples


def summary(root, tag, lib, plans):
    folder = root / tag
    binaries, extended, _ = read_stage(folder, tag, "prepare", lib, plans, None)
    results = {
        case: {v.name: {"bytes": binaries[case, v.name][2]} for v in plan["variants"]}
        for case, plan in plans.items()
    }
    counts, missing = {}, {}
    checks = None
    for stage in STAGES[1:]:
        tasks = Tasks(evidence(folder, stage + ".csv")) if stage in SAMPLED else None
        sig, validation, samples = read_stage(folder, tag, stage, lib, plans, tasks)
        assert sig == binaries
        if checks is None:
            checks = validation
            for case, r in extended.items():
                assert r["first_seven"] == checks[case]["output"]
        assert checks == validation
        if tasks:
            counts[stage] = tasks.finish()
            missing[stage] = {k: tasks.missing_by_phase[k] for k in ("check", "warmup", "timed")}
            assert sum(missing[stage].values()) == counts[stage][1]
            opts = settings(tag, stage)
            assert counts[stage][0] == len(binaries) * 3 * (
                opts["trials"] + (opts["repeats"] + opts["warmup"]) * opts["batch"]
            )
        summarize_samples(results, samples, stage, tasks)
    return dict(
        tasks=counts,
        missing=missing,
        cases=results,
        binaries=binaries,
        checks=checks,
        extended=extended,
    )


def rate(a, b):
    return 100 * (a / b - 1)


def handle_order(pairs, stages=DEVICE):
    """Do all three per-handle medians beat every control handle in both processes?"""
    counts = dict(faster=0, slower=0, mixed=0, shared=0)
    for candidate, base in pairs:
        if candidate is base:
            counts["shared"] += 1
            continue
        samples = [(candidate[s]["handles"], base[s]["handles"]) for s in stages]
        if all(max(x) < min(y) for x, y in samples):
            counts["faster"] += 1
        elif all(min(x) > max(y) for x, y in samples):
            counts["slower"] += 1
        else:
            counts["mixed"] += 1
    return counts


def ratio(row, base, stages=DEVICE):
    return median(
        rate(t, base[s]["paired"][i]) for s in stages for i, t in row[s]["paired"].items()
    )


def effects(row, base, stages=DEVICE, interval=False):
    """Point estimates use unrounded repeated pairs, including for the 1% threshold."""
    delta = ratio(row, base, stages)
    result = dict(delta=delta, processes=[ratio(row, base, (s,)) for s in stages])
    if interval:
        result["ci"] = [0.0, 0.0] if row is base else compare(row, base, stages == DEVICE)[1:]
    return result


def describe(contrasts):
    delta = {k: r["delta"] for k, r in contrasts.items()}
    worst = max(delta, key=delta.get)
    return dict(
        n=len(delta),
        median=round(median(delta.values()), 3),
        mean_geo=round(
            100 * (exp(sum(log(1 + x / 100) for x in delta.values()) / len(delta)) - 1), 3
        ),
        faster=sum(v < 0 for v in delta.values()),
        faster_both=sum(max(r["processes"]) < 0 for r in contrasts.values()),
        slower_both=sum(min(r["processes"]) > 0 for r in contrasts.values()),
        faster_by_1=sum(v < -1 for v in delta.values()),
        tied=sum(v == 0 for v in delta.values()),
        slower_by_1=sum(v > 1 for v in delta.values()),
        slower_by_1_both=sum(min(r["processes"]) > 1 for r in contrasts.values()),
        worst=round(delta[worst], 3),
        worst_case=worst,
    )


def chosen(rows, picks, variants):
    """Keep the selector blind to both final device runs. Break exact ties in grid order."""

    def pilot(name):
        return rows[name]["pilot"]["us"]

    frozen = {k: v for k, v in picks.items() if v is not None}
    frozen["E"] = min(rows, key=pilot)
    if len({v.width for v in variants}) > 1:
        w = next(v.width for v in variants if v.name == picks["D"])
        frozen["pilot_same_width"] = min((v.name for v in variants if v.width == w), key=pilot)
    return frozen


def contrasts(results, plans, *, interval=True):
    out = {}
    for case, entry in plans.items():
        rows = results["cases"][case]
        picks = chosen(rows, entry["picks"], entry["variants"])
        best = min(rows, key=lambda name: center(rows[name]))
        ds = rows[picks["D"]]
        # A simple width heuristic may alias E and appear first in the dict.
        detailed = {picks[k] for k in ("A", "B", "C", "E")}
        selection = dict(
            picks=picks,
            best=best,
            us={k: center(rows[name]) for k, name in picks.items()},
            gap={k: rate(center(rows[v]), center(rows[best])) for k, v in picks.items()},
        )
        for key, stages in (("device", DEVICE), ("host", HOST)):
            memo = {}
            change = {}
            for label, name in picks.items():
                if name not in memo:
                    memo[name] = effects(ds, rows[name], stages, interval and name in detailed)
                change[label] = memo[name]
            selection[key] = change
        out[case] = selection
    return out


def aggregate(rows):
    out = {}
    for label in dict.fromkeys(k for row in rows.values() for k in row["picks"]):
        items = {case: r for case, r in rows.items() if label in r["picks"]}
        changed = {k: r for k, r in items.items() if r["picks"]["D"] != r["picks"][label]}
        gaps = [r["gap"][label] for r in items.values()]
        out[label] = dict(
            gap=dict(
                median=round(median(gaps), 3),
                worst=round(max(gaps), 3),
                within_1=sum(x <= 1 for x in gaps),
                best=sum(x == 0 for x in gaps),
            ),
            matches_D=len(items) - len(changed),
            **{
                s: describe({case: r[s][label] for case, r in items.items()})
                for s in ("host", "device")
            },
        )
        if 0 < len(changed) < len(items):
            out[label]["different_programs"] = describe(
                {case: r["device"][label] for case, r in changed.items()}
            )
    return out


def sensitivity(data, *, select=True):
    """Discard whole rounds with incomplete counters, also retest the pilot's decision."""
    changed = []
    discarded = 0
    drift = 0
    for case, rows in data["cases"].items():
        clean = {}
        for name, row in rows.items():
            first = row["pilot"]
            skipped = first["incomplete"]
            kept = [v for i, v in first["paired"].items() if i not in skipped]
            assert kept
            discarded += len(skipped)
            clean[name] = median(kept)
            drift = max(drift, abs(rate(clean[name], first["us"])))
        if select and min(clean, key=clean.get) != min(
            rows, key=lambda name: rows[name]["pilot"]["us"]
        ):
            changed.append(case)
    return dict(
        missing_by_phase=data["missing"],
        formal=metadata_sensitivity(data),
        pilot=dict(discarded_rounds=discarded, largest_drift_pct=round(drift, 5), changed=changed),
        handles=handle_spread(data),
    )


def accuracy(data, plans):
    worst = defaultdict(float)
    by_type = defaultdict(dict)
    changed = defaultdict(lambda: [0, 0, 0, 0, 0])
    for case, r in data["extended"].items():
        variant = plans[case]["variants"][0]
        dtype = variant.args[5] if variant.family == "rms" else variant.args[-1]
        group = by_type[variant.family + "/" + dtype]
        for k, v in r["worst"].items():
            worst[k] = max(worst[k], v)
            group[k] = max(group.get(k, 0), v)
        if "vs_D" in r:
            entry = plans[case]
            picks = chosen(data["cases"][case], entry["picks"], entry["variants"])
            m, n = entry["variants"][0].args[:2]
            sizes = {v.name: str(v.width) for v in entry["variants"]}
            for label, name in picks.items():
                diff, scale, maximum = r["vs_D"][sizes[name]]
                row = changed[label]
                row[0] += diff
                row[1] += scale
                row[2] = max(row[2], maximum)
                row[3] += m * n * 101
                row[4] += m * 101
    return dict(worst=dict(worst), by_type=dict(by_type), width_vs_D=dict(changed))


def historical():
    """Use the original calibration run for two repeated fixed observations."""
    records = {}
    n = 0
    for tag in ("calibration", "validation", "alignment", "fixed"):
        data = old_summary(R4, tag)
        for case, variants in old_suite(tag).items():
            values = data["cases"][case]
            for v in variants:
                if v.family != "quant_norm" or v.arm != "axis0":
                    continue
                base = v.name.replace("axis0", "r3")
                if base not in values:
                    continue
                n += 1
                records.setdefault(v.args, effects(values[v.name], values[base]))
    assert n == 86 and len(records) == 84
    return {
        name: describe(
            {
                "x".join(str(args[i]) for i in (0, 1, 4, 5)): r
                for args, r in records.items()
                if gate(args) == wanted
            }
        )
        for name, wanted in (("accepted", True), ("excluded", False))
    }


def matched_tiles(plans, data):
    """Separate rewriting gains from a change in row count or reduction order."""
    groups = defaultdict(lambda: defaultdict(dict))
    for case, entry in plans.items():
        times = data["cases"][case]
        by_source = {r["source"]: times[name] for name, r in entry["selected"].items()}
        for tile, choices in entry["rows"].items():
            if choices["r3"]["status"] != "fits":
                continue
            family = entry["variants"][0].family
            if family == "quant_norm":
                family = "accepted" if choices["balanced"]["reason"] == "screen" else "excluded"
            base = by_source[choices["r3"]["source"]]
            for arm, row in choices.items():
                if arm in ("r3", "capacity") or row["status"] != "fits":
                    continue
                groups[family][arm][case + "/" + tile] = effects(by_source[row["source"]], base)
    return {k: {arm: describe(pairs) for arm, pairs in g.items()} for k, g in groups.items()}


def split_effects(plans, cases, *, followup=False, detail=False):
    """Pair each incremental rewrite directly. Never subtract two aggregate percentages."""
    rows = {}
    pairs = ["S_vs_A", "F_vs_S", "F_vs_A"]
    if followup:
        pairs.extend(["D_vs_A", "P_vs_D", "P_vs_A"])
    stages = (
        {"device": DEVICE, "host": HOST, "pilot": ("pilot",)} if followup else {"device": DEVICE}
    )
    for case, spec in plans.items():
        first = spec["variants"][0]
        if first.family != "quant_norm":
            continue
        times = {r["source"]: cases[case][k] for k, r in spec["selected"].items()}
        widths = {spec["selected"][v.name]["source"]: v.width for v in spec["variants"]}
        for tile, arms in spec["rows"].items():
            if arms["r3"]["status"] != "fits":
                continue
            screened = arms["balanced"]["reason"] == "screen"
            key = case if followup else case + "/" + tile
            assert key not in rows
            width = widths[arms["r3"]["source"]]
            programs = {
                label: times[arms[arm]["source"]]
                for label, arm in (
                    ("A", "r3"),
                    ("S", "broadcast"),
                    ("F", "axis0"),
                    ("D", "balanced"),
                )
            }
            assert programs["D"] is programs["F" if screened else "A"]
            if followup:
                programs["P"] = programs["F" if screened else "S"]
            row = rows[key] = dict(
                tile=tile,
                trips=first.args[1] // width,
                screened=screened,
                us={k: center(v) for k, v in programs.items()},
                span={k: v["bytes"] for k, v in programs.items()},
            )
            for name, which in stages.items():
                group = row[name] = {}
                for pair in pairs:
                    a, b = pair.split("_vs_")
                    group[pair] = effects(
                        programs[a], programs[b], which, interval=detail and name == "device"
                    )
    sets = {"all": rows}
    for label, flag in (("accepted", True), ("excluded", False)):
        sets[label] = {k: v for k, v in rows.items() if v["screened"] is flag}
    if followup:
        for label, items in list(sets.items()):
            for trips in (2, 11):
                part = {k: v for k, v in items.items() if v["trips"] == trips}
                assert len(part) == (16 if label == "all" else 8)
                sets[f"{label}_{trips}"] = part
    result = {}
    for name in stages:
        result[name] = {
            tag: {p: describe({k: r[name][p] for k, r in group.items()}) for p in pairs}
            for tag, group in sets.items()
        }
    if followup:
        # Use unrounded pairs at the threshold, independent of reporting precision.
        group = sets["excluded"]
        observed = result["device"]["excluded"]
        s, f = observed["S_vs_A"], observed["F_vs_S"]
        split = median(v["device"]["S_vs_A"]["delta"] for v in group.values())
        extra = median(v["device"]["F_vs_S"]["delta"] for v in group.values())
        result["criteria"] = dict(
            split=split < -1 and s["faster_both"] >= 12,
            fusion=extra > 1 and f["slower_both"] >= 12,
            no_regression_over_one=s["slower_by_1"] == 0,
        )
    if detail:
        result["cases"] = rows
    return result


def split_report(folder, lib, *, detail=False):
    plans = check_split(folder, lib)
    layouts = defaultdict(set)
    saved, exact, smaller = [], 0, 0
    for p in plans.values():
        first = p["variants"][0]
        rows, width = first.args[4:6]
        arms = p["rows"][first.name]
        a, s, f = (arms[k] for k in ("r3", "broadcast", "axis0"))
        layouts[rows, width].add(tuple(r["layout"] for r in (a, s, f)))
        saved.append(a["peak"] - s["peak"])
        exact += saved[-1] == rows * width
        smaller += f["peak"] < s["peak"] < a["peak"]
    data = summary(folder, "split", lib, plans)
    ranges = defaultdict(list)
    for name, p in plans.items():
        vs = p["variants"]
        a, s, f = (data["cases"][name][v.name] for v in vs)
        group = "accepted" if gate(vs[0].args) else "excluded"
        ranges[group + "_S_vs_A"].append((s, a))
        ranges[group + "_F_vs_S"].append((f, s))
    return dict(
        tasks=data["tasks"],
        handle_order={k: handle_order(pairs) for k, pairs in ranges.items()},
        layout=dict(
            tiles=len(layouts),
            equal_across_trips=sum(len(ls) == 1 for ls in layouts.values()),
            decreasing=smaller,
            split_saves_rows_times_width=exact,
            saved_range=[min(saved), max(saved)],
        ),
        quality=sensitivity(data, select=False),
        accuracy=accuracy(data, plans),
        **split_effects(plans, data["cases"], followup=True, detail=detail),
    )


def pooled(groups, cases):
    """Give each input one vote for selection, and each feasible tile one vote for screening."""
    plans = {case: p for group in groups.values() for case, p in group.items()}
    assert set(plans) == set(cases) and len(plans) == 48
    same = matched_tiles(plans, dict(cases=cases))
    assert sum(g["balanced"]["n"] for g in same.values()) == 79
    assert same["accepted"]["balanced"]["n"] == 44
    strict = {k: p for k, p in plans.items() if k not in groups["width"]}
    assert len(strict) == 42
    records = contrasts(dict(cases=cases), strict, interval=False)
    increments = split_effects(plans, cases)["device"]
    assert increments["all"]["S_vs_A"]["n"] == 59
    load_checks = {
        label: handle_order(
            (cases[k][r["picks"]["D"]], cases[k][r["picks"][label]]) for k, r in records.items()
        )
        for label in "ABCE"
    }
    return dict(
        same_tile_vs_A=same,
        fixed_width=aggregate(records),
        increments=increments,
        handle_order=load_checks,
    )


def report(plans, data, detail=False):
    entries = contrasts(data, plans, interval=detail)
    result = dict(
        tasks=data["tasks"],
        quality=sensitivity(data),
        accuracy=accuracy(data, plans),
        comparisons=aggregate(entries),
        same_tile_vs_A=matched_tiles(plans, data),
    )
    if detail:
        result["cases"] = entries
    return result
