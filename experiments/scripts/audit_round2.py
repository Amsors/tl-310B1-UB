"""Check the round-two JSONL records and summarize memory, accuracy and paired timings."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from math import isfinite
from pathlib import Path
import random
import re
from statistics import median

from inspect_ub import SourceAudit, compare_kernels


def paired_ms(values, reference):
    """Pair the same repeat, then resample those pairs for a descriptive 95% interval."""
    assert values.keys() == reference.keys()
    change = [100 * (values[i] / reference[i] - 1) for i in sorted(values)]
    rng = random.Random(310)
    boot = sorted(median(rng.choices(change, k=len(change))) for _ in range(2000))
    return dict(
        median_ms=median(values.values()),
        delta_pct=median(change),
        interval_pct=[boot[49], boot[1949]],
    )


def timing(rows, policies, cases, repeats, warmups, *, qwen=False, metric=None):
    result = {}
    key = "backend" if qwen else "policy"
    time = metric or ("total_ms" if qwen else "ms")
    times = defaultdict(dict)
    for row in rows:
        if row["kind"] not in ("warmup", "request"):
            continue
        group = (row["case"], row[key])
        i = row["repeat"]
        assert row["kind"] == ("warmup" if i <= 0 else "request")
        assert i not in times[group] and isfinite(row[time]) and row[time] > 0
        times[group][i] = row[time]
    if repeats + warmups == 0:
        assert not times
        return result
    assert len(times) == len(policies) * len(cases)
    for case in cases:
        series = {}
        for policy in policies:
            raw = times[case, policy]
            assert sorted(raw) == list(range(1 - warmups, repeats + 1))
            series[policy] = {i: t for i, t in raw.items() if i > 0}
        if repeats:
            result[case] = {p: paired_ms(series[p], series[policies[0]]) for p in policies}
    if repeats:
        # One full pass over the cases per repeat. Preserve the pairing and
        # avoid treating measurements of different cases as independent rounds.
        totals = {
            p: {i: sum(times[c, p][i] for c in cases) for i in range(1, repeats + 1)}
            for p in policies
        }
        result["_suite"] = {p: paired_ms(totals[p], totals[policies[0]]) for p in policies}
    return result


def stages(rows, policies, cases, meta):
    result = {}
    for field in ("prefill_ms", "ttft_ms"):
        data = timing(
            rows, policies, cases, meta["repeats"], meta["warmups"], qwen=True, metric=field
        )
        result[field] = {k: v for k, v in data.items() if k != "_suite"}
    return result


def selection(rows, groups):
    """Verify all three paths reached the recorded source and only retries differ."""
    from bench_selection import operand_bytes

    meta = rows[0]
    assert meta["groups"] == groups and groups and meta["repeats"] > 0
    counts = {case: [1 + len(r["rejected"]) for r in group] for case, group in groups.items()}
    skipped = {
        case: [
            sum(operand_bytes(r["op"], x) > r["budget"] for x, _, _ in r["rejected"]) for r in group
        ]
        for case, group in groups.items()
    }
    totals = defaultdict(dict)
    for row in rows[1:-1]:
        case, policy = row["case"], row["policy"]
        group = groups[case]
        assert row["kind"] in ("warmup", "request")
        assert row["sources"] == [r["source_sha256"] for r in group]
        expected = {
            "known": [1] * len(group),
            "ordered": counts[case],
            "screened": [n - skip for n, skip in zip(counts[case], skipped[case])],
        }
        assert row["attempts"] == expected[policy]
        assert len(row["ns"]) == len(group)
        assert all(isinstance(ns, int) and ns > 0 for ns in row["ns"])
        assert row["ms"] == sum(row["ns"]) * 1e-6
        if row["kind"] == "request":
            totals[case, policy][row["repeat"]] = row["ms"]
    measured = timing(
        rows, ["ordered", "screened", "known"], list(groups), meta["repeats"], meta["warmups"]
    )
    results = {}
    for case, group in groups.items():
        known, ordered = totals[case, "known"], totals[case, "ordered"]
        results[case] = dict(
            kernels=len(group),
            rejected=sum(counts[case]) - len(group),
            skipped=sum(skipped[case]),
            added_ms=median(ordered[i] - known[i] for i in known),
        )
    return dict(plans=results, timings=measured)


def check_buffers(row):
    peak = max((off + size for off, size in row["buffers"].values()), default=0)
    assert row["peak"] == peak
    assert all(
        off >= 0 and size > 0 and off % 32 == size % 32 == 0
        for off, size in row["buffers"].values()
    )
    if row.get("live") is not None:
        assert 0 <= row["live"] <= peak
    if "requested" in row:
        assert peak <= row["requested"] <= 196352
        if row.get("live") is not None:
            assert peak == row["requested"] <= row["budget"]


def check_variant(row, model, compiled, shared):
    """Link the kernel actually executed to its timing and validation records."""
    variant = (model, row["factory"], tuple(row["selected"]))
    source, normalized = row["source_sha256"], row["normalized_sha256"]
    assert all(re.fullmatch("[0-9a-f]{64}", digest) for digest in (source, normalized))
    assert compiled.setdefault((variant, source), row["policy"]) == row["compiled_as"]
    assert shared.setdefault(("normalized", variant), normalized) == normalized, variant
    # A tighter budget may change placement even if the tile stays the same.
    key = ("kernel", variant, row["policy"], row["budget"])
    signature = (source, row["peak"], row["requested"], row["live"], row["buffers"])
    assert shared.setdefault(key, signature) == signature, key


def transfer(rows, shared=None):
    meta = rows[0]
    policies = meta["policies"]
    kernels = defaultdict(dict)
    compiled = {}
    variants = shared if shared is not None else {}
    by_case = defaultdict(dict)
    for row in rows:
        if row["kind"] == "kernel":
            check_buffers(row)
            group = kernels[row["policy"]]
            key = (row["factory"], tuple(row["args"]))
            assert key not in group
            group[key] = row
            check_variant(row, meta["model"], compiled, variants)
            # The same numerical cap can select different tiles when a
            # larger candidate is allowed. Match the actual request too.
            rows_cap = (
                meta.get("max_bn_rows", 8)
                if meta["model"] == "resnet" and "@" in row["policy"]
                else None
            )
            choice = ("selection", meta["model"], rows_cap, row["policy"], key)
            selected = tuple(row["selected"])
            assert variants.setdefault(choice, selected) == selected, choice
            assert all(peak > row["budget"] and peak >= live for _, peak, live in row["rejected"])
        if row["kind"] == "accuracy":
            group = by_case[row["case"]]
            assert row["policy"] not in group and row["cosine"] >= 0.999
            assert 0 <= row["mean_error"] <= row["max_error"] and isfinite(row["max_error"])
            assert len(row["sha256"]) == 64
            for backend in ("cpu", "npu"):
                assert len(set(row[backend])) == len(row[backend]) == 5
                assert all(0 <= index < row["size"] for index in row[backend])
            assert row["top1"] == (row["cpu"][0] == row["npu"][0])
            if "cpu_margin" in row:
                gap = row["cpu_margin"] + row["npu_margin"]
                assert min(row["cpu_margin"], row["npu_margin"]) >= 0
                if not row["top1"]:
                    assert gap <= 2 * row["max_error"] + 1e-6
            assert row["top5_overlap"] == len(set(row["cpu"]) & set(row["npu"]))
            assert row["size"] == (30522 if meta["model"] == "bert" else 1000)
            group[row["policy"]] = row

    assert list(kernels) == policies and by_case
    if "cases" in rows[-1]:
        size = 2067 if meta["model"] == "bert" else 3925
        assert rows[-1]["cases"] == len(by_case) == min(size, meta["limit"] or size)
    else:
        assert len(by_case) == (10 if meta["model"] == "bert" else 6)
    for group in by_case.values():
        assert group.keys() == kernels.keys()
        assert len({(r["sha256"], tuple(r["cpu"]), r.get("target")) for r in group.values()}) == 1
        if shared is not None:
            record = group[policies[0]]
            key = ("transfer", meta["model"], "target" in record, record["case"])
            signature = (record["sha256"], tuple(record["cpu"]), record.get("target"))
            assert shared.setdefault(key, signature) == signature, key
    if shared is not None and "limit" in meta:
        key = ("cases", meta["model"], meta["limit"])
        assert shared.setdefault(key, set(by_case)) == set(by_case), key
    if "city" in by_case:
        assert (
            by_case["city"][policies[0]]["sha256"] == by_case["city_padded"][policies[0]]["sha256"]
        )

    plans = {}
    reference = kernels[policies[0]]
    for policy, group in kernels.items():
        assert group.keys() == reference.keys()
        peak = max(group.values(), key=lambda r: r["peak"])
        plans[policy] = dict(
            kernels=len(group),
            with_ub=sum(r["peak"] > 0 for r in group.values()),
            max_span=peak["peak"],
            peak_op=peak["factory"],
            args=peak["selected"],
            max_requested=max(r["requested"] for r in group.values()),
            reduced=sum(r["peak"] < reference[k]["peak"] for k, r in group.items()),
            increased=sum(r["peak"] > reference[k]["peak"] for k, r in group.items()),
            reselected=sum(r["selected"] != reference[k]["selected"] for k, r in group.items()),
            compiled=sum(r["compiled_as"] == policy for r in group.values()),
            same_sources=[
                q
                for q, others in kernels.items()
                if q != policy
                and all(others[k]["source_sha256"] == r["source_sha256"] for k, r in group.items())
            ],
        )

    outputs = [group[policies[0]] for group in by_case.values()]
    accuracy = dict(
        cases=len(outputs),
        top1_agreement=sum(r["top1"] for r in outputs),
        overlap=sum(r["top5_overlap"] for r in outputs),
        min_cosine=min(r["cosine"] for r in outputs),
        max_error=max(r["max_error"] for r in outputs),
        mean_error=sum(r["mean_error"] for r in outputs) / len(outputs),
        device_bitwise_equal=True,
    )
    if "target" in outputs[0]:
        for backend in ("cpu", "npu"):
            for n in (1, 5):
                accuracy[f"{backend}_top{n}"] = sum(r["target"] in r[backend][:n] for r in outputs)
        if meta["model"] == "bert":
            accuracy["padded_rows"] = dict(Counter(r["rows"] for r in outputs))
            if "tanh_top1" in outputs[0]:
                accuracy["cpu_tanh"] = dict(
                    changed=sum(r["cpu"][0] != r["tanh_top1"] for r in outputs),
                    matches_npu=sum(r["npu"][0] == r["tanh_top1"] for r in outputs),
                    corrected_flips=sum(
                        not r["top1"] and r["npu"][0] == r["tanh_top1"] for r in outputs
                    ),
                    max_error=max(r["tanh_error"] for r in outputs),
                )
        for n in (1, 5):
            for backend, other in (("cpu", "npu"), ("npu", "cpu")):
                accuracy[f"only_{backend}_top{n}"] = sum(
                    r["target"] in r[backend][:n] and r["target"] not in r[other][:n]
                    for r in outputs
                )
        accuracy["disagreements"] = [
            dict(
                case=r["case"],
                cpu=r["cpu_names"][0],
                npu=r["npu_names"][0],
                cpu_margin=r.get("cpu_margin"),
                npu_margin=r.get("npu_margin"),
                error=r["max_error"],
            )
            for r in outputs
            if not r["top1"]
        ]
    result = dict(plans=plans, accuracy=accuracy)
    if meta.get("repeats", 0) + meta.get("warmups", 0):
        result["timings"] = timing(
            rows, policies, sorted(by_case), meta["repeats"], meta["warmups"]
        )
    return result


def scan(rows):
    layouts = rows[1:]
    assert layouts and all(r["kind"] == "layout" for r in layouts)
    assert len({(r["family"], tuple(r["args"])) for r in layouts}) == len(layouts)
    if rows[0].get("wy_boundary") and not rows[0]["first"]:
        assert Counter(r["family"] for r in layouts) == {"wy1": 111, "wy2": 123}
    elif len(rows[0]["families"]) == 16 and not rows[0]["first"]:
        assert len(layouts) == 248
    counts = defaultdict(Counter)
    vs_auto, recovered, bound = [], [], []
    smaller = Counter()
    for r in layouts:
        plans = r["plans"]
        assert set(plans) == {
            "linear",
            "auto",
            "reuse",
            "compact",
            "search",
            "inplace",
            "path",
            "loop",
        }
        assert len(r["input_sha256"]) == 64
        for policy, plan in plans.items():
            counts[policy][plan["status"]] += 1
            if "buffers" in plan:
                check_buffers(plan)
                assert (plan["status"] == "fits") == (plan["peak"] <= rows[0]["budget"])
            if plan["status"] == "error":
                assert "Overlapping fixed UB buffers" in plan["error"]
            if plan["status"] in ("fragmented", "capacity"):
                assert plan["attempted"] > rows[0]["budget"]
                assert (plan["status"] == "capacity") == (plan["live"] > rows[0]["budget"])
        base, loop = plans["compact"], plans["loop"]
        if loop["status"] == "fits":
            if base["status"] != "fits":
                assert len(loop["source_sha256"]) == 64
                recovered.append([r["family"], r["args"], base["attempted"], loop["peak"]])
            elif loop["peak"] < base["peak"]:
                smaller[r["family"]] += 1
        if (plans["auto"]["status"] == "fits") != (loop["status"] == "fits"):
            vs_auto.append([r["family"], r["args"], plans["auto"]["status"], loop["status"]])
        for group, limit in ((plans, rows[0]["budget"]), (r["at_bound"], base.get("live"))):
            if group is not plans and group:
                assert set(group) == {"compact", "search", "path"} and base["peak"] > limit > 0
                for plan in group.values():
                    if plan["status"] == "fits":
                        check_buffers(plan)
                        assert plan["peak"] == limit
            if (
                group
                and group["compact"]["status"] == "fragmented"
                and group["search"]["status"] == "fits"
            ):
                assert len(group["search"]["source_sha256"]) == 64
                assert group["search"]["peak"] <= limit < group["compact"]["attempted"]
                bound.append(
                    [
                        r["family"],
                        r["args"],
                        limit,
                        group["compact"]["attempted"],
                        group["search"]["peak"],
                    ]
                )
    comparisons = {}
    for p, q in (("compact", "auto"), ("loop", "auto"), ("loop", "compact")):
        spans = [
            (r["plans"][p]["peak"], r["plans"][q]["peak"])
            for r in layouts
            if r["plans"][p]["status"] == r["plans"][q]["status"] == "fits"
        ]
        savings = [100 * (1 - x / y) for x, y in spans if y]
        comparisons[f"{p}_vs_{q}"] = dict(
            paired=len(spans),
            smaller=sum(x < y for x, y in spans),
            equal=sum(x == y for x, y in spans),
            larger=sum(x > y for x, y in spans),
            nonzero_reference=len(savings),
            median_saving_pct=median(savings) if savings else None,
        )
    return dict(
        cases=len(layouts),
        unique_inputs=len({r["input_sha256"] for r in layouts}),
        counts=counts,
        comparisons=comparisons,
        loop_recovered=recovered,
        loop_vs_auto=vs_auto,
        smaller=smaller,
        extra_caps=sum(bool(r["at_bound"]) for r in layouts),
        search_recovered=bound,
    )


def depthwise(rows):
    meta = rows[0]
    shapes = [tuple(s) for s in meta["shapes"]]
    policies = meta["policies"]
    plans, hashes = defaultdict(dict), defaultdict(dict)
    for row in rows[1:-1]:
        shape, policy = tuple(row["shape"]), row["policy"]
        if row["kind"] == "kernel":
            assert policy not in plans[shape] and row["status"] == "fits"
            check_buffers(row)
            assert len(row["source_sha256"]) == 64 and row["peak"] <= 196352
            plans[shape][policy] = row["peak"]
        else:
            assert row["kind"] == "check" and row["changed"] == row["max_error"] == 0
            group = hashes[shape, row["seed"]]
            assert policy not in group and len(row["sha256"]) == 64
            group[policy] = row["sha256"]
    assert list(plans) == shapes and len(hashes) == len(shapes) * meta["seeds"]
    for shape in shapes:
        assert list(plans[shape]) == policies
        for seed in range(meta["seeds"]):
            group = hashes[shape, seed]
            assert list(group) == policies and len(set(group.values())) == 1
    return dict(
        plans={"x".join(map(str, s)): v for s, v in plans.items()},
        cases=len(hashes),
        runs=len(hashes) * len(policies),
        elements=sum(nc * width for nc, _, width in shapes) * meta["seeds"],
        max_error=0,
    )


def quant(rows):
    plans = {}
    checks = defaultdict(dict)
    for r in rows:
        if r["kind"] == "kernel":
            key = tuple(r["shape"][:2])
            if r["status"] == "fits":
                check_buffers(r)
                assert r["peak"] <= 196352
            assert r["policy"] not in plans.setdefault(key, {})
            plans[key][r["policy"]] = r.get("peak", r["status"])
        elif r["kind"] == "check":
            group = checks[r["m"], r["n"], r["seed"]]
            assert r["identical"] and r["max_sum_error"] == 0 and r["max_int_error"] <= 1
            assert len(r["sha256"]) == 64 and r["max_scale_error"] < 1e-5
            assert r["policy"] not in group
            group[r["policy"]] = r
    if "shapes" in rows[0]:
        assert list(plans) == [tuple(shape[:2]) for shape in rows[0]["shapes"]]
    else:
        assert len(plans) == 8
    assert len(checks) == len(plans) * rows[0]["seeds"]
    outputs = []
    for (m, n), kernels in plans.items():
        assert list(kernels) == rows[0]["policies"]
        for seed in range(rows[0]["seeds"]):
            group = checks[m, n, seed]
            assert set(group) == {key for key, v in kernels.items() if isinstance(v, int)}
            assert len({r["sha256"] for r in group.values()}) == 1
            assert group
            outputs.append(next(iter(group.values())))
    return dict(
        cases=len(outputs),
        paired=sum(len(v) > 1 for v in checks.values()),
        runs=sum(map(len, checks.values())),
        elements=sum(r["m"] * r["n"] for r in outputs),
        changed=sum(r["changed"] for r in outputs),
        max_int_error=max(r["max_int_error"] for r in outputs),
        max_midpoint_distance=max(r["max_midpoint_distance"] for r in outputs),
        max_scale_error=max(r["max_scale_error"] for r in outputs),
        plans={f"{m}x{n}": v for (m, n), v in plans.items()},
    )


def reduction_pairs(records, m, n, count, fixed_width):
    assert [r["seed"] for r in records] == list(range(count))
    for r in records:
        a, b = r["fixed"], r["wide"]
        for result in (a, b):
            assert result["max_sum_error"] == 0 and result["max_int_error"] <= 1
            assert 0 <= result["max_scale_error"] < 1e-5
            assert 0 <= result["changed"] <= m * n and len(result["sha256"]) == 64
        assert abs(a["changed"] - b["changed"]) <= r["changed"] <= a["changed"] + b["changed"]
        assert r["max_int_error"] == int(r["changed"] > 0)
        assert 0 <= r["changed_scales"] <= m and 0 <= r["max_scale_error"] < 1e-5
        assert (r["changed_scales"] > 0) == (r["max_scale_error"] > 0)
        same = not (r["changed"] or r["changed_scales"])
        assert (a["sha256"] == b["sha256"]) == same
        if fixed_width:
            assert a == b
    return dict(
        cases=count,
        elements=m * n * count,
        scales=m * count,
        changed=sum(r["changed"] for r in records),
        changed_scales=sum(r["changed_scales"] for r in records),
        max_scale_error=max(r["max_scale_error"] for r in records),
        max_int_error=max(r["max_int_error"] for r in records),
        fixed_vs_cpu=sum(r["fixed"]["changed"] for r in records),
        wide_vs_cpu=sum(r["wide"]["changed"] for r in records),
        max_midpoint_distance=max(
            r[width]["max_midpoint_distance"] for r in records for width in ("fixed", "wide")
        ),
    )


def quant_tiles(rows, shared=None):
    meta = rows[0]
    policies = meta["policies"]
    cases = [f"{m}x{n}" for m, n in meta["shapes"]]
    plans, hashes, errors = defaultdict(dict), {}, defaultdict(dict)
    pairs = defaultdict(list)
    for r in rows:
        if r["kind"] == "pair":
            pairs[r["case"]].append(r)
        if r["kind"] == "kernel":
            check_buffers(r)
            p = plans[r["case"]]
            assert r["policy"] not in p and r["peak"] <= meta["budget"]
            n = int(r["case"].split("x")[1])
            assert (
                r["iterations"] * r["tile"] == n and 64 <= r["tile"] <= 1024 and r["tile"] % 64 == 0
            )
            required = [t for t in range(1024, r["tile"], -64) if n % t == 0]
            if r["policy"] == "loop":
                required = []
            assert [entry["tile"] for entry in r["rejected"]] == required
            for entry in r["rejected"]:
                if r["policy"] == "auto":
                    assert entry["status"] == "rejected" and entry["error"]
                else:
                    assert entry["status"] in ("capacity", "fragmented")
                    assert entry["attempted"] > meta["budget"]
            p[r["policy"]] = dict(tile=r["tile"], peak=r["peak"], iterations=r["iterations"])
            if shared is not None:
                key = ("quant", r["case"], r["policy"])
                value = (r["tile"], r["source_sha256"], r["buffers"])
                assert shared.setdefault(key, value) == value, key
        if r["kind"] == "check":
            assert r["max_sum_error"] == 0 and r["max_int_error"] <= 1
            assert r["max_scale_error"] < 1e-5 and len(r["sha256"]) == 64
            key = r["case"], plans[r["case"]][r["policy"]]["tile"]
            assert hashes.setdefault(key, r["sha256"]) == r["sha256"]
            assert r["policy"] not in errors[r["case"]]
            errors[r["case"]][r["policy"]] = r["changed"]
            if shared is not None:
                key = ("quant", r["case"], r["policy"], meta["seed"])
                assert shared.setdefault(key, r["sha256"]) == r["sha256"], key
    assert list(plans) == list(errors) == cases
    for name, case in plans.items():
        assert list(case) == list(errors[name]) == policies
        assert case["auto"]["tile"] == case["loop"]["tile"] == case["compact"]["tile"]
        assert case["loop-wide"]["tile"] >= case["loop"]["tile"]
    assert list(pairs) == (cases if meta.get("pairs") else [])
    by_width = {}
    for (m, n), name in zip(meta["shapes"], pairs):
        same = plans[name]["loop"]["tile"] == plans[name]["loop-wide"]["tile"]
        by_width[name] = reduction_pairs(pairs[name], m, n, meta["pairs"], same)
    # Keep the address policy fixed when isolating the change of tile width.
    by_tile = timing(
        rows,
        ["loop", *(p for p in policies if p != "loop")],
        cases,
        meta["repeats"],
        meta["warmups"],
    )
    return dict(
        plans=plans,
        changed=errors,
        pairs=by_width,
        wider_vs_same_loop={name: v["loop-wide"] for name, v in by_tile.items()},
        timings=timing(rows, policies, cases, meta["repeats"], meta["warmups"]),
    )


def loop_traces(rows):
    from stress_ub_loops import interference, trace

    rng = random.Random(rows[0]["seed"])
    assert rows[0]["cases"] == rows[-1]["cases"] == len(rows) - 2
    changes = Counter()
    savings = []
    for i, row in enumerate(rows[1:-1]):
        assert row["kind"] == "trace" and row["index"] == i
        sizes, loops, outputs = trace(rng)
        assert json.loads(json.dumps((sizes, loops, outputs))) == [
            row["sizes"],
            row["loops"],
            row["outputs"],
        ]
        pairs, bound, _ = interference(sizes, loops, outputs)
        assert bound == row["bound"] and len(pairs) == row["conflicts"]
        for field in ("compact", "loop"):
            offsets = row[field]["offsets"]
            assert len(sizes) == len(offsets) and all(o >= 0 and o % 32 == 0 for o in offsets)
            ends = [o + n * 4 for o, n in zip(offsets, sizes)]
            assert bound <= row[field]["live"] <= row[field]["peak"] == max(ends)
            assert all(ends[a] <= offsets[b] or ends[b] <= offsets[a] for a, b in pairs)
        a, b = row["compact"]["peak"], row["loop"]["peak"]
        changes["smaller" if b < a else "equal" if b == a else "larger"] += 1
        savings.append(100 * (a - b) / a)
    return dict(
        cases=len(savings),
        counts=changes,
        median_saving_pct=median(savings),
        median_among_improved_pct=median(x for x in savings if x > 0)
        if changes["smaller"]
        else None,
        conflicts=sum(r["conflicts"] for r in rows[1:-1]),
        loops=sum(len(r["loops"]) for r in rows[1:-1]),
    )


def vocabulary(rows, shared=None):
    meta = rows[0]
    plans, cpu, generated, calls = {}, {}, {}, defaultdict(dict)
    prompts = {}
    for r in rows:
        if r["kind"] == "kernel":
            assert r["backend"] not in plans
            check_buffers(r)
            assert r["peak"] <= r.get("budget", 196352)
            assert all(peak > r["budget"] for _, peak, _ in r.get("rejected", []))
            plans[r["backend"]] = dict(peak=r["peak"], rows=r["rows"])
            if shared is not None:
                key = ("selector", meta["revision"], r["backend"])
                assert shared.setdefault(key, r["source_sha256"]) == r["source_sha256"], key
        elif r["kind"] == "reference":
            assert r["case"] not in cpu
            cpu[r["case"]] = r["cpu"]
            prompts[r["case"]] = r["input_ids"]
        elif r["kind"] == "selector":
            group = calls[r["backend"]]
            assert r["repeat"] not in group and r["count"] == 32
            assert isfinite(r["us"]) and r["us"] > 0
            group[r["repeat"]] = r["us"]
        elif r["kind"] in ("request", "warmup"):
            assert generated.setdefault(r["case"], r["generated_ids"]) == r["generated_ids"]
            assert len(r["generated_ids"]) == r["actual_tokens"]
    assert (
        set(cpu) == set(generated) == {"short", "chinese", "long"} and calls.keys() == plans.keys()
    )
    assert all(sorted(x) == list(range(1, 32)) for x in calls.values())
    if shared is not None:
        for name in cpu:
            key = ("vocab", meta["revision"], name, meta["steps"])
            result = prompts[name], cpu[name], generated[name]
            assert shared.setdefault(key, result) == result, key
    return dict(
        plans=plans,
        input_tokens={c: len(ids) for c, ids in prompts.items()},
        generated_tokens={c: len(ids) for c, ids in generated.items()},
        cpu_matches={c: cpu[c] == generated[c] for c in cpu},
        selector_us={k: median(v.values()) for k, v in calls.items()},
        selector_delta={
            k: {s: t for s, t in paired_ms(v, calls["plain"]).items() if s != "median_ms"}
            for k, v in calls.items()
        },
        stages=stages(rows, list(plans), sorted(cpu), meta),
        timings=timing(rows, list(plans), sorted(cpu), meta["repeats"], meta["warmups"], qwen=True),
    )


def decoder_timings(rows, shared=None):
    meta = rows[0]
    policies = list(meta["choices"])
    cases = [str(n) for n in meta["lengths"]]
    outputs = {}
    plans = defaultdict(list)
    seen = set()
    extra = defaultdict(list)
    for r in rows[1:-1]:
        backend = r["backend"]
        assert backend in policies
        if r["kind"] == "check":
            pair = (r["case"], backend)
            assert pair not in seen and len(r["logits_sha256"]) == 64
            seen.add(pair)
            assert len(r["input_ids"]) == int(r["case"])
            result = r["input_ids"], r["generated_ids"], r["logits_sha256"]
            assert outputs.setdefault(r["case"], result) == result
            if shared is not None:
                key = ("decoder", meta["revision"], meta["steps"], meta["block"], r["case"])
                assert shared.setdefault(key, result) == result, key
        elif r["kind"] == "tile":
            budget = meta["choices"][backend]["tile_ub_bytes"]
            assert 0 < r["live"] <= r["peak"] <= budget
            assert all(peak > budget for _, peak, _ in r["rejected"])
            plans[backend].append((r["factory"], r["args"], r["peak"]))
            if shared is not None:
                key = ("decoder-tile", budget, r["factory"], tuple(r["args"]))
                assert shared.setdefault(key, r["source_sha256"]) == r["source_sha256"], key
        elif r["kind"] in ("warmup", "request"):
            assert outputs[r["case"]][1] == r["generated_ids"]
            assert len(r["generated_ids"]) == r["actual_tokens"] == len(r["step_ms"])
            if r["kind"] == "request":
                extra[backend].append(r["extra_bytes"])
    assert seen == {(c, p) for c in cases for p in policies}
    assert list(plans) == policies[1:]
    return dict(
        plans=plans,
        outputs_equal=True,
        tokens={c: len(v[1]) for c, v in outputs.items()},
        extra_bytes={k: [min(v), max(v)] for k, v in extra.items()},
        stages=stages(rows, policies, cases, meta),
        timings=timing(rows, policies, cases, meta["repeats"], meta["warmups"], qwen=True),
    )


def decoder_checks(rows, shared):
    """Compare output/cache digests across Qwen3.5 runs, including separate processes."""
    meta = rows[0]
    expected = {
        "real": ["long-en", "eos-en", "real-zh"],
        "boundaries": ["capacity-504"],
        "legacy": [f"synthetic-{n}" for n in (20, 32, 128, 256)],
    }[meta["mode"]]
    assert rows[-1]["kind"] == "board"
    checks = [r for r in rows if r["kind"] == "correctness"]
    assert [r["case"] for r in checks] == expected
    budget = meta.get("tile_ub_bytes")
    selected = []
    for r in rows:
        if r["kind"] != "tile":
            continue
        assert 0 < r["live"] <= r["peak"] <= budget
        assert all(peak > budget for _, peak, _ in r["rejected"])
        selected.append([r["factory"], r["args"], r["peak"]])
    if budget is not None:
        assert {r[0] for r in selected} == {
            "vocab_select",
            "zero_delta_cache",
            "delta_recurrence",
            "delta_recurrence_block",
        }

    def digest(key, value):
        assert len(value) == 64
        assert shared.setdefault(key, value) == value, f"Qwen3.5 changed at {key}"

    def cache(key, fields):
        assert set(fields) == {"history", "recurrent", "keys", "values"}
        for field, row in fields.items():
            assert row["exact"] and row["max_abs"] == 0
            digest((key, field), row["block8_sha256"])

    scores = {}
    for r in checks:
        case = r["case"]
        ids = r["ids_block8"]
        assert r["ids_block1"] == ids and 0 < len(ids) <= r["planned_tokens"]
        assert len(r["input_ids"]) + len(ids) - 1 == r["cache_position"] <= meta["capacity"]
        assert len(r["logits_block1_vs_block8"]) == len(ids)
        assert all(x["exact"] for x in r["logits_block1_vs_block8"])
        assert shared.setdefault((case, "input"), r["input_ids"]) == r["input_ids"]
        assert shared.setdefault((case, "ids"), ids) == ids
        digest(case, r["logits_block8_sha256"])
        cache((case, "prefill"), r["cache_after_prefill"])
        cache((case, "decode"), r["cache_after_decode"])
        scores[case] = dict(tokens=len(ids), stop=r["block8_stop"])
        if meta["mode"] == "real":
            errors = r["logits_block8_vs_cpu_aligned"]
            assert len(errors) == len(ids) and r["ids_cpu"] is not None
            scores[case].update(
                cpu_match=r["ids_cpu"] == ids, max_error=max(e["max_abs"] for e in errors)
            )
    if meta["mode"] == "boundaries":
        (cap,) = [r for r in rows if r["kind"] == "capacity"]
        assert cap["overflow_rejected"] and cap["full_position"] == 512
        splits = [r for r in rows if r["kind"] == "split_boundary"]
        assert Counter(r["prefix_tokens"] for r in splits) == {31: 2, 32: 2, 33: 2}
        assert len({tuple(r["chunk_tokens"]) for r in splits}) == 6
        for r in splits:
            key = tuple(r["chunk_tokens"])
            assert r["ids_equal"] and all(x["exact"] for x in r["logits"])
            assert shared.setdefault((key, "resume"), r["resumed_ids"]) == r["resumed_ids"]
            cache(key, r["cache"])
    return dict(scores=scores, selected=selected, budget=budget)


def repeat_stress(rows, shared):
    meta = rows[0]
    assert len(rows) == meta["cases"] + 1
    counts = Counter()
    prefix = (meta["seed"], tuple(meta["tiles"]), meta["irregular"], meta.get("pressure"))
    for i, r in enumerate(rows[1:]):
        assert r["index"] == i and r["kind"] == "layout"
        spans = r["intervals"]
        assert shared.setdefault((prefix, i), spans) == spans
        conflicts = [
            (a, b)
            for a, b in combinations(range(len(spans)), 2)
            if max(spans[a][0], spans[b][0]) <= min(spans[a][1], spans[b][1])
        ]
        assert set(r["layouts"]) == {"linear", "auto", "reuse", "compact", "search"}
        for policy, plan in r["layouts"].items():
            sig = plan["status"], plan.get("offsets")
            assert shared.setdefault((prefix, i, policy), sig) == sig
            if plan["status"] == "rejected":
                continue
            offsets = plan["offsets"]
            assert len(offsets) == len(spans) and all(o >= 0 and o % 32 == 0 for o in offsets)
            ends = [o + size for o, (_, _, size) in zip(offsets, spans)]
            assert all(ends[a] <= offsets[b] or ends[b] <= offsets[a] for a, b in conflicts)
            assert max(ends) == plan["bytes"] >= r["lower_bound"]
            assert (plan["status"] == "fits") == (max(ends) <= meta["budget"])
            counts[policy] += plan["status"] == "fits"
    return dict(cases=meta["cases"], fits=counts)


def tie_trials(rows, shared=None):
    meta = rows[0]
    trials = defaultdict(dict)
    hashes = {}
    for r in rows[1:-1]:
        i = r["index"]
        if r["kind"] == "input":
            assert i not in hashes and len(r["sha256"]) == 64
            hashes[i] = r["sha256"]
        else:
            assert r["kind"] == "trial" and i in hashes
            group = trials[i, r["policy"]]
            assert r["trial"] not in group
            if r["status"] == "fits":
                assert len(r["layout"]) == 64 and 0 < r["peak"] <= 196352
            else:
                assert r["status"] == "rejected" and r["layout"] is None and r["peak"] is None
            group[r["trial"]] = (r["layout"], r["peak"])
    assert len(hashes) == len(meta["cases"])
    assert len(trials) == len(hashes) * len(meta["policies"])
    results = []
    for i, (family, args) in enumerate(meta["cases"]):
        if shared is not None:
            key = ("ties", family, tuple(args))
            assert shared.setdefault(key, hashes[i]) == hashes[i], key
        policies = {}
        for p in meta["policies"]:
            group = trials[i, p]
            assert sorted(group) == list(range(meta["trials"]))
            distinct = set(group.values())
            if p != "auto" or meta.get("expect_stable"):
                assert len(distinct) == 1
            policies[p] = dict(
                accepted=sum(k is not None for k, _ in group.values()),
                layouts=sum(k is not None for k, _ in distinct),
            )
        results.append(dict(family=family, args=args, digest=hashes[i], policies=policies))
    return dict(trials=meta["trials"], results=results)


def check_replication(reference, repeat):
    """Match fixed inputs, diagnostics, code, and requests while changing the timing order."""

    def extract(path):
        controls, order = [], []
        with path.open() as f:
            rows = map(json.loads, f)
            meta = next(rows)
            assert meta["kind"] == "run"
            for field in ("at", "loadavg", "npu_smi"):
                meta.pop(field, None)
            # Quantization keeps a separate input RNG seed.
            seed = meta.pop("order_seed" if meta.get("experiment") == "quant_tiles" else "seed")
            for row in rows:
                if row["kind"] in ("warmup", "request", "selector"):
                    order.append(
                        (
                            row["kind"],
                            row["repeat"],
                            row.get("case"),
                            row.get("policy", row.get("backend")),
                            tuple(row.get("generated_ids", [])),
                        )
                    )
                elif row["kind"] != "end":
                    controls.append(row)
            assert row["kind"] == "end"
        return seed, meta, controls, order

    a, b = extract(reference), extract(repeat)
    assert a[0] != b[0], f"Unchanged order seed for {repeat}"
    assert a[1:3] == b[1:3], f"Different setup or controls for {repeat}"
    assert a[3] != b[3] and Counter(a[3]) == Counter(b[3]), f"Unexpected requests for {repeat}"


def inspect(path, shared=None, sources=None):
    if path.suffix == ".log":
        text = path.read_text()
        (cpu,) = re.findall(r"CPU token IDs = (\[[\d, ]+\])", text)
        (npu,) = re.findall(r"TileLang token IDs = (\[[\d, ]+\])", text)
        (error,) = re.findall(
            r"CPU comparison: token IDs match; max absolute logits error = ([\d.eE+-]+)", text
        )
        tokens = json.loads(cpu)
        assert tokens == json.loads(npu) and tokens and isfinite(float(error)) and float(error) >= 0
        if shared is not None:
            key = ("cli", path.stem.split("-")[0])
            assert shared.setdefault(key, tokens) == tokens
        return dict(cpu_match=True, tokens=tokens, max_error=float(error))
    if path.suffix == ".json":
        data = json.loads(path.read_text())
        kernels = list(data["kernels"].values())
        for row in kernels:
            check_buffers(row)
            if sources is not None:
                sources.check(row)
        assert len(kernels) == data["summary"]["count"]
        assert max(r["peak"] for r in kernels) == data["summary"]["max_span"]
        assert max(r["requested"] for r in kernels) == data["summary"]["max_requested"]
        assert sum(r["peak"] > 0 for r in kernels) == data["summary"]["using_ub"]
        assert (
            sum(r["requested"] > 0 == r["peak"] for r in kernels)
            == data["summary"]["unused_requests"]
        )
        for r in kernels:
            assert len(r["source_sha256"]) == len(r["normalized_sha256"]) == 64
        distinct = len({r["source_sha256"] for r in kernels})
        assert data["summary"].get("distinct_sources", distinct) == distinct
        summary = dict(data["summary"], distinct_sources=distinct)
        if shared is not None and path.stem.endswith("-report"):
            family = path.stem.split("-")[0]
            if family in {"25", "35"}:
                name, reference = shared.setdefault(("jit", family), (path.stem, data["kernels"]))
                if name != path.stem:
                    summary["baseline"] = name
                    summary["comparison"] = compare_kernels(reference, data["kernels"])
        return summary
    with path.open() as handle:
        rows = list(map(json.loads, handle))
    if sources is not None:
        for row in rows:
            if row["kind"] in ("kernel", "tile") and row.get("status", "fits") == "fits":
                sources.check(row)
    if rows[0]["kind"] == "metadata":
        if "mode" in rows[0]:
            return decoder_checks(rows, shared if shared is not None else {})
        if "tiles" in rows[0]:
            return repeat_stress(rows, shared if shared is not None else {})
        return scan(rows)
    assert rows[0]["kind"] == "run" and rows[-1]["kind"] == "end", path
    if "model" in rows[0]:
        return transfer(rows, shared)
    if rows[0].get("experiment") == "selection":
        from bench_selection import groups

        return selection(rows, groups(path.parent))
    experiment = rows[0].get("experiment")
    if experiment in ("ablation", "instances"):
        if experiment == "ablation":
            from bench_ablation import summarize
        else:
            from bench_instances import summarize

        if shared is not None:
            first = shared.setdefault((experiment, rows[0]["arch"]), path)
            if first != path:
                check_replication(first, path)
        return summarize(path.parent, rows)
    if rows[0].get("experiment") == "quant_tiles":
        return quant_tiles(rows, shared)
    if rows[0].get("experiment") == "depthwise":
        return depthwise(rows)
    if rows[0].get("experiment") == "loops":
        return loop_traces(rows)
    if rows[0].get("experiment") == "ties":
        return tie_trials(rows, shared)
    if rows[0].get("experiment") == "decoder":
        return decoder_timings(rows, shared)
    if "seeds" in rows[0]:
        return quant(rows)
    return vocabulary(rows, shared)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument(
        "--reference-root",
        type=Path,
        help="Check timing replications against the original files with the same names",
    )
    parser.add_argument(
        "--sources", type=Path, help="Check generated code in a directory of SHA-256.cu files"
    )
    parser.add_argument(
        "--cache-root",
        type=Path,
        help="Collect matching sources from jit-* caches here into --sources",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Assertions must be enabled")
    if len({p.stem for p in args.files}) != len(args.files):
        parser.error("Use unique filenames for the report keys")
    if args.cache_root and not args.sources:
        parser.error("--cache-root requires --sources")
    sources = SourceAudit(args.sources, args.cache_root) if args.sources else None
    digests = {}
    if args.reference_root:
        for path in args.files:
            reference = args.reference_root / path.name
            check_replication(reference, path)
            inspect(reference, digests, sources)
    report = {path.stem: inspect(path, digests, sources) for path in args.files}
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
