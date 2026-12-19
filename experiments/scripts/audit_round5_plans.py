"""Replay the controller's decisions and public tile selections without a board."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import median

from audit_round4 import HASH, layout
from count_round5 import SOURCE, instrumented
from round4_cases import read, span
from round5_cases import BUDGET, LABELS, R4, REFERENCES, SUITES, cases, check_inputs
from round5_grid import order, read_grid, read_split

ARMS = tuple(LABELS.values())
FORM = ("status", "peak", "live", "attempted", "layout", "versions", "fused", "ops", "source")
CONTROL = {"keep": "r3", "elementwise": "point"}


def signature(plan):
    return tuple(plan.get(k) for k in FORM)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def valid(plan):
    state = plan["status"]
    if state == "error":
        assert plan == {"status": "error", "error": "Overlapping fixed UB buffers"}
        return
    assert 0 <= plan["live"] <= span(plan) and span(plan) % 32 == plan["live"] % 32 == 0
    if state == "fits":
        assert plan["peak"] <= BUDGET and "attempted" not in plan
        assert HASH.fullmatch(plan["source"]) and HASH.fullmatch(plan["layout"])
        assert plan["versions"] >= 0 and plan["fused"] == sum(plan.get("ops", [])[2:])
    else:
        assert set(plan) == {"status", "attempted", "live"} and plan["attempted"] > BUDGET
        assert state == ("capacity" if plan["live"] > BUDGET else "fragmented")


def gate(args):
    # For these validated quantization factories a logical block has two subblocks.
    _, _, _, cols, rows, width, *_ = args
    return 16 <= rows // 2 <= 64 and 64 <= width <= 256 and width % 32 == 0 and cols >= 2 * width


def check_decision(rows, family, args, *, grid=False):
    a, b, c, d = [rows[key] for key in ARMS]
    if family == "flash":
        assert all(r["status"] == "error" for r in rows.values())
        return
    assert all(r["status"] != "error" for r in rows.values())
    pressure = a["status"] != "fits"
    target = b if pressure else a
    assert signature(c) == signature(target)
    if b["status"] == "fits":
        assert d["status"] == "fits"
    for arm, r in (("capacity", c), ("balanced", d)):
        if r["status"] != "fits":
            assert pressure
            continue
        assert r["base_bytes"] == span(a)
        label = CONTROL.get(r["decision"], r["decision"])
        assert r["merged"] == 0
        assert 0 <= r["extra_plans"] <= 5
        if pressure:
            assert r["reason"] == "pressure" and r["extra_plans"] >= 1
        elif arm == "balanced" and family == "quant_norm" and gate(args):
            assert label == "axis0" and r["reason"] == "screen" and r["extra_plans"] == 2
            assert r["peak"] < a["peak"] and r["ops"] == [2, 0, 2, 0]
        else:
            assert label == "r3" and r["reason"] == "fit" and r["extra_plans"] == 0
            assert signature(r) == signature(a)
        if grid:
            manual = ("both" if pressure else "r3") if arm == "capacity" else label
            assert r["match"] == manual and signature(r) == signature(rows[manual])
            if pressure:
                if arm == "capacity":
                    expected = "elementwise" if family == "lstm" else "both"
                elif family == "lstm":
                    expected = "elementwise"
                else:
                    assert family == "quant_norm"
                    expected = "broadcast" if rows["broadcast"]["status"] == "fits" else "axis0"
                assert r["decision"] == expected
        if label in rows:
            assert signature(r) == signature(rows[label])


def check_grid(folder):
    assert check_inputs() == 48
    lib, groups = read_grid(folder)
    assert HASH.fullmatch(lib)
    result = {}
    for tag in SUITES:
        fits, reasons, decisions = Counter(), Counter(), Counter()
        total = kernels = 0
        for key, group in cases(tag):
            item = groups[tag][key]
            kernels += len(item["variants"])
            assert len({row["source"] for row in item["selected"].values()}) == len(
                item["variants"]
            )
            for variant in group:
                total += 1
                rows = item["rows"][variant.name]
                for arm, row in rows.items():
                    valid(row)
                    if arm in REFERENCES:
                        layout(variant.family, variant.kernel_args, arm, row)
                    fits[arm] += row["status"] == "fits"
                check_decision(rows, variant.family, variant.kernel_args, grid=True)
                d = rows["balanced"]
                reasons[d.get("reason", "rejected")] += 1
                decisions[d.get("decision", "rejected")] += 1
        result[tag] = dict(
            inputs=len(groups[tag]),
            candidates=total,
            kernels=kernels,
            fits=fits,
            reasons=reasons,
            decisions=decisions,
        )
    count = sum(r["kernels"] for r in result.values())
    assert count == read(folder / "grid.jsonl")[-1]["kernels"]
    assert sum(r["candidates"] for r in result.values()) == 100
    return lib, groups, result


def check_split(folder, lib):
    """Require a real split and exactly the same static controller as in the first batch."""
    compiler, plans = read_split(folder)
    assert compiler == lib
    strata = Counter()
    for spec in plans.values():
        first = spec["variants"][0]
        rows = spec["rows"][first.name]
        for arm, r in rows.items():
            valid(r)
            if arm != "balanced":
                layout(first.family, first.kernel_args, arm, r)
        a, s, f, d = (rows[k] for k in ("r3", "broadcast", "axis0", "balanced"))
        screened = gate(first.args)
        trips = first.args[1] // first.width
        strata[screened, trips] += 1
        assert a["versions"] < s["versions"] and not (a["fused"] or s["fused"])
        assert f["ops"] == [2, 0, 2, 0]
        assert d["base_bytes"] == a["peak"] and d["merged"] == 0
        assert d["match"] == ("axis0" if screened else "r3")
        assert d["reason"] == ("screen" if screened else "fit")
        assert d["decision"] == ("axis0" if screened else "keep")
        assert d["extra_plans"] == (2 if screened else 0)
        assert signature(d) == signature(rows[d["match"]])
    assert strata == {(s, t): 8 for s in (False, True) for t in (2, 11)}
    return plans


def check_selections(folder, lib, groups):
    records = read(folder / "selected.jsonl")
    assert records[0]["library"] == lib and records[0]["grid"] == digest(folder / "grid.jsonl")
    assert (records[0]["seed"], records[0]["repeats"]) == (5381, 5)
    rng = random.Random(records[0]["seed"])
    stream = iter(records[1:-1])
    result = defaultdict(list)
    for tag in SUITES[1:]:
        for case, vs in cases(tag):
            entry = groups[tag][case]
            for key, arm in LABELS.items():
                r = next(stream)
                assert r["kind"] == "select" and (r["suite"], r["case"], r["arm"]) == (
                    tag,
                    case,
                    arm,
                )
                assert r["name"] == entry["picks"][key]
                refused = []
                for v in order(tag, vs):
                    plan = entry["rows"][v.name][arm]
                    args = (
                        [v.args[1], v.args[-1], v.half]
                        if tag == "hidden"
                        else [*v.args[:2], v.width, v.args[4]]
                    )
                    if plan["status"] == "fits":
                        assert r["args"] == args
                        assert all(r[k] == plan[k] for k in ("peak", "live", "source"))
                        break
                    refused.append([args, plan["attempted"], plan["live"]])
                else:
                    raise AssertionError(case)
                assert r["rejected"] == refused
                result[key].append(r)
            samples = next(stream)
            assert samples["kind"] == "select_times" and (samples["suite"], samples["case"]) == (
                tag,
                case,
            )
            assert len(samples["times_ns"]) == records[0]["repeats"]
            for times in samples["times_ns"]:
                assert list(times) == rng.sample(ARMS, len(ARMS))
                assert all(type(x) is int and x > 0 for x in times.values())
            for key, arm in LABELS.items():
                result[key][-1]["ns"] = median(times[arm] for times in samples["times_ns"])
    assert next(stream, None) is None

    def statistics(rr):
        return dict(
            count=len(rr),
            refused=sum(len(r["rejected"]) for r in rr),
            median_ms=round(median(r["ns"] for r in rr) / 1e6, 3),
            total_ms=round(sum(r["ns"] for r in rr) / 1e6, 3),
        )

    return {
        a: dict(
            **statistics(rr),
            by_suite={tag: statistics([r for r in rr if r["suite"] == tag]) for tag in SUITES[1:]},
        )
        for a, rr in result.items()
    }


def replay(folder, lib, file):
    rows = read(folder / file)
    ref = R4 / file
    old = read(ref)
    assert rows[0]["reference"] == digest(ref) and rows[0]["library"] == lib
    assert len(rows) == len(old) and rows[0]["budget"] == BUDGET
    for i, (r, prior) in enumerate(zip(rows[1:-1], old[1:-1])):
        assert r["index"] == i
        assert all(prior[k] == r[k] for k in ("group", "args"))
        for p in r["plans"].values():
            valid(p)
        yield r, prior


def check_scan(folder, lib):
    result = defaultdict(Counter)
    counts = Counter()
    sync_modes = {}
    for r, prior in replay(folder, lib, "scan.jsonl"):
        rows = r["plans"]
        assert prior["family"] == r["family"]
        assert r["kind"] == "layout" and tuple(rows) == ARMS
        assert type(r["auto_sync"]) is bool
        assert sync_modes.setdefault(r["family"], r["auto_sync"]) is r["auto_sync"]
        if r["auto_sync"] or r["family"] == "flash":
            check_decision(rows, r["family"], r["args"])
        else:
            # Without automatic sync, controller metadata and all guarded
            # rewrites must be absent, even when pressure exceeds the budget.
            assert all(
                "decision" not in p and signature(p) == signature(rows["r3"]) for p in rows.values()
            )
        for arm, info in rows.items():
            if arm in ("r3", "both"):
                name = arm
            elif info["status"] == "fits":
                label = info.get("decision", "keep")
                name = CONTROL.get(label, label)
            else:
                name = "both"
            ref = prior["arms"][name]
            for k in FORM:
                if k in ref:
                    assert info[k] == ref[k], (r["index"], arm, name, k, info, ref)
        a, b, c, d = (rows[k] for k in ARMS)
        for tag in ("all", r["group"]):
            stats = result[tag]
            stats["total"] += 1
            for key, arm in LABELS.items():
                stats[key] += rows[arm]["status"] == "fits"
            stats[d.get("reason", "manual_sync" if d["status"] == "fits" else d["status"])] += 1
            if d["status"] == "fits":
                stats["recovered"] += a["status"] != "fits"
                stats["changed"] += a["status"] == "fits" and a["source"] != d["source"]
                stats["extra_plans"] += d.get("extra_plans", 0)
        for arm in ARMS:
            counts[arm] += rows[arm]["status"] == "fits"
    assert result["all"]["total"] == 527 and counts == read(folder / "scan.jsonl")[-1]["fits"]
    return dict(result)


def check_models(folder, lib):
    result = defaultdict(Counter)
    for r, prior in replay(folder, lib, "models.jsonl"):
        assert r["kind"] == "model" and r["factory"] == prior["factory"]
        stats = result[r["group"]]
        stats["total"] += 1
        for key in ("initial", "planning"):
            assert all(type(v) is int and v > 0 for v in r[key].values())
            stats[key + "_broadcasts"] += sum(
                v for k, v in r[key].items() if "broadcast" in k.lower()
            )
            stats[key + "_mul"] += sum(k in r[key] for k in ("tl.ascend_mul", "tl.ascend_muls")) > 0
        plans = r["plans"]
        assert tuple(plans) == (*ARMS, "inplace", "coalesce")
        a = plans["r3"]
        stats["no_ub"] += a["peak"] == 0
        for arm in ARMS:
            row = plans[arm]
            assert signature(a) == signature(row)
            if arm in prior["variants"]:
                assert all(row[k] == v for k, v in prior["variants"][arm].items())
            if arm in ARMS[2:]:
                assert row["decision"] == "keep" and row["extra_plans"] == 0
        for arm in ("coalesce", "inplace"):
            p = plans[arm]
            stats[arm] += p["peak"] < a["peak"]
            other = "inplace" if arm == "coalesce" else "coalesce"
            stats[arm + "_better"] += p["peak"] < min(plans[other]["peak"], a["peak"])
        p = plans["coalesce"]
        assert p["reason"] == "forced" and p["peak"] <= a["peak"]
        assert (p["merged"] > 0) == (p["decision"] == "coalesce") == (p["peak"] < a["peak"])
        stats["attempted"] += p["extra_plans"]
        if r["factory"] == "bias_gelu":
            n = r["args"][-1]
            assert a["peak"] == plans["inplace"]["peak"] == 12 * n and p["peak"] == 10 * n
            assert p["merged"] == 6
            for q in plans.values():
                addr = q["addresses"]
                assert sha256(json.dumps(addr).encode()).hexdigest() == q["layout"]
                assert q["peak"] == max(offset + size for _, offset, size in addr)
            loc = {k: x for k, x, _ in p["addresses"]}
            for chain in [("square", "factor", "cubic", "arg", "denom"), ("raw", "x", "y")]:
                assert len({loc[k] for k in chain}) == 1
    assert sum(s["total"] for s in result.values()) == 73
    return dict(result)


def measured_examples(folder):
    return [
        r
        for r in read(folder / "scan.jsonl")[1:-1]
        if r["group"] == "examples" and r["plans"]["r3"]["status"] == "fits"
    ]


def check_counts(folder, lib):
    """Verify the isolated counter build against all uninstrumented layouts."""
    rows = read(folder / "counts.jsonl")
    header = rows[0]
    assert header["library"] == lib and header["reference"] == digest(R4 / "scan.jsonl")
    assert HASH.fullmatch(header["diagnostic"]) and header["diagnostic"] != lib
    assert header["source"] == digest(SOURCE)
    assert header["counted_source"] == sha256(instrumented(SOURCE.read_text()).encode()).hexdigest()
    refs = measured_examples(folder)
    assert len(rows) - 2 == len(refs) == 227
    groups = defaultdict(list)
    for ref, r in zip(refs, rows[1:-1]):
        assert r["kind"] == "counts" and ref["index"] == r["index"]
        assert tuple(r["plans"]) == ARMS
        base = r["plans"]["r3"]["total"]
        assert type(base) is int and 1 <= base <= 3
        for arm, p in r["plans"].items():
            original = ref["plans"][arm]
            assert all(original[k] == p[k] for k in ("peak", "live", "layout"))
            assert p["base"] == base and type(p["total"]) is int
            extra = p["total"] - base
            if arm == "both" and ref["auto_sync"]:
                assert 0 <= extra <= 3
            else:
                assert extra == original.get("extra_plans", 0)
        for key in ("all", ref["family"]):
            groups[key].append(r["plans"])
    result = {}
    for name, rr in groups.items():
        result[name] = dict(n=len(rr))
        for k, arm in LABELS.items():
            extras = [r[arm]["total"] - r[arm]["base"] for r in rr]
            result[name][k] = dict(
                total=sum(r[arm]["total"] for r in rr),
                extra=sum(extras),
                histogram=dict(sorted(Counter(extras).items())),
            )
    return result


def check_pass(folder, lib):
    rows = read(folder / "pass.jsonl")
    run = rows[0]
    assert tuple(run["arms"]) == ARMS and run["library"] == lib
    assert (run["seed"], run["repeats"]) == (5351, 11)
    rng = random.Random(run["seed"])
    refs = measured_examples(folder)
    rng.shuffle(refs)
    assert len(rows) - 2 == len(refs) == 227
    diagnostic = read(folder / "counts.jsonl")
    assert diagnostic[0]["library"] == lib
    extra = {
        row["index"]: row["plans"]["both"]["total"] - row["plans"]["both"]["base"]
        for row in diagnostic[1:-1]
    }
    assert set(extra) == {row["index"] for row in refs}
    groups = defaultdict(list)
    for ref, r in zip(refs, rows[1:-1]):
        assert r["kind"] == "measure" and ref["index"] == r["index"]
        times = r["times_ns"]
        assert len(times) == 1 + run["repeats"]
        for sample in times:
            assert list(sample) == rng.sample(ARMS, len(ARMS))
            assert all(type(t) is int and t > 0 for t in sample.values())
        med = {a: median(s[a] for s in times[1:]) for a in ARMS}
        group = "B_extra" if extra[r["index"]] else "B_no_extra"
        for name in ("all", ref["family"], group):
            groups[name].append(med)
        if ref["plans"]["balanced"].get("reason") == "screen":
            groups["D_screen"].append(med)
    return {
        tag: dict(
            n=len(rr),
            median_us={k: round(median(t[a] for t in rr) / 1000, 3) for k, a in LABELS.items()},
            total_ms={k: round(sum(t[a] for t in rr) / 1e6, 3) for k, a in LABELS.items()},
            vs_A={
                k: round(median(100 * (t[a] / t["r3"] - 1) for t in rr), 3)
                for k, a in LABELS.items()
            },
            vs_B={
                k: round(median(100 * (t[a] / t["both"] - 1) for t in rr), 3)
                for k, a in LABELS.items()
            },
        )
        for tag, rr in groups.items()
    }
