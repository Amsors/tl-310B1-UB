"""Offline regression tests for the published decisions, traces and hold-out boundary."""

from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audit_round4_timing import Tasks, evidence  # noqa: E402
from audit_round5 import checksums  # noqa: E402
from audit_round5_bert import check_kernel_set, read_prepare  # noqa: E402
from audit_round5_fold import check_programs, validate as validate_fold  # noqa: E402
from audit_round5_plans import (  # noqa: E402
    check_counts,
    check_decision,
    check_grid,
    check_models,
    check_pass,
    check_scan,
    check_selections,
)
from audit_round5_timing import chosen, effects, read_stage, summary  # noqa: E402
from round5_cases import DATA, LABELS, read  # noqa: E402
from round5_gelu import check_traces, lifetimes  # noqa: E402


def rewrite(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.fixture(scope="module")
def grid():
    return check_grid(DATA)


def test_replay_all_frozen_candidates(grid):
    lib, groups, stats = grid
    assert sum(r["inputs"] for r in stats.values()) == 48
    assert sum(r["kernels"] for r in stats.values()) == 422
    assert [sum(r["fits"][a] for r in stats.values()) for a in LABELS.values()] == [79, 92, 92, 92]
    assert (
        groups["width"]["q-64x6144"]["picks"]["cost"] != groups["width"]["q-64x6144"]["picks"]["D"]
    )
    result = check_selections(DATA, lib, groups)
    assert [result[k]["refused"] for k in LABELS] == [15, 4, 4, 4]
    assert check_scan(DATA, lib)["all"]["total"] == 527
    assert check_pass(DATA, lib)["all"]["n"] == 227
    counts = check_counts(DATA, lib)["all"]
    assert counts["A"]["extra"] == counts["C"]["extra"] == 0
    assert counts["B"]["extra"] > counts["D"]["extra"] == 6


@pytest.mark.parametrize("fault", ["library", "layout", "base", "total", "source"])
def test_isolated_counters_use_the_same_layout(grid, tmp_path, fault):
    records = read(DATA / "counts.jsonl")
    if fault in ("library", "source"):
        records[0][fault] = "0" * 64
    else:
        records[1]["plans"]["balanced"][fault] = 100
    rewrite(tmp_path / "counts.jsonl", records)
    (tmp_path / "scan.jsonl").write_bytes((DATA / "scan.jsonl").read_bytes())
    with pytest.raises(AssertionError):
        check_counts(tmp_path, grid[0])


def test_model_replay_and_edges(grid):
    lib = grid[0]
    models = check_models(DATA, lib)
    assert sum(r["initial_broadcasts"] + r["planning_broadcasts"] for r in models.values()) == 0
    trace = check_traces(DATA, lib)
    assert trace["512"]["saved"] == 1024 and trace["128"]["saved"] == 256
    assert len(trace["512"]["aliases"]) == 6


@pytest.mark.parametrize("fault", ["partial", "wrong_side", "propagation", "barrier", "early_read"])
def test_bad_last_use_proofs(fault):
    plan = read(DATA / "traces.jsonl")[1]["budgets"]["5120"]
    trace = plan["trace"]
    addr = trace["buffers"]
    if fault == "partial":
        addr["factor"][0] += 32
    if fault == "wrong_side":
        mask = trace["ops"][12][2]
        mask["x"] = mask.pop("x")
    if fault == "propagation":
        addr["raw"][0] = addr["b"][0]
    if fault == "barrier":
        plan["barriers"][1] = "V"
    if fault == "early_read":
        trace["ops"][0][2]["x"] = 1
    with pytest.raises(AssertionError):
        lifetimes(plan)


@pytest.mark.parametrize("fault", ["reason", "source", "match", "late_capacity", "decision"])
def test_pressure_is_not_a_permission_to_change_arbitrary_code(grid, fault):
    rows = deepcopy(grid[1]["rows"]["q-96x4480"]["rows"]["r3_32x640"])
    if fault == "late_capacity":
        rows["capacity"]["peak"] -= 32
    else:
        rows["balanced"][fault] = "invalid"
    with pytest.raises(AssertionError):
        check_decision(rows, "quant_norm", (96, 4480, 96, 4480, 32, 640), grid=True)


@pytest.mark.parametrize("fault", ["reject", "order", "source"])
def test_public_selection_matches_real_lowering(grid, tmp_path, fault):
    lib, groups, _ = grid
    rows = read(DATA / "selected.jsonl")
    if fault == "reject":
        rows[1]["rejected"] = []
    elif fault == "order":
        times = rows[5]["times_ns"]
        times[0] = dict(reversed(list(times[0].items())))
    else:
        rows[1]["source"] = "f" * 64
    rewrite(tmp_path / "selected.jsonl", rows)
    (tmp_path / "grid.jsonl").write_bytes((DATA / "grid.jsonl").read_bytes())
    with pytest.raises(AssertionError):
        check_selections(tmp_path, lib, groups)


def test_pilot_has_no_access_to_final_measurements(grid):
    entry = grid[1]["width"]["q-64x6144"]
    picks = entry["picks"].copy()
    variants = entry["variants"]
    rows = {v.name: {"pilot": {"us": i + 1}} for i, v in enumerate(variants)}
    predicted = chosen(rows, entry["picks"], variants)
    assert predicted["E"] == variants[0].name
    for i, v in enumerate(variants):
        rows[v.name].update(profile={"us": 100 - i}, profile2={"us": 100 - i})
    assert chosen(rows, entry["picks"], variants) == predicted and entry["picks"] == picks
    rows[variants[-1].name]["pilot"]["us"] = 0.5
    assert chosen(rows, picks, variants)["E"] == variants[-1].name


def test_paired_repeats_not_ratio_of_medians():
    def series(times):
        return {stage: {"paired": dict(enumerate(times))} for stage in ("profile", "profile2")}

    result = effects(series([10, 100, 20]), series([10, 50, 40]))
    assert result == dict(delta=0, processes=[0, 0])


def test_task_trace_cannot_drop_pilot_launch(grid):
    lib, groups, _ = grid
    csv = evidence(DATA / "hidden", "pilot.csv")
    short = Tasks(b"\n".join(csv.splitlines()[:-1]))
    with pytest.raises(AssertionError):
        read_stage(DATA / "hidden", "hidden", "pilot", lib, groups["hidden"], short)


def test_all_width_checks_against_d(grid):
    lib, groups, _ = grid
    measured = summary(DATA, "width", lib, groups["width"])
    assert len(measured["cases"]) == 6 and len(measured["binaries"]) == 218
    assert set(measured["tasks"]) == {"pilot", "profile", "profile2"}
    # Block counters are absent only during correctness replays, never timed calls.
    for stage, (_, n) in measured["tasks"].items():
        assert n > 0
        assert measured["missing"][stage] == {"check": n, "warmup": 0, "timed": 0}


@pytest.mark.parametrize("fault", ["different_weight_plan", "larger_tile", "fake_rejection"])
def test_bert_kernel_control(grid, fault):
    full = read_prepare(DATA, grid[0])
    models = [r for r in read(DATA / "models.jsonl") if r.get("group") == "BERT-Tiny"]
    if fault == "different_weight_plan":
        full["kernels"][0]["source"] = "b" * 64
    elif fault == "larger_tile":
        full["gelu"]["D"]["selected"][-1] = 256
    else:
        full["gelu"]["A"]["rejected"] = []
    with pytest.raises(AssertionError):
        check_kernel_set(iter(full["kernels"]), models)


def test_all_evidence_hashes():
    assert checksums(DATA, True) == json.loads((DATA / "checksums.json").read_text())


def test_native_budget_compares_the_same_view(grid):
    prep = read_prepare(DATA, grid[0])
    (picked, programs, biases), inputs = validate_fold(DATA, grid[0], prep)
    assert len(inputs) == 12 and sum(r["bytes"] for r in biases) == 131072
    assert len(programs) == 7
    assert picked["D"]["selected"] == [16384, "float16", 16384]
    assert picked["A"]["selected"] == [16384, "float16", 8192]
    assert programs["direct16"]["args"] == [8192, "float16", 8192]


@pytest.mark.parametrize("fault", ["budget", "trace", "blocks", "alias", "bias"])
def test_reject_inconsistent_row_grouping(fault):
    rows = list(map(json.loads, evidence(DATA / "fold", "prepare.jsonl").splitlines()))
    rows = rows[next(i for i, row in enumerate(rows) if row["kind"] == "choice") :]
    programs = {r["label"]: r for r in rows if r["kind"] == "fold"}
    if fault == "budget":
        rows[0]["rejected"][0][1] = 196352
    elif fault == "trace":
        rows[5]["trace"]["buffers"]["cubic"][0] += 32
    elif fault == "blocks":
        programs["A"]["factor"] = 1
    elif fault == "alias":
        programs["D"]["binary"] = programs["A"]["binary"]
    else:
        next(r for r in rows if r["kind"] == "bias")["bytes"] = 2048
    with pytest.raises(AssertionError):
        check_programs(iter(rows), "prepare")


def test_late_pilot_alias_keeps_a_real_confidence_interval():
    from audit_round5_timing import contrasts

    rows = {
        name: {
            s: {"us": us, "paired": {i: us for i in range(3)}}
            for s in ("main", "repeat", "pilot", "profile", "profile2")
        }
        for name, us in (("one", 2), ("two", 1))
    }
    plans = {"x": {"variants": [], "picks": dict(A="one", B="one", C="one", D="one", cost="two")}}
    item = contrasts({"cases": {"x": rows}}, plans)["x"]
    assert item["picks"]["E"] == "two"
    for key in ("device", "host"):
        assert item[key]["E"]["ci"] == [100, 100]


def test_interactive_page_uses_actual_results():
    from view_round5 import content, page

    data = content(DATA)
    assert len(data["items"]) == 48 and data["fits"] == [79, 92, 92, 92]
    assert len(data["gelu"][512]["edges"]) == 6
    assert len(data["split"]["cases"]) == 32
    assert len({r["tile"] for r in data["split"]["cases"]}) == 16
    assert all(n["n"] == 8 for n in data["split"]["groups"]["excluded_2"].values())
    assert (DATA / "explore.html").read_text() == page(data)


@pytest.mark.parametrize("fault", ["workload", "protocol", "cases", "policy", "time_source"])
def test_reject_mutated_split_controls(grid, tmp_path, fault):
    from audit_round5_plans import check_split

    rows = read(DATA / "split" / "grid.jsonl")
    if fault in ("workload", "protocol"):
        rows[0][fault] = "0" * 64
    elif fault == "cases":
        rows[1], rows[2] = rows[2], rows[1]
    elif fault == "policy":
        rows[1]["plans"]["balanced"]["reason"] = "screen"
    else:
        rows[1]["plans"]["broadcast"]["source"] = rows[1]["plans"]["axis0"]["source"]
    rewrite(tmp_path / "split" / "grid.jsonl", rows)
    with pytest.raises(AssertionError):
        check_split(tmp_path, grid[0])


def test_holdout_judgment_requires_repeat_agreement_and_ignores_pilot(grid):
    from audit_round5_plans import check_split
    from audit_round5_timing import DEVICE, HOST, split_effects

    plans = check_split(DATA, grid[0])
    measurements = {}
    for name, spec in plans.items():
        times = measurements[name] = {}
        for v, duration in zip(spec["variants"], (100, 96, 99)):
            row = times[v.name] = dict(bytes=spec["selected"][v.name]["peak"])
            for k in (*DEVICE, *HOST, "pilot"):
                value = 200 - duration if k == "pilot" else duration
                row[k] = {"us": value, "paired": dict.fromkeys(range(3), value)}
    control = split_effects(plans, measurements, followup=True)
    assert all(control["criteria"].values())
    assert control["pilot"]["excluded"]["S_vs_A"]["median"] > 0
    assert control["device"]["accepted"]["P_vs_D"]["tied"] == 16
    assert control["device"]["excluded"]["S_vs_A"]["faster_both"] == 16
    assert control["device"]["excluded"]["F_vs_S"]["slower_both"] == 16
    for name in list(plans)[:5]:
        candidate = plans[name]["variants"][1]
        measurements[name][candidate.name]["profile2"] = {
            "us": 102,
            "paired": dict.fromkeys(range(3), 102),
        }
    failed = split_effects(plans, measurements, followup=True)
    # Five disagreements break the 12 / 16 rule, despite the overall median.
    assert failed["device"]["excluded"]["S_vs_A"]["median"] < -1
    assert not failed["criteria"]["split"] and not failed["criteria"]["fusion"]


def test_loaded_instances_require_both_processes_to_separate():
    from audit_round5_timing import handle_order

    def times(a, b):
        return dict(profile={"handles": a}, profile2={"handles": b})

    fast = times([2, 4, 1], [3, 5, 4])
    slower = times([5, 6, 7], [7, 8, 9])
    tie = times([5, 6, 7], [5, 8, 9])
    flip = times([5, 6, 7], [1, 1, 2])
    assert handle_order(
        [(fast, slower), (slower, fast), (fast, tie), (fast, flip), (fast, fast)]
    ) == {"faster": 1, "slower": 1, "mixed": 2, "shared": 1}
