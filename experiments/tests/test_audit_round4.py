"""Keep the controls, IR explanations and profiler traces independently checkable."""

import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audit_round4 import audit_device, audit_scan, audit_traces, intervals  # noqa: E402
from audit_round4_timing import (  # noqa: E402
    Tasks,
    alignment_effects,
    evidence,
    metadata_sensitivity,
    read_stage,
    summary,
)
from check_round4_selection import audit_selected  # noqa: E402
from quant_tile_cost import audit_selection  # noqa: E402
from qwen_round4 import audit_qwen  # noqa: E402
from round4_cases import DATA, quant_args, read, supports_int8_store  # noqa: E402
from scan_round4_models import audit_models  # noqa: E402
from time_round4_pass import audit_pass  # noqa: E402
from view_round4 import collect, render  # noqa: E402


def write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def test_scan_and_plans():
    stats, library, inventory = audit_scan(DATA / "scan.jsonl")
    assert stats["examples"]["fits"]["both"] == 233
    assert stats["examples"]["recovered"] == {"quant_norm": 4, "lstm": 2}
    assert stats["examples"]["smaller"] == {"quant_norm": 47, "lstm": 12, "rms": 12}
    assert stats["last_fit"]["rows=64,trips=3"]["both"] == 336
    assert stats["last_fit_with_int8_pitch"]["rows=64,trips=3"]["both"] == 320
    traces = audit_traces(DATA / "traces.jsonl", library, inventory)
    assert traces["quant_norm/axis0"] == [149504, 149504, 45]
    assert traces["lstm/point"] == [131072, 131072, 136]
    assert traces["rms/r3"] == [34112, 34048, 30]
    for family, count in (("quant", 1515), ("lstm", 1010), ("rms", 1212)):
        data = audit_device(DATA / (family + ".jsonl"), family, library, inventory)
        assert data["inputs"] == count


def test_pass_cost_covers_the_original_feasible_set(tmp_path):
    groups = audit_pass(DATA)
    assert sum(group["cases"] for group in groups.values()) == 227
    assert groups["unchanged"]["cases"] == 156
    records = read(DATA / "pass.jsonl")
    records[1]["times_ns"][1]["r3"] = 0
    write(tmp_path / "pass.jsonl", records)
    (tmp_path / "scan.jsonl").write_bytes((DATA / "scan.jsonl").read_bytes())
    with pytest.raises(AssertionError):
        audit_pass(tmp_path)


def test_model_specializations_do_not_lose_the_existing_qwen_split(tmp_path):
    groups = audit_models(DATA)
    assert sum(t["with_ub"] for t in groups.values()) == 54
    assert groups["Qwen"]["with_splits"] == 1
    assert sum(t["broadcasts"] for t in groups.values()) == 0
    rows = read(DATA / "models.jsonl")
    gate = next(r for r in rows if r.get("factory") == "delta_output")
    assert gate["variants"]["both"]["peak"] == 1824
    gate["variants"]["both"]["source"] = "a" * 64
    write(tmp_path / "models.jsonl", rows)
    with pytest.raises(AssertionError):
        audit_models(tmp_path)


@pytest.mark.parametrize(
    "n,width,ok", [(336, 336, True), (672, 336, False), (1008, 336, False), (960, 320, True)]
)
def test_int8_writeback(n, width, ok):
    assert supports_int8_store(quant_args(64, n, 64, width)) is ok


@pytest.mark.parametrize("fault", ["alias", "bad_mask", "wrong_peak", "bad_name"])
def test_trace_requires_a_legal_plan(fault):
    row = read(DATA / "traces.jsonl")[1]
    if fault == "alias":
        row["buffers"]["in1_ub"][0] = row["buffers"]["in0_ub"][0]
    if fault == "bad_mask":
        row["ops"][0][2]["sq_acc"] = 0
    if fault == "bad_name":
        row["origins"]["tmp_fp32_ubv1"] = "in0_ub"
    if fault == "wrong_peak":
        row["live"] -= 32
    with pytest.raises(AssertionError):
        intervals(row)


@pytest.mark.parametrize("fault", ["output", "off", "kernel", "program", "cpu", "ecc"])
def test_fixed_device_controls(tmp_path, fault):
    rows = read(DATA / "quant.jsonl")
    result = next(r for r in rows if r["kind"] == "check")
    off = next(r for r in rows if r.get("off"))
    if fault == "output":
        result["digests"][0] = "f" * 64
    if fault == "off":
        off["compiler_flags"].pop()
    if fault == "kernel":
        rows[2]["binary_sha256"] = rows[1]["binary_sha256"]
    if fault == "program":
        next(r for r in rows if r.get("ops"))["ops"][0] = 3
    if fault == "cpu":
        result["worst"]["max_midpoint_distance"] = 0.1
    if fault == "ecc":
        rows[-1]["ecc"] = rows[-1]["ecc"][:-1] + "1"
    with pytest.raises(AssertionError):
        audit_device(write(tmp_path / "quant.jsonl", rows), "quant")


@pytest.mark.parametrize("fault", ["order", "loads", "digest", "count"])
def test_timing_log_checks_every_instance(tmp_path, fault):
    rows = list(map(json.loads, evidence(DATA / "fixed", "main.jsonl").splitlines()))
    if fault == "loads":
        next(r for r in rows if r["kind"] == "loads")["distinct"] = 2
    if fault == "order":
        next(r for r in rows if r["kind"] == "batch")["times_ns"].reverse()
    if fault == "digest":
        first = next(r["output"] for r in rows if r["kind"] == "check")
        first[next(iter(first))] = "f" * 64
    if fault == "count":
        rows.pop(-2)
    write(tmp_path / "main.jsonl", rows)
    with pytest.raises((AssertionError, StopIteration)):
        read_stage(tmp_path, "fixed", "main")


@pytest.mark.parametrize("fault", ["duplicate", "missing", "extra"])
def test_profiler_tasks_are_bijective(fault):
    rows = evidence(DATA / "calibration", "profile.csv").splitlines(keepends=True)
    if fault == "duplicate":
        rows[2] = rows[1]
    if fault == "missing":
        rows.pop()
    if fault == "extra":
        rows.append(rows[-1])
    tasks = Tasks(b"".join(rows))
    with pytest.raises(AssertionError):
        read_stage(DATA / "calibration", "calibration", "profile", tasks)
        tasks.finish()


def test_metadata_sensitivity_omits_affected_rounds():
    series = dict(paired={0: 10, 1: 20, 2: 40}, us=20)
    runs = dict(profile=dict(**series, incomplete=[2]), profile2=dict(**series, incomplete=[]))
    result = metadata_sensitivity({"cases": {"test": {"v": runs}}})
    assert result["discarded_rounds"] == 1
    assert result["largest_drift_pct"] == 25 and result["stage"] == "profile"


def test_heldout_choices_match_profiled_binaries(tmp_path):
    groups = {s: summary(DATA, s) for s in ("calibration", "validation")}
    rows = read(DATA / "selection.jsonl")
    choices = audit_selection(DATA, groups)["choices"]
    assert len(audit_selected(DATA, choices, groups["validation"])) == 6
    rows[0]["models"]["r3"]["weights"][0] += 1
    write(tmp_path / "selection.jsonl", rows)
    with pytest.raises(AssertionError):
        audit_selection(tmp_path, groups)
    rows = read(DATA / "selected.jsonl")
    rows[1]["source_sha256"] = "a" * 64
    write(tmp_path / "selected.jsonl", rows)
    with pytest.raises(AssertionError):
        audit_selected(tmp_path, choices, groups["validation"])


def test_long_lstm_matches_two_part_reference_and_rejects_mislabeled_kernel(tmp_path):
    data = summary(DATA, "hidden")
    assert len(data["cases"]) == 4
    assert all(count == 12 * 111 for count, _ in data["tasks"].values())
    rows = list(map(json.loads, evidence(DATA / "hidden", "prepare.jsonl").splitlines()))
    next(row for row in rows if row.get("half_row"))["half_row"] = False
    write(tmp_path / "prepare.jsonl", rows)
    with pytest.raises(AssertionError):
        read_stage(tmp_path, "hidden", "prepare")


def test_extra_width_choices_are_fixed_before_measurement(tmp_path):
    data = summary(DATA, "alignment")
    effects = alignment_effects(DATA, data)
    assert len(effects) == 8
    assert all(c["original"] == c["prefer_64"] for c in effects["align-64x3360"].values())
    assert all(count == 64 * 111 for count, _ in data["tasks"].values())
    (tmp_path / "alignment").mkdir()
    write(tmp_path / "selection.jsonl", read(DATA / "selection.jsonl"))
    rows = list(map(json.loads, evidence(DATA / "alignment", "prepare.jsonl").splitlines()))
    rows[0]["predictions"]["align-128x2304"]["axis0"]["original"] = "axis0_128x128"
    write(tmp_path / "alignment/prepare.jsonl", rows)
    with pytest.raises(AssertionError):
        read_stage(tmp_path / "alignment", "alignment", "prepare")


@pytest.mark.parametrize("tag,linear", [("qwen25", 0), ("qwen35", 18)])
@pytest.mark.parametrize("fault", ["feed", "logits"])
def test_qwen_paths_reject_different_mlp_inputs_or_logits(tmp_path, tag, linear, fault):
    rows = read(DATA / f"{tag}.jsonl")
    library = rows[0]["library_sha256"]
    result = audit_qwen(DATA, tag, library)
    assert result["layers"] == 24 and result["linear"] == linear
    write(tmp_path / "selection.jsonl", read(DATA / "selection.jsonl"))
    if fault == "logits":
        rows[-2]["sha256"] = "0" * 64
    else:
        rows[-3]["feed"] = "0" * 64
    write(tmp_path / f"{tag}.jsonl", rows)
    with pytest.raises(AssertionError):
        audit_qwen(tmp_path, tag, library)


def test_page_is_generated_from_the_published_traces_and_profiles():
    assert render(collect(DATA)) == (DATA / "explore.html").read_text()
