"""Counterexamples for the independent single-base comparison."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audit_ub_holes import BUDGET, audit, check_layout, prove, segments  # noqa: E402


def test_certificate_matches_both_budget_outcomes():
    qwen, *quant = audit()
    assert (qwen["single"], qwen["split"]) == (2336, 1824)
    assert [r["shape"] for r in quant if r["single"] > BUDGET] == [
        [16, 1088, 1088],
        [32, 576, 576],
        [64, 288, 288],
    ]
    example = next(r for r in quant if r["shape"] == [16, 2048, 1024])
    assert (example["single"], example["split"]) == (191136, 187040)


def test_only_proven_loads_cut_the_loop_edge():
    ops = [
        [1, "copy_gm_to_ub", ["in0_ub_ubv1"]],
        [1, "cast", ["x", "in0_ub_ubv1"]],
        [1, "copy_gm_to_ub", ["gamma_1d"]],
    ]
    times = segments(ops, {"in0_ub_ubv1": "in0_ub"})
    assert times["in0_ub_ubv1"] == {1, 2}
    assert times["gamma_1d"] == {1, 2, 3}


def test_a_gap_is_not_a_lifetime():
    uses = {"x": {1, 3}, "y": {2}}
    sizes = {"x": 64, "y": 32}
    addresses = {"x": 0, "y": 32}
    assert check_layout(uses, sizes, addresses) == 64
    uses["y"].add(3)
    with pytest.raises(AssertionError):
        check_layout(uses, sizes, addresses)


def test_false_conflict_pair_is_rejected():
    row = dict(origins={}, buffers={"x": [0, 32], "y": [0, 32]}, live=32, peak=32)
    with pytest.raises(AssertionError, match="x.*y"):
        prove(row, [[0, "fill", ["x"]], [0, "fill", ["y"]]], ["x", "y"])
