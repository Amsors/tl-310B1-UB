"""Pure-Python checks of the opt-in ranking policy and fixed-width constraints."""

import json
from pathlib import Path
import random
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from quant_tile_cost import FEATURES, features, fit, load_models, ordered_tiles, rank, rankings  # noqa: E402
from round4_timing import (  # noqa: E402
    ALIGNMENT,
    CALIBRATION,
    VALIDATION,
    choices,
    previous,
    suite,
    tile,
    validation,
)


def test_exact_linear_work_counts():
    t = tile(128, 4096, "axis0", 32, 512)
    assert features(t) == (2 * 128 * 512, 2 * 128 * 8, 2 * 8 * 8, 8)
    assert features(tile(128, 4096, "axis0", 64, 512))[-2:] == (64, 4)
    assert features(tile(128, 4096, "r3", 32, 256)) == (65536, 4096, 256, 8)


def test_fit_recovers_sparse_weights_with_intercept():
    rng = random.Random(310)
    x = [[rng.randrange(100) for _ in range(4)] for _ in range(30)]
    y = [1.25 + row[0] * 0.7 + row[1] * 0.125 + row[3] * 2.5 for row in x]
    model = fit(x, y)
    assert model["weights"] == pytest.approx([0.7, 0.125, 0, 2.5])
    assert model["intercept_us"] == pytest.approx(1.25)
    assert model["rmse_us"] < 1e-10


def test_fit_excludes_negative_or_degenerate_work_coefficients():
    x = [[i, 4, 1, 1] for i in range(10)]
    model = fit(x, list(range(10, 0, -1)))
    assert model["weights"] == [0] * 4 and model["intercept_us"] == 5.5
    with pytest.raises(ValueError):
        fit([], [])
    for bad in (float("nan"), float("inf"), -1.0):
        with pytest.raises(ValueError):
            rank({"weights": [1, 2, 3, bad]}, [])
        with pytest.raises(ValueError):
            fit(x, [bad] * len(x))
        with pytest.raises(ValueError):
            fit([[bad, 0, 0, 0]] * len(x), [1] * len(x))


def test_cost_loading_is_independent_of_held_out_choices(tmp_path):
    models = {arm: {"weights": [1, 0, 0, 1]} for arm in ("axis0", "r3")}
    path = tmp_path / "model.jsonl"
    header = {"kind": "run", "models": models, "features": list(FEATURES)}
    path.write_text(json.dumps(header) + "\nthis line cannot be parsed\n")
    assert load_models(path) == models
    header["features"].reverse()
    path.write_text(json.dumps(header))
    with pytest.raises(ValueError, match="feature order"):
        load_models(path)
    header["features"].reverse()
    header["models"]["axis0"]["weights"][2] = -3
    path.write_text(json.dumps(header))
    with pytest.raises(ValueError, match="weights"):
        load_models(path)


def test_ranking_preserves_ub_rejections_and_fixed_width():
    small = {"weights": [1, 0, 0, 0]}
    wide = {"weights": [0, 1, 0, 0]}
    options = list(choices(128, 1024, "axis0", (64, 128, 512, 1024)))
    assert rank(small, options)[0].args[4:6] == (128, 64)
    # The score by itself says nothing about feasibility.
    assert rank(wide, options)[0].args[4:6] == (128, 1024)
    assert set(rank(wide, options)) == set(options)
    # Filter only a proven lower bound. 32x1024 passes the bound but the
    # actual UB planner must still reject it and try 16x1024.
    bounded = ordered_tiles({"r3": wide}, 128, 1024, "r3", [1024])
    assert [v.args[4] for v in bounded] == [32, 16]
    with pytest.raises(ValueError, match="simultaneous FP32"):
        ordered_tiles({"r3": wide}, 128, 4096, "r3", [4096])
    assert CALIBRATION not in VALIDATION
    for _, policy, values in rankings({"r3": small, "axis0": wide}):
        assert len({v.args[:4] for v in values}) == 1
        if "_w" in policy:
            assert {v.width for v in values} == {int(policy.split("_w")[1])}
            assert values[0].args[4] == max(v.args[4] for v in values)


def test_finite_comparison_grid_and_independent_controls():
    assert len(suite("fixed")) == 21 and sum(map(len, suite("fixed").values())) == 63
    assert len(suite("calibration")["train-128x4096"]) == 28
    assert sum(map(len, suite("validation").values())) == 72
    for (m, n), widths in VALIDATION.items():
        grid = validation(m, n, widths)
        assert grid[0] == previous(m, n)
        assert len({v.name for v in grid}) == len(grid)
        assert {v.width for v in grid if v.arm == "axis0"} == set(widths)
        for v in grid:
            assert n % v.width == 0 and v.width % 32 == 0
            assert m % v.args[4] == 0


def test_lstm_controls_preserve_the_logical_problem():
    groups = suite("hidden")
    assert len(groups) == 4
    for variants in groups.values():
        old, split, full = variants
        assert [v.name for v in variants] == ["r3_half", "point_half", "point"]
        assert [v.blocks for v in variants] == [32, 32, 16]
        assert old.args == split.args == full.args == full.kernel_args
        assert old.kernel_args == split.kernel_args
        assert 2 * old.kernel_args[1] == full.args[1] in (5120, 6080)
        assert all(v.blocks * v.kernel_args[1] == 16 * full.args[1] for v in variants)


def test_follow_up_holds_rows_constant_and_keeps_non_aligned_fallbacks():
    groups = suite("alignment")
    assert len(groups) == len(ALIGNMENT) == 8
    assert sum(map(len, groups.values())) == 64
    assert set(ALIGNMENT).isdisjoint({CALIBRATION, *VALIDATION})
    for (m, n), widths in ALIGNMENT.items():
        variants = groups[f"align-{m}x{n}"]
        assert all(v.args[4] == m and v.blocks == 2 for v in variants)
        for arm in ("r3", "axis0"):
            assert [v.width for v in variants if v.arm == arm] == list(widths)
    # The narrowest tile wins under these weights. Changing preference
    # moves a full-width group ahead but cannot filter any other width.
    model = {"axis0": {"weights": [1, 0, 0, 0]}}
    for n, widths, win in ((384, (96, 128), 128), (3360, (96, 160, 224), 96)):
        raw = ordered_tiles(model, 64, n, "axis0", widths)
        ranked = ordered_tiles(model, 64, n, "axis0", widths, width_preference="multiple_of_64")
        assert ranked[0].width == win and raw[0].width == 96
        assert ranked == sorted(raw, key=lambda v: v.width % 64 != 0)
        assert set(raw) == set(ranked)
    widths = (160, 192, 256)
    rows = ordered_tiles(model, 64, 7680, "axis0", widths, width_preference="power_of_two")
    assert list(dict.fromkeys(v.width for v in rows)) == [256, 160, 192]
    with pytest.raises(ValueError, match="width preference"):
        ordered_tiles(model, 64, 7680, "axis0", widths, width_preference="unknown")


def test_user_widths_preserve_order_and_reject_unsupported_pitches():
    models = {"axis0": {"weights": [0, 1, 0, 0]}}
    ranked = ordered_tiles(models, 96, 1536, "axis0", [64, 768, 64])
    assert [(v.args[4], v.width) for v in ranked] == [(32, 768), (16, 768), (32, 64), (16, 64)]
    for invalid in ([], [0], [-32], [32], [336], [100], [160]):
        with pytest.raises(ValueError):
            ordered_tiles(models, 96, 1536, "axis0", invalid)
    for m, n in ((0, 1024), (31, 1001), (64, 0), (16.0, 1024)):
        with pytest.raises(ValueError):
            ordered_tiles(models, m, n, "axis0", [64])
    with pytest.raises(ValueError):
        ordered_tiles(models, 96, 1536, "both", [64])
