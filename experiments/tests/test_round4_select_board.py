"""End-to-end opt-in selector check outside the calibration and validation grids."""

import os
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


@pytest.mark.skipif(os.environ.get("TL_PLATFORM") != "M300", reason="M300 device test")
@pytest.mark.parametrize("preference", ["cost", "multiple_of_64", "power_of_two"])
def test_select_compile_and_compare_new_input(preference):
    import torch
    import tilelang  # noqa: F401

    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("No NPU")
    from bench_quant_loop import compare, inputs
    from bench_split_tiles import FUSED, inputs_outputs
    from bench_ub_split import as_bytes
    from round4_cases import BUDGET
    from round4_timing import ALIGNMENT, CALIBRATION, VALIDATION
    from select_round4 import choose_quant_tile

    m, n = 96, 1536
    assert (m, n) not in VALIDATION and (m, n) not in ALIGNMENT and (m, n) != CALIBRATION
    widths = (64, 96, 128, 192, 256, 384, 512)
    optimized = choose_quant_tile(m, n, widths, arm="axis0", width_preference=preference)
    _, _, w, r = optimized.args
    assert w in widths and r in (16, 32)
    if preference == "multiple_of_64":
        assert w % 64 == 0
    if preference == "power_of_two":
        assert w & (w - 1) == 0
    old = choose_quant_tile(m, n, [w], arm="r3")
    assert old.args[2] == w
    programs = []
    for tile in (old, optimized):
        assert 0 < tile.live <= tile.peak <= BUDGET
        kernel = tile.compile()
        count = kernel.get_kernel_source().count("M300BroadcastMul<0,")
        assert count == (0 if tile is old else 2)
        programs.append(kernel)
    for seed in (0, 1, 2, 3, 19, 310):
        host = inputs(m, n, seed)
        ref = FUSED.golden_add_rms_norm_dynamic_quant(*host)
        outputs = []
        for kernel in programs:
            params = inputs_outputs(host, ref)
            kernel(*params)
            result = [v.cpu() for v in params[-3:]]
            assert not (result[0] == -128).any()
            assert compare(host, ref, result)["max_midpoint_distance"] <= 0.001
            outputs.append(as_bytes(result))
        assert outputs[0] == outputs[1]
