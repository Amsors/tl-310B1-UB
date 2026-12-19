"""Compile the public selectors, independent of the exhaustive timing harness."""

import os
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pytestmark = pytest.mark.skipif(os.getenv("TL_PLATFORM") != "M300", reason="M300 board test")


@pytest.mark.parametrize(
    "kw",
    [
        {"widths": []},
        {"widths": [64, 96]},
        {"widths": [48]},
        {"widths": [128]},
        {"rows": [48]},
        {"rows": [True]},
        {"rows": [128]},
        {"budget": 512},
        {"budget": 196353},
        {"arm": "made-up"},
        {"mode": "approx"},
        {"width_preference": "typo"},
    ],
)
def test_quant_selection_rejects_invalid_inputs(kw):
    from select_round5 import choose_quant_tile

    with pytest.raises(ValueError):
        choose_quant_tile(96, 1344, **{"widths": [64], **kw})


@pytest.mark.parametrize(
    "h,dtype", [(63, "float"), (32, "float16"), (256, "bfloat16"), (False, "float")]
)
def test_hidden_selection_rejects_invalid_inputs(h, dtype):
    from select_round5 import choose_lstm_tile

    with pytest.raises(ValueError):
        choose_lstm_tile(h, dtype)


@pytest.mark.parametrize("family", ["rows", "hidden", "relaxed"])
def test_selected_programs_compile_and_run(family):
    import torch
    from bench_round4 import buffers
    from bench_ub_split import as_bytes
    from round4_cases import lstm_args
    from round4_timing import Variant, tile
    from select_round5 import choose_lstm_tile, choose_quant_tile

    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("No NPU")
    if family == "rows":
        variants = [tile(96, 4480, "r3", r, 640) for r in (16, 32)]
        choices = [
            choose_quant_tile(96, 4480, [640], rows=(32, 16), arm=a) for a in ("r3", "balanced")
        ]
        assert [c.args for c in choices] == [(96, 4480, 640, 16), (96, 4480, 640, 32)]
        assert choices[0].rejected[0][1] == 232928 and not choices[1].rejected
    elif family == "hidden":
        variants = [
            Variant("lstm", "r3", lstm_args(4992, "float16"), half) for half in (True, False)
        ]
        choices = [choose_lstm_tile(4992, "float16", arm=a) for a in ("r3", "balanced")]
        assert [c.args[-1] for c in choices] == [True, False]
        assert [c.peak for c in choices] == [99840, 159744]
    else:
        choices = [
            choose_quant_tile(
                96, 1344, [96, 192, 64], rows=[16, 32], mode="relaxed", width_preference=rule
            )
            for rule in ("cost", "power_of_two")
        ]
        assert [c.args[2] for c in choices] == [96, 64]
        variants = [tile(96, 1344, "balanced", c.args[-1], c.args[2]) for c in choices]
    kernels = [c.compile() for c in choices]
    for seed in (0, 1, 2):
        outputs = []
        for v, kernel in zip(variants, kernels):
            device, indices, check = buffers(v, seed)
            kernel(*device)
            actual = [device[i].cpu() for i in indices]
            check(actual)
            outputs.append(actual)
        if family == "relaxed":
            a, b = outputs
            assert torch.equal(a[1], b[1])
            assert (a[0].int() - b[0].int()).abs().max() <= 1
        else:
            assert as_bytes(outputs[0]) == as_bytes(outputs[1])


@pytest.mark.parametrize("sync", [None, False, True])
def test_controls_preserve_sync_setting(sync):
    from plan_round5 import flags
    from round5_cases import LABELS

    key = "tl.ascend_auto_sync"
    original = {} if sync is None else {key: sync}
    for arm in LABELS.values():
        current = flags(original, arm)
        assert current.get(key) is sync
    assert original == ({} if sync is None else {key: sync})
