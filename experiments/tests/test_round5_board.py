"""Compile unmodified BERT-Tiny GELU and compare all bits with the 310B1 reference."""

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "models"))
pytestmark = pytest.mark.skipif(os.getenv("TL_PLATFORM") != "M300", reason="M300 device test")


@pytest.mark.parametrize("width,dtype", [(512, "float16"), (128, "float32")])
@pytest.mark.parametrize("off", [False, True])
def test_bert_gelu_on_device(width, dtype, off):
    import tilelang
    import torch
    from tilelang.engine.ascend_ub import m300_ub_policy, select_ub_tile
    from ub_transfer.ops import bias_gelu

    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("No NPU")
    dims = [(width, dtype, width)]
    assert bias_gelu.__jit_impl__.out_idx == [-1]
    size = 10 * width
    prepared = []
    for budget in (12 * width, size):
        cfg = m300_ub_policy(budget=budget)
        tile = select_ub_tile(bias_gelu, dims, budget=budget, pass_configs=cfg)
        assert tile.peak == budget and not tile.rejected
        if not off:
            kernel = tile.compile()
        else:
            kernel = tilelang.compile(
                bias_gelu.__wrapped__(*dims[0]),
                out_idx=[-1],
                target="ascendc",
                platform="M300",
                pass_configs=cfg,
                compile_flags=["--cce-auto-sync=off"],
            )
        prepared.append(kernel)
        assert kernel.adapter.result_idx == [2] and bias_gelu.__jit_impl__.out_idx == [-1]
    for seed in range(13):
        gen = torch.Generator().manual_seed(seed)
        rows = (1, 13, 32, 129, 512)[seed % 5]
        x = torch.randn(rows, width, generator=gen, dtype=torch.float16)
        b = torch.randn(width, generator=gen)
        if seed == 0:
            x.zero_()
            b.zero_()
        if seed == 1:
            x[:, ::2] = -7
            x[:, 1::2] = 7
        a, c = x.npu(), b.npu()
        old, new = [k(a, c).cpu() for k in prepared]
        assert torch.equal(old.view(torch.uint8), new.view(torch.uint8))
        ref = torch.nn.functional.gelu(x.float() + b, approximate="tanh")
        tol = 0.004 if dtype == "float16" else 2e-5
        torch.testing.assert_close(new.float(), ref, atol=tol, rtol=tol)
