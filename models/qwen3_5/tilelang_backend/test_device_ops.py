"""Run on 310B1 with the same environment as the TileLang inference entry point."""

from pathlib import Path
import sys

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("torch_npu")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import tilelang  # noqa: E402
from device_ops import (  # noqa: E402
    delta_input, delta_recurrence, delta_recurrence_block, zero_delta_cache,
)
from qwen2_5.decode_ops import vocab_select  # noqa: E402
from qwen2_5.prefill_attention import prefill_scores  # noqa: E402


def test_cube_only_scores_do_not_request_ub_with_planning():
    prim = prefill_scores.__wrapped__(14, 2, 64)
    for strategy in ("", "inplace"):
        config = {"tl.ascend_ub_strategy": strategy}
        with tilelang.tvm.transform.PassContext(opt_level=3, config=config):
            source = tilelang.lower(prim, target="ascendc", platform="M300").kernel_source
        assert "ascend_ub.GetWithOffset" not in source
        assert ("InitBuffer(ascend_ub," in source) == (strategy == "")


@pytest.mark.parametrize("chunks", [0, 3])
def test_ub_chunks_must_partition_both_inputs(chunks):
    with pytest.raises(ValueError, match="evenly divide"):
        zero_delta_cache.__wrapped__(18, 16, 128, chunks)
    with pytest.raises(ValueError, match="evenly divide"):
        vocab_select.__wrapped__(248320, chunks)


@pytest.mark.parametrize("rows", [0, 4, 24])
def test_delta_rows_must_be_aligned_and_divide_state(rows):
    with pytest.raises(ValueError, match="positive multiple of 8"):
        delta_recurrence.__wrapped__(16, 128, rows)
    with pytest.raises(ValueError, match="positive multiple of 8"):
        delta_recurrence_block.__wrapped__(16, 128, 8, True, rows)


@pytest.mark.parametrize(
    ("width", "rows", "reason"),
    [(64, 16, "two 64-element reductions"), (128, 128, "255 repeats")],
)
def test_delta_reduction_limits(width, rows, reason):
    with pytest.raises(ValueError, match=reason):
        delta_recurrence.__wrapped__(16, width, rows)
    with pytest.raises(ValueError, match=reason):
        delta_recurrence_block.__wrapped__(16, width, 8, True, rows)


@pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU required")
@torch.inference_mode()
def test_chunked_cache_and_token_selection():
    history, state = zero_delta_cache(18, 16, 128, 4)()
    assert torch.count_nonzero(history.cpu()) == 0
    assert torch.count_nonzero(state.cpu()) == 0

    records = torch.full((1940, 8), -3.0)
    records[:, 1] = torch.arange(1940) * 128
    # Equal maxima on opposite sides of the first chunk boundary.
    records[484:486, 0] = -1.0
    select = vocab_select(248320, 4)
    assert select(records.npu()).cpu()[0].item() == 484 * 128
    records[-1, 0] = 0
    assert select(records.npu()).cpu()[0].item() == 1939 * 128


@pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU required")
@pytest.mark.parametrize("rows", [8, 16, 32, 64])
@torch.inference_mode()
def test_delta_cache_matches_fp32_over_multiple_steps(rows):
    heads, width, packed_size = 16, 128, 8320
    channels = 3 * heads
    gate_offset = 4 * heads * width
    rng = torch.Generator().manual_seed(807)
    weight = torch.rand((4, channels, width), generator=rng) * 0.5
    params = torch.stack((
        torch.randn(heads, generator=rng) * 0.25,
        -torch.rand(heads, generator=rng) * 2,
    ))
    history = torch.zeros((3, channels, width), dtype=torch.float16)
    recurrent = torch.zeros((heads, width, width))

    weight_npu, params_npu = weight.npu(), params.npu()
    history_npu, recurrent_npu = history.npu(), recurrent.npu()
    prepare = delta_input(heads, width, packed_size)
    update = delta_recurrence(heads, width, rows)

    for _ in range(6):
        packed = (torch.randn(packed_size, generator=rng) * 0.2).half()
        mixed, gates = prepare(packed.npu(), history_npu, weight_npu, params_npu)
        output = update(mixed, gates, recurrent_npu)

        inputs = torch.cat((history, packed[:channels * width].view(1, channels, width)))
        history = inputs[1:]
        q, k, v = F.silu((inputs.float() * weight).sum(0)).chunk(3)
        q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6) * width**-0.5
        k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
        a, b = packed[gate_offset:gate_offset + 2 * heads].float().view(2, heads)
        decay = (F.softplus(a + params[0]) * params[1]).exp()
        beta = b.sigmoid()
        recurrent = recurrent * decay[:, None, None]
        delta = (v - (recurrent * k[:, None, :]).sum(-1)) * beta[:, None]
        recurrent = recurrent + delta[:, :, None] * k[:, None, :]
        expected = (recurrent * q[:, None, :]).sum(-1)

        torch.testing.assert_close(history_npu.cpu(), history, rtol=0, atol=0)
        torch.testing.assert_close(gates.cpu(), torch.stack((decay, beta)), rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(recurrent_npu.cpu(), recurrent, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(output.cpu(), expected, rtol=1e-5, atol=1e-6)
