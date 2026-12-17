"""Run on 310B1 with the same environment as the TileLang inference entry point."""

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("torch_npu")

from device_ops import delta_input, delta_recurrence  # noqa: E402


@pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU required")
@torch.inference_mode()
def test_delta_cache_matches_fp32_over_multiple_steps():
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
    update = delta_recurrence(heads, width)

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
