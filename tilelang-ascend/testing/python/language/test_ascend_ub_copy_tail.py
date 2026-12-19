"""Check packed M300 FP32 UB copies at the 32-byte boundary."""

import os

import pytest
import tilelang
from tilelang import language as T


def program(n):
    @T.prim_func
    def main(x: T.Tensor((n,), "float32"), result: T.Tensor((n,), "float32")):
        with T.Kernel(1, threads=1, is_npu=True):
            src = T.alloc_ub((n,), "float32")
            dst = T.alloc_ub((n,), "float32")
            T.copy(x, src)
            T.tile.fill(dst, 42.0)
            T.copy(src, dst)
            T.copy(dst, result)

    return main


def compile_copy(n, off):
    kernel = tilelang.compile(
        program(n),
        out_idx=[],
        target="ascendc",
        platform="M300",
        pass_configs={
            "tl.ascend_auto_sync": True,
            "tl.ascend_memory_planning": True,
            "tl.ascend_ub_strategy": "compact",
        },
        compile_flags=["--cce-auto-sync=off"] if off else None,
    )
    assert f"copy_ub_to_ub<float, float, {n}>" in kernel.get_kernel_source()
    return kernel


@pytest.mark.skipif(os.getenv("TL_PLATFORM") != "M300", reason="M300 device test")
@pytest.mark.parametrize("n", [4, 8, 11, 1, 15, 17])
@pytest.mark.parametrize("off", [False, True])
def test_npu_copy_full_blocks_and_tail(n, off):
    import torch

    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("No NPU")
    kernel = compile_copy(n, off)
    # Signed zero, subnormal values, infinities and NaN payloads must survive
    # unchanged. An arithmetic identity would be insufficient here.
    bits = torch.tensor(
        [
            0,
            0x80000000,
            1,
            0x80000001,
            0x7F800000,
            0xFF800000,
            0x7FC01234,
            0x7F800001,
            0xFFC43210,
            0xFF800001,
        ]
    ).int()
    for shift in range(len(bits)):
        x = bits.roll(shift).repeat(n // len(bits) + 1)[:n]
        y = x.bitwise_not().view(torch.float32).npu()
        kernel(x.view(torch.float32).npu(), y)
        assert torch.equal(y.cpu().view(torch.int32), x), (n, shift, x, y.cpu().view(torch.int32))
