"""Batched Cube projection for the Ascend 310B1 prefill path."""

import tilelang
import tilelang.language as T


PREFILL_BLOCK_ROWS = 32


@tilelang.jit(out_idx=[-1])
def prefill_gemm(n: int, k: int):
    rows = T.symbolic("rows")
    if n <= 0 or k <= 0 or n % 64 or k % 64:
        raise ValueError("Expected positive output and reduction widths divisible by 64")
    # The first stage of ResNet-18 has only 64 channels.
    block_m = PREFILL_BLOCK_ROWS
    block_n = 128 if n % 128 == 0 else 64
    block_k = 128 if k % 128 == 0 else 64
    n_tiles = n // block_n

    @T.prim_func
    def gemm(
        x: T.Tensor((rows, k), "float16"),
        weight: T.Tensor((n, k), "float16"),
        out: T.Tensor((rows, n), "float16"),
    ):
        with T.Kernel((rows // block_m) * n_tiles, threads=1, is_npu=True) as tile:
            row = tile // n_tiles
            col = tile % n_tiles
            x_l1 = T.alloc_L1((block_m, block_k), "float16")
            weight_l1 = T.alloc_L1((block_n, block_k), "float16")
            out_l0 = T.alloc_L0C((block_m, block_n), "float32")
            with T.Scope("C"):
                for reduction in T.serial(k // block_k):
                    T.copy(x[row * block_m, reduction * block_k], x_l1)
                    T.copy(weight[col * block_n, reduction * block_k], weight_l1)
                    T.barrier_all()
                    T.gemm_v0(x_l1, weight_l1, out_l0, transpose_B=True, init=(reduction == 0))
                    T.barrier_all()
                T.copy(out_l0, out[row * block_m, col * block_n])

    return gemm
