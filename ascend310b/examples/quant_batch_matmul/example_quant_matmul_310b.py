"""310B1 INT8 GEMM with INT32 accumulation and FP16 dequantization."""

import tilelang
import tilelang.language as T
import torch
import torch_npu  # noqa: F401

@tilelang.jit(out_idx=[-1])
def int8_matmul(M, N, K, block_M, block_N, block_K, dtype="int8", accum_dtype="int32"):
    assert M % block_M == N % block_N == K % block_K == 0, "GEMM requires full tiles"
    m_num = M // block_M
    n_num = N // block_N

    @T.prim_func
    def main(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((K, N), dtype),
        C: T.Tensor((M, N), accum_dtype),
    ):
        with T.Kernel(m_num * n_num, threads=1, is_npu=True) as (cid):
            bx = cid // n_num
            by = cid % n_num

            a_l1 = T.alloc_L1((block_M, block_K), dtype)
            b_l1 = T.alloc_L1((block_K, block_N), dtype)
            c_l0 = T.alloc_L0C((block_M, block_N), accum_dtype)
            with T.Scope("C"):
                for k in T.serial(K // block_K):
                    T.copy(A[bx * block_M, k * block_K], a_l1)
                    T.copy(B[k * block_K, by * block_N], b_l1)
                    T.barrier_all()
                    T.gemm_v0(a_l1, b_l1, c_l0, init=(k == 0))
                    T.barrier_all()
                T.copy(c_l0, C[bx * block_M, by * block_N])

    return main


@tilelang.jit(out_idx=[2])
def dequantize(M, N, block_M, block_N, per_channel):
    assert M % block_M == N % block_N == 0, "Dequantization requires full tiles"
    n_scale = N if per_channel else 1

    @T.prim_func
    def main(
        A: T.Tensor((M, N), "int32"),
        Scale: T.Tensor((n_scale,), "float32"),
        B: T.Tensor((M, N), "float16"),
    ):
        with T.Kernel(M // block_M * (N // block_N), threads=1, is_npu=True) as (cid):
            row = cid // (N // block_N) * block_M
            col = cid % (N // block_N) * block_N
            a_ub = T.alloc_ub((block_M, block_N), "int32")
            b_ub = T.alloc_ub((block_M, block_N), "float16")
            scales = T.alloc_ub((block_N,), "float32")
            with T.Scope("V"):
                T.copy(A[row, col], a_ub)
                if per_channel:
                    T.copy(Scale[col : col + block_N], scales)
                else:
                    T.copy(Scale[0:1], scales[0:1])
                T.barrier_all()
                for r, c in T.grid(block_M, block_N):
                    b_ub[r, c] = T.Cast(
                        "float16", T.Cast("float32", a_ub[r, c]) * scales[c if per_channel else 0]
                    )
                T.barrier_all()
                T.copy(b_ub, B[row, col])

    return main


if __name__ == "__main__":
    M, N, K = 256, 256, 256
    block_M, block_N, block_K = 64, 64, 64
    func = int8_matmul(M, N, K, block_M, block_N, block_K)

    torch.manual_seed(0)
    a_cpu = torch.randint(-128, 128, (M, K), dtype=torch.int8)
    a = a_cpu.npu()
    b_cpu = torch.randint(-128, 128, (K, N), dtype=torch.int8)
    b = b_cpu.npu()
    torch.npu.synchronize()
    print("init successful!")

    c = func(a, b)
    ref_c = a_cpu.int() @ b_cpu.int()
    torch.testing.assert_close(c.cpu(), ref_c, rtol=0, atol=0)
    print("Kernel Output Match!")

    for per_channel in (False, True):
        # Use quantization scales that keep the reference in FP16 range.
        scale = torch.randn(N if per_channel else 1) / 512
        y = dequantize(M, N, block_M, block_N, per_channel)(c, scale.npu()).cpu()
        expected = (ref_c.float() * scale).half()
        torch.testing.assert_close(y, expected, rtol=0, atol=0)
        print(f"QuantMatmul per_channel={per_channel}: Kernel Output Match!")
