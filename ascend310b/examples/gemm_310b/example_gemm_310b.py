"""310B1 (dav-m300, single AICore) FP16 GEMM test for tilelang-ascend."""
import tilelang
import tilelang.language as T
import torch
import torch_npu  # noqa: F401

tilelang.cache.clear_cache()

M, N, K = 256, 256, 256
block_M, block_N, block_K = 64, 64, 64


@tilelang.jit(out_idx=[-1])
def matmul(M, N, K, block_M, block_N, block_K, dtype="float16", accum_dtype="float"):
    m_num = M // block_M
    n_num = N // block_N

    @T.prim_func
    def main(
            A: T.Tensor((M, K), dtype),
            B: T.Tensor((K, N), dtype),
            C: T.Tensor((M, N), dtype),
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


func = matmul(M, N, K, block_M, block_N, block_K)

torch.manual_seed(0)
a = torch.randn(M, K).half().npu()
b = torch.randn(K, N).half().npu()
torch.npu.synchronize()
print("init successful!")

c = func(a, b)
ref_c = a.cpu().float() @ b.cpu().float()
torch.testing.assert_close(c.cpu().float(), ref_c, rtol=1e-2, atol=1e-2)
print("Kernel Output Match!")
