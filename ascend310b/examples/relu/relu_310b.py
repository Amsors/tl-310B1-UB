"""310B1 (dav-m300, single AICore) ReLU test for tilelang-ascend."""
import tilelang
import tilelang.language as T
import torch
import torch_npu  # noqa: F401

tilelang.cache.clear_cache()

M, N = 1024, 1024
block_M, block_N = 64, 128  # 2 * 64*128*4B = 64KB UB per block (< 248KB)


@tilelang.jit(out_idx=[-1])
def relu(M, N, block_M, block_N, dtype="float"):
    m_num = M // block_M
    n_num = N // block_N

    @T.prim_func
    def main(
            A: T.Tensor((M, N), dtype),
            C: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(m_num * n_num, threads=1, is_npu=True) as (cid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M, block_N), dtype)
            c_ub = T.alloc_ub((block_M, block_N), dtype)
            with T.Scope("V"):
                T.copy(A[bx * block_M, by * block_N], a_ub)
                T.barrier_all()
                T.tile.relu(c_ub, a_ub)
                T.barrier_all()
                T.copy(c_ub, C[bx * block_M, by * block_N])

    return main


func = relu(M, N, block_M, block_N)

torch.manual_seed(0)
a = torch.randn(M, N).npu()
torch.npu.synchronize()
print("init successful!")

c = func(a)
ref_c = torch.relu(a.cpu())
torch.testing.assert_close(c.cpu(), ref_c, rtol=0, atol=0)
print("Kernel Output Match!")
