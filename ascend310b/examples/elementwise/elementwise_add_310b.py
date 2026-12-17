"""310B1 (dav-m300, single AICore) elementwise add smoke test for tilelang-ascend."""
import tilelang
import tilelang.language as T
import torch
import torch_npu  # noqa: F401


@tilelang.jit(out_idx=[-1])
def vec_add(M, N, block_M, block_N, dtype="float"):
    m_num = M // block_M
    n_num = N // block_N

    @T.prim_func
    def main(
            A: T.Tensor((M, N), dtype),
            B: T.Tensor((M, N), dtype),
            C: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(m_num * n_num, threads=1, is_npu=True) as (cid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_ub((block_M, block_N), dtype)
            b_ub = T.alloc_ub((block_M, block_N), dtype)
            c_ub = T.alloc_ub((block_M, block_N), dtype)
            with T.Scope("V"):
                T.copy(A[bx * block_M, by * block_N], a_ub)
                T.copy(B[bx * block_M, by * block_N], b_ub)
                T.barrier_all()
                T.tile.add(c_ub, a_ub, b_ub)
                T.barrier_all()
                T.copy(c_ub, C[bx * block_M, by * block_N])

    return main


if __name__ == "__main__":
    example_shape = (1024, 1024)
    func = vec_add(*example_shape, 64, 128)

    torch.manual_seed(0)
    a = torch.randn(*example_shape).npu()
    b = torch.randn(*example_shape).npu()
    torch.npu.synchronize()
    print("init successful!")

    c = func(a, b)
    # CANN 8.0 + GE_INIT_DISABLE=1: torch_npu aclnn ops (a + b on NPU) cannot
    # initialize GE; compute the reference on CPU instead.
    ref_c = a.cpu() + b.cpu()
    torch.testing.assert_close(c.cpu(), ref_c, rtol=1e-2, atol=1e-2)
    print("Kernel Output Match!")
