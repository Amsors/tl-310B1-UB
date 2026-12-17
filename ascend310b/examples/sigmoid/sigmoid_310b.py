"""310B1 (dav-m300, single AICore) sigmoid test: expert pattern like relu_310b.
sigmoid(x) = 1 / (1 + exp(-x)) composed from verified count-form ops.
"""
import tilelang
import tilelang.language as T
import torch
import torch_npu  # noqa: F401


@tilelang.jit(out_idx=[-1])
def sigmoid(M, N, block_M, block_N, dtype="float"):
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
            t_ub = T.alloc_ub((block_M, block_N), dtype)
            c_ub = T.alloc_ub((block_M, block_N), dtype)
            with T.Scope("V"):
                T.copy(A[bx * block_M, by * block_N], a_ub)
                T.barrier_all()
                T.tile.fill(t_ub, 0.0)
                T.tile.sub(t_ub, t_ub, a_ub)          # t = -x
                T.tile.exp(t_ub, t_ub)                 # t = exp(-x)
                T.tile.add(t_ub, t_ub, 1.0)            # t = 1 + exp(-x)
                T.tile.reciprocal(c_ub, t_ub)          # c = 1 / (1+exp(-x))
                T.barrier_all()
                T.copy(c_ub, C[bx * block_M, by * block_N])
    return main


if __name__ == "__main__":
    tilelang.cache.clear_cache()
    example_shape = (1024, 1024)
    func = sigmoid(*example_shape, 64, 128)

    torch.manual_seed(0)
    a = torch.randn(*example_shape).npu()
    torch.npu.synchronize()
    print("init successful!")

    c = func(a)
    ref_c = torch.sigmoid(a.cpu())
    diff = (c.cpu() - ref_c).abs()
    print(f"max diff: {diff.max().item():.6f}")
    torch.testing.assert_close(c.cpu(), ref_c, rtol=1e-2, atol=1e-2)
    print("Kernel Output Match!")
