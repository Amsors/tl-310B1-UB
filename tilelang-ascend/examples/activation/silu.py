import tilelang
import tilelang.language as T
import torch

tilelang.cache.clear_cache()

pass_configs = {
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: True,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: True,
    tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True,
}


@tilelang.jit(out_idx=[1], pass_configs=pass_configs)
def silu(M, N, block_M, block_N, dtype="float"):
    m_num = T.ceildiv(M, block_M)
    n_num = T.ceildiv(N, block_N)

    VEC_NUM = 2

    @T.prim_func
    def main(A: T.Tensor((M, N), dtype), B: T.Tensor((M, N), dtype)):
        with T.Kernel(m_num * n_num, threads=1, is_npu=True) as (cid):
            bx = cid // n_num
            by = cid % n_num

            a_ub = T.alloc_shared((block_M, block_N), dtype)
            b_ub = T.alloc_shared((block_M, block_N), dtype)
            denom_ub = T.alloc_shared((block_M, block_N), dtype)
            zero_ub = T.alloc_shared((block_M, block_N), dtype)

            T.copy(A[bx * block_M, by * block_N], a_ub)
            T.tile.fill(zero_ub, 0.0)
            T.tile.sub(denom_ub, zero_ub, a_ub)
            T.tile.exp(denom_ub, denom_ub)
            T.tile.add(denom_ub, denom_ub, 1.0)
            T.tile.div(b_ub, a_ub, denom_ub)
            T.copy(b_ub, B[bx * block_M, by * block_N])

    return main


torch.manual_seed(0)
# Tests
test_configs = [
    (256, 256, 64, 64),
    (300, 300, 64, 64),
    # 4 live fp32 tiles must fit the 196352B dav-m300 UB: 4*64*128*4=128KB
    # (128x128 would need 256KB and fails memory planning).
    (1024, 50176, 64, 128),
]

for M, N, block_M, block_N in test_configs:
    print(f"Testing SiLU with M={M}, N={N}, block_M={block_M}, block_N={block_N}")
    func = silu(M, N, block_M, block_N)
    print("Init successful!")
    a_cpu = torch.randn(M, N)
    a = a_cpu.npu()
    b = func(a)
    ref_b = a_cpu * torch.sigmoid(a_cpu)
    torch.testing.assert_close(b.cpu(), ref_b, rtol=1e-2, atol=1e-2)
    print("Test passed!")

print("Kernel Output Match!")
