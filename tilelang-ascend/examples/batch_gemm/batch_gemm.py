import argparse

import tilelang
import tilelang.language as T
import torch
import torch_npu  # noqa: F401
from tilelang.utils.target import determine_platform

pass_configs = {
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: True,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: True,
    tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True,
}


@tilelang.jit(out_idx=[-1], pass_configs=pass_configs)
def batch_matmul(B, M, N, K, block_M, block_N, K_L1, dtype="float16", accum_dtype="float"):
    m_num = M // block_M
    n_num = N // block_N
    m300 = determine_platform() == "M300"
    threads = 1 if m300 else None

    @T.macro
    def multiply(A, B, C, a_l1, b_l1, c_l0, bid, bx, by):
        for k in T.serial(T.ceildiv(K, K_L1)):
            T.copy(A[bid, bx * block_M, k * K_L1], a_l1)
            T.copy(B[bid, k * K_L1, by * block_N], b_l1)
            if m300:
                T.barrier_all()
            T.gemm_v0(a_l1, b_l1, c_l0, init=(k == 0))
            if m300:
                T.barrier_all()
        T.copy(c_l0, C[bid, bx * block_M, by * block_N])

    @T.prim_func
    def main(
            A_mat: T.Tensor((B, M, K), dtype),
            B_mat: T.Tensor((B, K, N), dtype),
            C_mat: T.Tensor((B, M, N), dtype),
    ):
        total = B * m_num * n_num
        with T.Kernel(total, threads=threads, is_npu=True):
            cid = T.get_block_binding()
            bid = cid // (m_num * n_num)
            rem = cid % (m_num * n_num)
            bx = rem // n_num
            by = rem % n_num

            if m300:
                a_l1 = T.alloc_L1((block_M, K_L1), dtype)
                b_l1 = T.alloc_L1((K_L1, block_N), dtype)
                c_l0 = T.alloc_L0C((block_M, block_N), accum_dtype)
                with T.Scope("C"):
                    multiply(A_mat, B_mat, C_mat, a_l1, b_l1, c_l0, bid, bx, by)
            else:
                a_l1 = T.alloc_shared((block_M, K_L1), dtype)
                b_l1 = T.alloc_shared((K_L1, block_N), dtype)
                c_l0 = T.alloc_fragment((block_M, block_N), accum_dtype)
                multiply(A_mat, B_mat, C_mat, a_l1, b_l1, c_l0, bid, bx, by)

    return main


def main():
    parser = argparse.ArgumentParser(description="NPU Batch Kernel Compilation")
    parser.add_argument("--b", type=int, default=8, help="Batch size")
    parser.add_argument("--m", type=int, default=1024, help="Matrix M dimension")
    parser.add_argument("--n", type=int, default=1024, help="Matrix N dimension")
    parser.add_argument("--k", type=int, default=1024, help="Matrix K dimension")
    args = parser.parse_args()

    batch, m, n, k = args.b, args.m, args.n, args.k
    block_m, block_n, block_k = 128, 256, 64
    if min(batch, m, n, k) <= 0 or m % block_m or n % block_n:
        parser.error("dimensions must be positive and M/N must be multiples of 128/256")

    torch.manual_seed(0)
    a = torch.randn(batch, m, k, dtype=torch.float16)
    b = torch.randn(batch, k, n, dtype=torch.float16)
    kernel = batch_matmul(batch, m, n, k, block_m, block_n, block_k)
    actual = kernel(a.npu(), b.npu()).cpu()
    expected = (a.float() @ b.float()).half()

    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)
    print("Batch Kernel Output Match!")


if __name__ == "__main__":
    main()
