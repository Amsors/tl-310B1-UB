import argparse

import tilelang as tl
import tilelang.language as T

import torch
import torch_npu  # noqa: F401
from tilelang.utils.target import determine_platform

@tl.jit(
    out_idx=[-1],
    pass_configs={
        tl.PassConfigKey.TIR_MERGE_STATIC_SMEM: True,
        tl.PassConfigKey.TL_ASCEND_AUTO_SYNC: True,
        tl.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: True,
    }
)
def simple_gemv(
    N:int, K:int, block_N:int, block_K:int, 
    dtype:str = "float16", accum_dtype:str = "float32"
):
    """ Cube core GEMV implementation"""
    FRACTAL_SIZE = 16  
    # one fractal is 16x16, even (1, 16) will actually take (16, 16) spaces in L1

    n_num = T.ceildiv(N, block_N)
    k_num = T.ceildiv(K, block_K)
    m300 = determine_platform() == "M300"
    threads = 1 if m300 else None

    @T.macro
    def multiply(x, A, y, bn, x_l1, a_l1, c_l0):
        for bk in T.serial(k_num):
            T.copy(x[bk * block_K], x_l1)
            T.copy(A[bn * block_N, bk * block_K], a_l1)
            if m300:
                T.barrier_all()
            T.gemm_v0(x_l1, a_l1, c_l0, transpose_B=True, init=(bk == 0))
            if m300:
                T.barrier_all()
        T.copy(c_l0, y[bn * block_N])

    @T.prim_func
    def main(
        x: T.Tensor((K,), dtype),   # type: ignore
        A: T.Tensor((N, K), dtype), # type: ignore
        y: T.Tensor((N,), dtype),   # type: ignore
    ):
        with T.Kernel(n_num, threads=threads, is_npu=True):
            bn = T.get_block_binding()
            a_l1 = T.alloc_L1((block_N, block_K), dtype)
            x_l1 = T.alloc_L1((FRACTAL_SIZE, block_K), dtype)
            c_l0 = T.alloc_L0C((FRACTAL_SIZE, block_N), accum_dtype)
            if m300:
                with T.Scope("C"):
                    multiply(x, A, y, bn, x_l1, a_l1, c_l0)
            else:
                multiply(x, A, y, bn, x_l1, a_l1, c_l0)

    return main


def ref_program(x, A):
    return x @ A.T


def check_case(N:int, K:int, block_N: int = 64, block_K: int = 128, dtype="float16"):
    torch_dtype_map = {"float16": torch.half, "float32": torch.float32, "float": torch.float32}
    x = torch.randn(K, dtype=torch_dtype_map[dtype])
    A = torch.randn(N, K, dtype=torch_dtype_map[dtype])

    kernel = simple_gemv(N, K, block_N, block_K, dtype=dtype)

    y = kernel(x.npu(), A.npu()).cpu()
    ref_y = ref_program(x.float(), A.float()).to(x.dtype)

    torch.testing.assert_close(y, ref_y, rtol=1e-2, atol=1e-2)


def main(custom_args=None):
    parser = argparse.ArgumentParser(description="GEMV Example")
    parser.add_argument("--n", type=int, default=1024, help="Matrix dimension N")
    parser.add_argument("--k", type=int, default=1024, help="Matrix dimension K")
    args, remains = parser.parse_known_args(custom_args)
    if remains:
        print(f"[{parser.description}]", "Unknown args:", remains)
    N, K = args.n, args.k

    torch.manual_seed(0)

    check_case(N, K, 128, 128)
    if determine_platform() != "M300":
        check_case(N, K, 128, 128, dtype="float32")
    check_case(64, 64, 16, 16)

    print("GEMV example passed!")
    print("Kernel Output Match!")

if __name__ == "__main__":
    main()
