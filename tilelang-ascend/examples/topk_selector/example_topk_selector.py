import argparse
from typing import Literal
from collections import Counter

import tilelang as tl
import tilelang.language as T
import torch
from tilelang.utils.target import determine_platform


@tl.jit(
    out_idx=[-1],
    pass_configs={
        tl.PassConfigKey.TIR_MERGE_STATIC_SMEM: True,
        tl.PassConfigKey.TL_ASCEND_AUTO_SYNC: True,
        tl.PassConfigKey.TL_ASCEND_AUTO_CV_SYNC: True,
        tl.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: True,
    },
)
def simple_topk_selector(B: int, N: int, top_k: int, block_N: int, dtype: Literal["float32"] = "float32"):

    VEC_NUM = 2
    INDEX_DTYPE = "int32"

    b_num = T.ceildiv(B, VEC_NUM)
    n_num = T.ceildiv(N, block_N)

    @T.prim_func
    def main(
        x: T.Tensor([B, N], dtype),  # type: ignore
        indices: T.Tensor([B, top_k], INDEX_DTYPE),  # type: ignore
    ):
        with T.Kernel(b_num, is_npu=True) as (cid, vid):
            row_id = (cid * VEC_NUM + vid) % B  # one v-core for one row

            x_ub = T.alloc_ub([block_N], dtype)
            score_accum = T.alloc_ub([N], dtype)
            topk_dst = T.alloc_ub([2 * top_k], dtype)
            topk_index = T.alloc_ub([top_k], dtype)
            output_index = T.alloc_ub([top_k], INDEX_DTYPE)

            # Accumulate all N scores into flat buffer
            for bn in T.serial(n_num):
                T.copy(x[row_id, bn * block_N], x_ub)
                for i in range(block_N):
                    score_accum[bn * block_N + i] = x_ub[i]

            # Sort all N elements and extract top_k
            T.tile.topk(topk_dst, score_accum, top_k, N)
            T.tile.gather_mask(topk_index, topk_dst, "P1010")  # [value, idx] => [idx]
            T.tile.cast(output_index, topk_index, "CAST_ROUND", top_k)

            T.copy(output_index, indices[row_id, :top_k])

    return main


@tl.jit(out_idx=[1])
def scalar_topk_selector(B, N, K):
    """Select descending indices in UB on M300, which lacks native TopK."""
    @T.prim_func
    def main(X: T.Tensor((B, N), "float32"), Y: T.Tensor((B, K), "int32")):
        with T.Kernel(B, threads=1, is_npu=True) as (row):
            scores = T.alloc_ub((N,), "float32")
            indices = T.alloc_ub((N,), "int32")
            selected = T.alloc_ub((K,), "int32")
            with T.Scope("V"):
                T.copy(X[row, 0], scores)
                T.barrier_all()
                for i in T.serial(N):
                    indices[i] = i
                for k in T.serial(K):
                    best = T.alloc_var("int32", init=k)
                    for i in T.serial(k + 1, N):
                        if scores[i] > scores[best]:
                            best = i
                    selected[k] = indices[best]
                    # Discard the selected entry by moving the first live entry.
                    scores[best] = scores[k]
                    indices[best] = indices[k]
                T.barrier_all()
                T.copy(selected, Y[row, 0])

    return main


def ref_program(x, top_k):
    return torch.topk(x, top_k, dim=-1)[1]


def count_per_row_mismatches(indices: torch.Tensor, ref_indices: torch.Tensor):
    row_mismatches = 0

    for i in range(indices.shape[0]):
        ref_indices_np = ref_indices[i].to(torch.int32).numpy()
        indices_np = indices[i].to(torch.int32).numpy()

        ref_indices_set = set(ref_indices_np)
        indices_set = set(indices_np)
        intersection = ref_indices_set & indices_set
        intersection_len = len(intersection)
        indices_len = len(indices_set)
        ref_indices_len = len(ref_indices_set)

        if intersection_len != ref_indices_len:
            row_mismatches += 1

        indices_ratio = intersection_len / indices_len
        ref_indices_ratio = intersection_len / ref_indices_len
        assert indices_ratio == ref_indices_ratio and indices_ratio > 0.99, (
            f"Row {i} check failed: {indices_ratio = }, {ref_indices_ratio = }; {row_mismatches = }"
        )
    return row_mismatches


def count_total_mismatches(indices: torch.Tensor, ref_indices: torch.Tensor):
    assert indices.shape[-1] == ref_indices.shape[-1], "the last dimension of two tensors must be the same"

    total_mismatches = 0

    for i in range(indices.shape[0]):
        indices_row = indices[i].tolist()
        ref_indices_row = ref_indices[i].tolist()

        indices_counter = Counter(indices_row)
        ref_indices_counter = Counter(ref_indices_row)

        diff = (indices_counter - ref_indices_counter) + (ref_indices_counter - indices_counter)
        total_mismatches += sum(diff.values())

    return total_mismatches


def check_case(B: int, N: int, top_k: int):
    x = torch.randn(B, N, dtype=torch.float32)
    if determine_platform() == "M300":
        kernel = scalar_topk_selector(B, N, top_k)
    else:
        kernel = simple_topk_selector(B, N, top_k, top_k // 4)

    indices = kernel(x.npu())
    ref_indices = ref_program(x, top_k)
    indices = indices.cpu()
    ref_indices = ref_indices.cpu()

    row_mismatches = count_per_row_mismatches(indices, ref_indices)
    print(f"Row matches: {B - row_mismatches} / {B}")
    total = B * top_k
    total_mismatches = count_total_mismatches(indices, ref_indices)
    accuracy = 1 - total_mismatches / total
    print(f"Total matches: {total - total_mismatches} / {total}")
    print(f"Accuracy: {accuracy}")
    assert accuracy > 0.99


def main(custom_args=None):
    parser = argparse.ArgumentParser(description="topk_selector Simple Example")
    parser.add_argument("--b", type=int, default=64, help="Matrix dimension B")
    parser.add_argument("--n", type=int, default=4 * 1024, help="Matrix dimension N (max ~8192 for 192KB UB)")
    m300 = determine_platform() == "M300"
    if m300:
        parser.add_argument("--k", type=int, default=16, help="Number of indices to select")
        parser.set_defaults(b=8, n=128)
    args, remains = parser.parse_known_args(custom_args)
    if remains:
        print(f"[{parser.description}]", "Unknown args:", remains)
    B, N = args.b, args.n
    top_k = args.k if m300 else 2048
    if not 0 < top_k <= N:
        parser.error("expected 0 < k <= n")

    torch.manual_seed(0)
    tl.cache.clear_cache()

    check_case(B, N, top_k)
    if not m300:
        check_case(1024, 1024, 128)

    print("topk_selector example passed!")
    print("Kernel Output Match!")


if __name__ == "__main__":
    main()
