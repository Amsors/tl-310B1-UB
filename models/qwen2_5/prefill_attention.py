"""Batched causal grouped-query attention on Ascend 310B1."""

import tilelang
import tilelang.language as T

from qwen_common.prefill_gemm import PREFILL_BLOCK_ROWS


# Cap each quadratic attention tensor (14 heads, FP16) at 28 MiB.
MAX_PREFILL_ROWS = 1024


@tilelang.jit(out_idx=[-3, -2, -1])
def prefill_qkv(query_heads: int, kv_heads: int, dim: int):
    rows = T.symbolic("rows")
    total_heads = query_heads + 2 * kv_heads
    half_dim = dim // 2

    @T.prim_func
    def main(
        packed: T.Tensor((rows, total_heads * dim), "float16"),
        bias: T.Tensor((total_heads, dim), "float32"),
        cos: T.Tensor((rows, dim), "float32"),
        signed_sin: T.Tensor((rows, dim), "float32"),
        cache_k: T.Tensor((rows, kv_heads, dim), "float16"),
        cache_v: T.Tensor((rows, kv_heads, dim), "float16"),
        query: T.Tensor((query_heads, rows, dim), "float16"),
        key: T.Tensor((kv_heads, rows, dim), "float16"),
        value: T.Tensor((kv_heads, rows, dim), "float16"),
    ):
        with T.Kernel(rows * total_heads, threads=1, is_npu=True):
            block = T.get_block_binding()
            row, head = block // total_heads, block % total_heads
            half_ub = T.alloc_ub((dim,), "float16")
            data = T.alloc_ub((dim,), "float32")
            bias_ub = T.alloc_ub((dim,), "float32")
            rotated = T.alloc_ub((dim,), "float32")
            sin_ub = T.alloc_ub((dim,), "float32")
            cos_ub = T.alloc_ub((dim,), "float32")
            with T.Scope("V"):
                T.copy(packed[row, head * dim], half_ub)
                T.copy(bias[head, 0], bias_ub)
                T.barrier_all()
                T.tile.cast(data, half_ub, "CAST_NONE", dim)
                T.tile.add(data, data, bias_ub)
                T.barrier_all()
                if head < query_heads + kv_heads:
                    T.copy(signed_sin[row, 0], sin_ub)
                    T.copy(cos[row, 0], cos_ub)
                    T.copy(data[half_dim:dim], rotated[:half_dim])
                    T.copy(data[:half_dim], rotated[half_dim:dim])
                    T.barrier_all()
                    T.tile.mul(rotated, rotated, sin_ub)
                    T.tile.mul(data, data, cos_ub)
                    T.tile.add(data, data, rotated)
                T.tile.cast(half_ub, data, "CAST_RINT", dim)
                T.barrier_all()
                if head < query_heads:
                    T.copy(half_ub, query[head, row, 0])
                elif head < query_heads + kv_heads:
                    T.copy(half_ub, key[head - query_heads, row, 0])
                    T.copy(half_ub, cache_k[row, head - query_heads, 0])
                else:
                    T.copy(half_ub, value[head - query_heads - kv_heads, row, 0])
                    T.copy(half_ub, cache_v[row, head - query_heads - kv_heads, 0])

    return main


@tilelang.jit(out_idx=[-1])
def prefill_scores(query_heads: int, kv_heads: int, dim: int):
    rows = T.symbolic("rows")
    block_rows = PREFILL_BLOCK_ROWS
    groups = query_heads // kv_heads

    @T.prim_func
    def main(
        query: T.Tensor((query_heads, rows, dim), "float16"),
        key: T.Tensor((kv_heads, rows, dim), "float16"),
        scores: T.Tensor((query_heads, rows, rows), "float16"),
    ):
        tiles = rows // block_rows
        with T.Kernel(query_heads * tiles * tiles, threads=1, is_npu=True):
            block = T.get_block_binding()
            head = block // (tiles * tiles)
            row = (block // tiles % tiles) * block_rows
            col = (block % tiles) * block_rows
            q_l1 = T.alloc_L1((block_rows, dim), "float16")
            k_l1 = T.alloc_L1((block_rows, dim), "float16")
            score_l0 = T.alloc_L0C((block_rows, block_rows), "float32")
            with T.Scope("C"):
                T.copy(query[head, row, 0], q_l1)
                T.copy(key[head // groups, col, 0], k_l1)
                T.barrier_all()
                T.gemm_v0(q_l1, k_l1, score_l0, transpose_B=True, init=True)
                T.barrier_all()
                T.copy(score_l0, scores[head, row, col])

    return main


@tilelang.jit(out_idx=[-1])
def prefill_softmax(query_heads: int, rows: int, dim: int):
    scale = dim ** -0.5
    group_width = PREFILL_BLOCK_ROWS
    groups = rows // group_width
    stride = group_width // 8
    partial_width = (groups + 7) // 8 * 8

    @T.prim_func
    def main(
        scores: T.Tensor((query_heads, rows, rows), "float16"),
        mask: T.Tensor((rows, rows), "float32"),
        probs: T.Tensor((query_heads, rows, rows), "float16"),
    ):
        with T.Kernel(query_heads * rows, threads=1, is_npu=True):
            block = T.get_block_binding()
            head, row = block // rows, block % rows
            half_ub = T.alloc_ub((1, rows), "float16")
            data = T.alloc_ub((1, rows), "float32")
            mask_ub = T.alloc_ub((1, rows), "float32")
            partial = T.alloc_ub((partial_width,), "float32")
            scalar = T.alloc_ub((8,), "float32")
            with T.Scope("V"):
                T.copy(scores[head, row, 0], half_ub)
                T.copy(mask[row, 0], mask_ub)
                T.barrier_all()
                T.tile.cast(data, half_ub, "CAST_NONE", rows)
                T.tile.mul(data, data, scale)
                T.tile.add(data, data, mask_ub)
                T.barrier_all()
                T.tile.wholereducemax(
                    partial, data, group_width, groups, 1, 1, stride, "ORDER_ONLY_VALUE",
                )
                T.barrier_all()
                T.tile.wholereducemax(scalar, partial, groups, 1, 1, 1, 8, "ORDER_ONLY_VALUE")
                T.barrier_all()
                T.tile.add(data, data, -scalar[0])
                T.tile.exp(data, data)
                T.barrier_all()
                T.tile.wholereducesum(partial, data, group_width, groups, 1, 1, stride)
                T.barrier_all()
                T.tile.wholereducesum(scalar, partial, groups, 1, 1, 1, 8)
                T.barrier_all()
                T.tile.mul(data, data, 1.0 / scalar[0])
                T.tile.cast(half_ub, data, "CAST_RINT", rows)
                T.barrier_all()
                T.copy(half_ub, probs[head, row, 0])

    return main


@tilelang.jit(out_idx=[-1])
def prefill_context(query_heads: int, kv_heads: int, dim: int, causal: bool = True):
    rows = T.symbolic("rows")
    block_rows = PREFILL_BLOCK_ROWS
    groups = query_heads // kv_heads

    @T.prim_func
    def main(
        probs: T.Tensor((query_heads, rows, rows), "float16"),
        value: T.Tensor((kv_heads, rows, dim), "float16"),
        output: T.Tensor((rows, query_heads * dim), "float16"),
    ):
        tiles = rows // block_rows
        with T.Kernel(query_heads * tiles, threads=1, is_npu=True):
            block = T.get_block_binding()
            head = block // tiles
            query_tile = block % tiles
            row = query_tile * block_rows
            prob_l1 = T.alloc_L1((block_rows, block_rows), "float16")
            v_l1 = T.alloc_L1((block_rows, dim), "float16")
            context_l0 = T.alloc_L0C((block_rows, dim), "float32")
            with T.Scope("C"):
                # A bidirectional encoder can attend to all tiles, including later ones.
                for tile in T.serial(query_tile + 1 if causal else tiles):
                    col = tile * block_rows
                    T.copy(probs[head, row, col], prob_l1)
                    T.copy(value[head // groups, col, 0], v_l1)
                    T.barrier_all()
                    T.gemm_v0(prob_l1, v_l1, context_l0, init=(tile == 0))
                    T.barrier_all()
                T.copy(context_l0, output[row, head * dim])

    return main
