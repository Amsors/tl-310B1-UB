"""Single-token grouped-query attention for Ascend 310B1."""

import tilelang
import tilelang.language as T


@tilelang.jit(out_idx=[-1])
def decode_attention(
    query_heads: int = 14,
    kv_heads: int = 2,
    head_dim: int = 64,
):
    """Attend to the occupied prefix of a token-major FP16 KV cache."""
    length = T.symbolic("length")
    heads_per_group = query_heads // kv_heads
    scale = head_dim ** -0.5
    vector_reduce = head_dim >= 128 and head_dim % 64 == 0 and head_dim <= 512
    chunks = head_dim // 64

    @T.prim_func
    def attention(
        query: T.Tensor((query_heads, head_dim), "float16"),
        key: T.Tensor((length, kv_heads, head_dim), "float16"),
        value: T.Tensor((length, kv_heads, head_dim), "float16"),
        output: T.Tensor((query_heads * head_dim,), "float16"),
    ):
        with T.Kernel(query_heads, threads=1, is_npu=True):
            head = T.get_block_binding()
            kv_head = head // heads_per_group
            row_half = T.alloc_ub((1, head_dim), "float16")
            query_float = T.alloc_ub((1, head_dim), "float32")
            row_float = T.alloc_ub((1, head_dim), "float32")
            weighted_value = T.alloc_ub((1, head_dim), "float32")
            score = T.alloc_ub((1, 1), "float32")
            partials = T.alloc_ub((8,), "float32")
            # Two scalar weights share one 32-byte vector operand.
            factors = T.alloc_ub((1, 8), "float32")
            max_score = T.alloc_var("float32", init=-3.402823e38)
            normalizer = T.alloc_var("float32", init=0.0)

            with T.Scope("V"):
                T.copy(query[head, 0], row_half)
                T.barrier_all()
                T.tile.cast(query_float, row_half, "CAST_NONE", head_dim)
                T.tile.fill(weighted_value, 0.0)
                T.tile.fill(factors, 0.0)
                T.barrier_all()

                for pos in T.serial(length):
                    T.copy(key[pos, kv_head, 0], row_half)
                    T.barrier_all()
                    T.tile.cast(row_float, row_half, "CAST_NONE", head_dim)
                    T.tile.mul(row_float, row_float, query_float)
                    T.barrier_all()
                    if vector_reduce:
                        T.tile.wholereducesum(partials, row_float, 64, chunks, 1, 1, 8)
                        T.barrier_all()
                        T.tile.wholereducesum(score, partials, chunks, 1, 1, 1, 8)
                    else:
                        T.reduce_sum(row_float, score, dim=-1)
                    T.barrier_all()

                    # Rescale the previous sum and weighted value to the new maximum.
                    logit = score[0, 0] * scale
                    new_max = T.max(max_score, logit)
                    factors[0, 0] = max_score - new_max
                    factors[0, 1] = logit - new_max
                    max_score = new_max
                    T.barrier_all()
                    T.tile.exp(factors, factors)
                    T.copy(value[pos, kv_head, 0], row_half)
                    T.barrier_all()

                    old_weight = factors[0, 0]
                    new_weight = factors[0, 1]
                    normalizer = normalizer * old_weight + new_weight
                    T.tile.cast(row_float, row_half, "CAST_NONE", head_dim)
                    T.tile.mul(row_float, row_float, new_weight)
                    T.tile.mul(weighted_value, weighted_value, old_weight)
                    T.tile.add(weighted_value, weighted_value, row_float)
                    T.barrier_all()

                T.tile.mul(weighted_value, weighted_value, 1.0 / normalizer)
                T.tile.cast(row_half, weighted_value, "CAST_RINT", head_dim)
                T.barrier_all()
                T.copy(row_half, output[head * head_dim : (head + 1) * head_dim])

    return attention
