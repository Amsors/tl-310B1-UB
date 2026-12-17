"""Expert-mode bias and half-layout RoPE for one Qwen decode token."""

import tilelang
import tilelang.language as T


@tilelang.jit(out_idx=[-3, -2, -1])
def qkv_bias_rope(query_heads: int, kv_heads: int, head_dim: int):
    half = head_dim // 2

    @T.macro
    def apply_bias(x, bias, head, half_ub, data, bias_ub):
        T.copy(x[head, :], half_ub)
        T.copy(bias[head, :], bias_ub)
        T.barrier_all()
        T.tile.cast(data, half_ub, "CAST_NONE", head_dim)
        T.barrier_all()
        T.tile.add(data, data, bias_ub)
        T.barrier_all()

    @T.macro
    def rotate(data, rotated, sin_ub, cos_ub):
        T.copy(data[half:head_dim], rotated[0:half])
        T.copy(data[0:half], rotated[half:head_dim])
        T.barrier_all()
        T.tile.mul(rotated, rotated, sin_ub)
        T.tile.mul(data, data, cos_ub)
        T.barrier_all()
        T.tile.add(data, data, rotated)
        T.barrier_all()

    @T.macro
    def store(data, half_ub, out, head):
        T.tile.cast(half_ub, data, "CAST_RINT", head_dim)
        T.barrier_all()
        T.copy(half_ub, out[head, :])

    @T.prim_func
    def main(
        Q: T.Tensor((query_heads, head_dim), "float16"),
        K: T.Tensor((kv_heads, head_dim), "float16"),
        V: T.Tensor((kv_heads, head_dim), "float16"),
        BQ: T.Tensor((query_heads, head_dim), "float32"),
        BK: T.Tensor((kv_heads, head_dim), "float32"),
        BV: T.Tensor((kv_heads, head_dim), "float32"),
        Cos: T.Tensor((head_dim,), "float32"),
        SignedSin: T.Tensor((head_dim,), "float32"),
        QOut: T.Tensor((query_heads, head_dim), "float16"),
        KOut: T.Tensor((kv_heads, head_dim), "float16"),
        VOut: T.Tensor((kv_heads, head_dim), "float16"),
    ):
        with T.Kernel(query_heads + 2 * kv_heads, threads=1, is_npu=True):
            head = T.get_block_binding()
            half_ub = T.alloc_ub((head_dim,), "float16")
            data = T.alloc_ub((head_dim,), "float32")
            bias_ub = T.alloc_ub((head_dim,), "float32")
            rotated = T.alloc_ub((head_dim,), "float32")
            sin_ub = T.alloc_ub((head_dim,), "float32")
            cos_ub = T.alloc_ub((head_dim,), "float32")
            with T.Scope("V"):
                if head < query_heads + kv_heads:
                    T.copy(SignedSin, sin_ub)
                    T.copy(Cos, cos_ub)
                    if head < query_heads:
                        apply_bias(Q, BQ, head, half_ub, data, bias_ub)
                        rotate(data, rotated, sin_ub, cos_ub)
                        store(data, half_ub, QOut, head)
                    else:
                        k_head = head - query_heads
                        apply_bias(K, BK, k_head, half_ub, data, bias_ub)
                        rotate(data, rotated, sin_ub, cos_ub)
                        store(data, half_ub, KOut, k_head)
                else:
                    v_head = head - query_heads - kv_heads
                    apply_bias(V, BV, v_head, half_ub, data, bias_ub)
                    store(data, half_ub, VOut, v_head)

    return main
