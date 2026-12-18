"""M300 vector kernels for the bidirectional encoder and both classifiers."""

import tilelang
import tilelang.language as T


@tilelang.jit(out_idx=[-1])
def logits_bias(size: int):
    if size <= 0 or size % 128:
        raise ValueError("The padded vocabulary must use complete projection tiles")

    @T.prim_func
    def main(
        logits: T.Tensor((size,), "float16"),
        bias: T.Tensor((size,), "float32"),
        output: T.Tensor((size,), "float32"),
    ):
        with T.Kernel(size // 128, threads=1, is_npu=True) as block:
            inp_half = T.alloc_ub((128,), "float16")
            data = T.alloc_ub((128,), "float32")
            addend = T.alloc_ub((128,), "float32")
            result = T.alloc_ub((128,), "float32")
            with T.Scope("V"):
                T.copy(logits[block * 128], inp_half)
                T.copy(bias[block * 128], addend)
                T.barrier_all()
                T.tile.cast(data, inp_half, "CAST_NONE", 128)
                T.barrier_all()
                T.tile.add(result, data, addend)
                T.barrier_all()
                T.copy(result, output[block * 128])

    return main


@tilelang.jit(out_idx=[-3, -2, -1])
def split_qkv():
    rows = T.symbolic("rows")

    @T.prim_func
    def main(
        packed: T.Tensor((rows, 384), "float16"),
        bias: T.Tensor((384,), "float32"),
        query: T.Tensor((2, rows, 64), "float16"),
        key: T.Tensor((2, rows, 64), "float16"),
        value: T.Tensor((2, rows, 64), "float16"),
    ):
        with T.Kernel(rows * 6, threads=1, is_npu=True) as block:
            row, head = block // 6, block % 6
            inp = T.alloc_ub((64,), "float16")
            x = T.alloc_ub((64,), "float32")
            b = T.alloc_ub((64,), "float32")
            y = T.alloc_ub((64,), "float32")
            out = T.alloc_ub((64,), "float16")
            with T.Scope("V"):
                T.copy(packed[row, head * 64], inp)
                T.copy(bias[head * 64], b)
                T.barrier_all()
                T.tile.cast(x, inp, "CAST_NONE", 64)
                T.barrier_all()
                T.tile.add(y, x, b)
                T.barrier_all()
                T.tile.cast(out, y, "CAST_RINT", 64)
                T.barrier_all()
                if head < 2:
                    T.copy(out, query[head, row, 0])
                elif head < 4:
                    T.copy(out, key[head - 2, row, 0])
                else:
                    T.copy(out, value[head - 4, row, 0])

    return main


@tilelang.jit(out_idx=[-1])
def residual_bias(embedding: bool):
    """Add a projected update, bias and skip, or word, segment and position."""
    rows = T.symbolic("rows")
    dtype = "float32" if embedding else "float16"

    @T.prim_func
    def main(
        update: T.Tensor((rows, 128), dtype),
        bias: T.Tensor((128,), "float32"),
        skip: T.Tensor((rows, 128), dtype),
        output: T.Tensor((rows, 128), "float32"),
    ):
        with T.Kernel(rows, threads=1, is_npu=True) as row:
            x = T.alloc_ub((128,), "float32")
            y = T.alloc_ub((128,), "float32")
            b = T.alloc_ub((128,), "float32")
            xb = T.alloc_ub((128,), "float32")
            result = T.alloc_ub((128,), "float32")
            with T.Scope("V"):
                T.copy(bias, b)
                if embedding:
                    T.copy(update[row, 0], x)
                    T.copy(skip[row, 0], y)
                else:
                    data = T.alloc_ub((128,), "float16")
                    residual = T.alloc_ub((128,), "float16")
                    T.copy(update[row, 0], data)
                    T.copy(skip[row, 0], residual)
                    T.barrier_all()
                    T.tile.cast(x, data, "CAST_NONE", 128)
                    T.tile.cast(y, residual, "CAST_NONE", 128)
                T.barrier_all()
                T.tile.add(xb, x, b)
                T.barrier_all()
                T.tile.add(result, xb, y)
                T.barrier_all()
                T.copy(result, output[row, 0])

    return main


@tilelang.jit(out_idx=[-1])
def layer_norm():
    rows = T.symbolic("rows")

    @T.prim_func
    def main(
        data: T.Tensor((rows, 128), "float32"),
        gamma: T.Tensor((128,), "float32"),
        beta: T.Tensor((128,), "float32"),
        output: T.Tensor((rows, 128), "float16"),
    ):
        with T.Kernel(rows, threads=1, is_npu=True) as row:
            x = T.alloc_ub((128,), "float32")
            partial = T.alloc_ub((8,), "float32")
            total = T.alloc_ub((8,), "float32")
            centered = T.alloc_ub((128,), "float32")
            square = T.alloc_ub((128,), "float32")
            partial_var = T.alloc_ub((8,), "float32")
            sigma = T.alloc_ub((8,), "float32")
            normalized = T.alloc_ub((128,), "float32")
            weight = T.alloc_ub((128,), "float32")
            bias = T.alloc_ub((128,), "float32")
            scaled = T.alloc_ub((128,), "float32")
            result = T.alloc_ub((128,), "float32")
            out = T.alloc_ub((128,), "float16")
            with T.Scope("V"):
                T.copy(data[row, 0], x)
                T.barrier_all()
                T.tile.wholereducesum(partial, x, 64, 2, 1, 1, 8)
                T.barrier_all()
                T.tile.wholereducesum(total, partial, 2, 1, 1, 1, 8)
                T.barrier_all()
                T.tile.add(centered, x, -total[0] * 0.0078125)
                T.barrier_all()
                T.tile.mul(square, centered, centered)
                T.barrier_all()
                T.tile.wholereducesum(partial_var, square, 64, 2, 1, 1, 8)
                T.barrier_all()
                T.tile.wholereducesum(sigma, partial_var, 2, 1, 1, 1, 8)
                T.barrier_all()
                T.tile.mul(sigma[:1], sigma[:1], 0.0078125)
                T.tile.add(sigma[:1], sigma[:1], 1e-12)
                T.tile.sqrt(sigma[:1], sigma[:1])
                T.copy(gamma, weight)
                T.barrier_all()
                T.tile.mul(normalized, centered, 1.0 / sigma[0])
                T.barrier_all()
                T.tile.mul(scaled, normalized, weight)
                T.copy(beta, bias)
                T.barrier_all()
                T.tile.add(result, scaled, bias)
                T.barrier_all()
                T.tile.cast(out, result, "CAST_RINT", 128)
                T.barrier_all()
                T.copy(out, output[row, 0])

    return main


@tilelang.jit(out_idx=[-1])
def bias_gelu(width: int, output_dtype: str, tile: int):
    """Tanh approximation written as x * sigmoid(sqrt(8/pi) * (x + .044715 x^3))."""
    if tile <= 0 or tile % 64 or width <= 0 or width % tile:
        raise ValueError("Expected a multiple of 64 dividing the hidden width")
    rows = T.symbolic("rows")
    tiles = width // tile

    @T.prim_func
    def main(
        data: T.Tensor((rows, width), "float16"),
        bias: T.Tensor((width,), "float32"),
        output: T.Tensor((rows, width), output_dtype),
    ):
        with T.Kernel(rows * tiles, threads=1, is_npu=True) as block:
            row, col = block // tiles, (block % tiles) * tile
            inp_half = T.alloc_ub((tile,), "float16")
            raw = T.alloc_ub((tile,), "float32")
            b = T.alloc_ub((tile,), "float32")
            x = T.alloc_ub((tile,), "float32")
            square = T.alloc_ub((tile,), "float32")
            factor = T.alloc_ub((tile,), "float32")
            cubic = T.alloc_ub((tile,), "float32")
            arg = T.alloc_ub((tile,), "float32")
            denom = T.alloc_ub((tile,), "float32")
            y = T.alloc_ub((tile,), "float32")
            with T.Scope("V"):
                T.copy(data[row, col], inp_half)
                T.copy(bias[col], b)
                T.barrier_all()
                T.tile.cast(raw, inp_half, "CAST_NONE", tile)
                T.barrier_all()
                T.tile.add(x, raw, b)
                T.barrier_all()
                T.tile.mul(square, x, x)
                T.barrier_all()
                T.tile.mul(factor, square, 0.044715)
                T.tile.add(factor, factor, 1.0)
                T.barrier_all()
                T.tile.mul(cubic, x, factor)
                T.barrier_all()
                T.tile.mul(arg, cubic, -1.5957691216057308)
                T.barrier_all()
                T.tile.exp(denom, arg)
                T.tile.add(denom, denom, 1.0)
                T.barrier_all()
                T.tile.div(y, x, denom)
                T.barrier_all()
                if output_dtype == "float16":
                    out = T.alloc_ub((tile,), "float16")
                    T.tile.cast(out, y, "CAST_RINT", tile)
                    T.barrier_all()
                    T.copy(out, output[row, col])
                else:
                    T.copy(y, output[row, col])

    return main
