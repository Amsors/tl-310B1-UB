"""Device-resident elementwise operations and token selection for the 310B1."""

import tilelang
import tilelang.language as T


@tilelang.jit(out_idx=[-1])
def embedding_lookup(vocab: int, width: int):
    @T.prim_func
    def main(
        token: T.Tensor((8,), "int32"),
        table: T.Tensor((vocab, width), "float16"),
        embedding: T.Tensor((1, width), "float32"),
    ):
        with T.Kernel(1, threads=1, is_npu=True):
            index = T.alloc_ub((8,), "int32")
            row = T.alloc_ub((width,), "float16")
            hidden = T.alloc_ub((width,), "float32")
            with T.Scope("V"):
                T.copy(token, index)
                T.barrier_all()
                T.copy(table[index[0], 0], row)
                T.barrier_all()
                T.tile.cast(hidden, row, "CAST_NONE", width)
                T.barrier_all()
                T.copy(hidden, embedding[0, 0])

    return main


@tilelang.jit(out_idx=[-1])
def swiglu(width: int, rows: int | None = None):
    rows = T.symbolic("rows") if rows is None else rows
    tile = 256 if width % 256 == 0 else 128
    tiles = width // tile

    @T.prim_func
    def main(
        packed: T.Tensor((rows, 2 * width), "float16"),
        output: T.Tensor((rows, width), "float16"),
    ):
        with T.Kernel(rows * tiles, threads=1, is_npu=True):
            block = T.get_block_binding()
            row, col = block // tiles, (block % tiles) * tile
            half_ub = T.alloc_ub((tile,), "float16")
            gate = T.alloc_ub((tile,), "float32")
            up = T.alloc_ub((tile,), "float32")
            temp = T.alloc_ub((tile,), "float32")
            with T.Scope("V"):
                T.copy(packed[row, col], half_ub)
                T.barrier_all()
                T.tile.cast(gate, half_ub, "CAST_NONE", tile)
                T.barrier_all()
                T.copy(packed[row, width + col], half_ub)
                T.tile.mul(temp, gate, -1.0)
                T.tile.exp(temp, temp)
                T.tile.add(temp, temp, 1.0)
                T.tile.div(gate, gate, temp)
                T.barrier_all()
                T.tile.cast(up, half_ub, "CAST_NONE", tile)
                T.tile.mul(gate, gate, up)
                T.tile.cast(half_ub, gate, "CAST_RINT", tile)
                T.barrier_all()
                T.copy(half_ub, output[row, col])

    return main


@tilelang.jit(out_idx=[-2, -1])
def residual_rmsnorm(width: int, eps: float, add_residual: bool, rows: int | None = None):
    rows = T.symbolic("rows") if rows is None else rows
    groups = width // 64
    vector_reduce = width % 64 == 0 and 0 < groups <= 64
    partial_width = max(8, (groups + 7) // 8 * 8)
    update_dtype = "float16" if add_residual else "float32"

    @T.prim_func
    def main(
        residual: T.Tensor((rows, width), "float32"),
        update: T.Tensor((rows, width), update_dtype),
        weight: T.Tensor((width,), "float32"),
        summed: T.Tensor((rows, width), "float32"),
        normed: T.Tensor((rows, width), "float16"),
    ):
        with T.Kernel(rows, threads=1, is_npu=True):
            row = T.get_block_binding()
            x = T.alloc_ub((1, width), "float32")
            scratch = T.alloc_ub((1, width), "float32")
            weights = T.alloc_ub((1, width), "float32")
            half_ub = T.alloc_ub((1, width), "float16")
            partial = T.alloc_ub((partial_width,), "float32")
            rms = T.alloc_ub((1, 8 if vector_reduce else 1), "float32")
            with T.Scope("V"):
                T.copy(residual[row, 0], x)
                T.copy(weight, weights[0, :])
                if add_residual:
                    T.copy(update[row, 0], half_ub)
                    T.barrier_all()
                    T.tile.cast(scratch, half_ub, "CAST_NONE", width)
                    T.tile.add(x, x, scratch)
                T.barrier_all()
                T.copy(x, summed[row, 0])
                T.tile.mul(scratch, x, x)
                T.barrier_all()
                if vector_reduce:
                    T.tile.wholereducesum(partial, scratch, 64, groups, 1, 1, 8)
                    T.barrier_all()
                    T.tile.wholereducesum(rms, partial, groups, 1, 1, 1, 8)
                else:
                    T.reduce_sum(scratch, rms, dim=-1)
                T.barrier_all()
                T.tile.mul(rms[0, :1], rms[0, :1], 1.0 / width)
                T.tile.add(rms[0, :1], rms[0, :1], eps)
                T.tile.sqrt(rms[0, :1], rms[0, :1])
                T.barrier_all()
                T.tile.mul(x, x, 1.0 / rms[0, 0])
                T.tile.mul(x, x, weights)
                T.tile.cast(half_ub, x, "CAST_RINT", width)
                T.barrier_all()
                T.copy(half_ub, normed[row, 0])

    return main


@tilelang.jit(out_idx=[-1])
def vocab_max_tiles(vocab: int):
    tile = 128
    if vocab < tile or vocab % tile:
        raise ValueError("The first vocabulary reduction requires a positive multiple of 128")
    tiles = vocab // tile

    @T.prim_func
    def main(
        logits: T.Tensor((vocab,), "float16"),
        best: T.Tensor((tiles, 8), "float32"),
    ):
        with T.Kernel(tiles, threads=1, is_npu=True):
            block = T.get_block_binding()
            scores = T.alloc_ub((tile,), "float16")
            result = T.alloc_ub((8,), "float32")
            pair = T.alloc_ub((16,), "float16")
            with T.Scope("V"):
                T.copy(logits[block * tile], scores)
                T.barrier_all()
                T.tile.wholereducemax(pair, scores, tile, 1, 1, 1, 8)
                T.barrier_all()
                result[0] = T.cast(pair[0], "float32")
                # The FP16 lane carries the index bits rather than a float value.
                offset = T.cast(T.reinterpret("uint16", pair[1]), "int32")
                result[1] = T.cast(T.cast(block, "int32") * tile + offset, "float32")
                T.barrier_all()
                T.copy(result, best[block, 0])

    return main


@tilelang.jit(out_idx=[-1])
def vocab_select(vocab: int, chunks: int = 1, rows_per_chunk: int | None = None):
    """Keep equal chunks for existing callers, or handle a final short batch of records."""
    if vocab < 128 or vocab % 128:
        raise ValueError("The first vocabulary reduction requires a positive multiple of 128")
    tiles = vocab // 128
    if rows_per_chunk is None:
        if chunks < 1 or tiles % chunks:
            raise ValueError("Vocabulary chunks must evenly divide the tile records")
        rows = tiles // chunks
    else:
        if chunks != 1 or not 1 <= rows_per_chunk <= tiles:
            raise ValueError("rows_per_chunk requires chunks=1 and 1 to vocab/128 records")
        rows = rows_per_chunk
    full, tail = divmod(tiles, rows)
    last = full * rows

    @T.prim_func
    def main(
        best: T.Tensor((tiles, 8), "float32"),
        token_id: T.Tensor((8,), "int32"),
    ):
        with T.Kernel(1, threads=1, is_npu=True):
            records = T.alloc_ub((rows, 8), "float32")
            result = T.alloc_ub((8,), "int32")
            value = T.alloc_var("float32", init=-65536.0)
            index = T.alloc_var("int32", init=0)
            with T.Scope("V"):
                for part in T.serial(full):
                    T.copy(best[part * rows, 0], records)
                    T.barrier_all()
                    for tile in T.serial(rows):
                        # Carry the winner across chunks, keeping the first index on ties.
                        if part * rows + tile == 0 or records[tile, 0] > value:
                            value = records[tile, 0]
                            index = T.cast(records[tile, 1], "int32")
                    if full > 1 or tail > 0:
                        T.barrier_all()
                if tail > 0:
                    # A record is exactly 32 bytes. Bound both DMA regions
                    # and the scalar loop to avoid reading past the last one.
                    T.copy(best[last:tiles, :], records[:tail, :])
                    T.barrier_all()
                    for i in T.serial(tail):
                        if records[i, 0] > value:
                            value = records[i, 0]
                            index = T.cast(records[i, 1], "int32")
                result[0] = index
                T.barrier_all()
                T.copy(result, token_id)

    return main
