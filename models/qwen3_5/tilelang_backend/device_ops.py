"""Qwen3.5 vector operators for the Ascend 310B1."""

import tilelang
import tilelang.language as T


@T.macro
def sum_square(x, scratch, partials, chunks):
    T.tile.mul(scratch, x, x)
    T.barrier_all()
    T.tile.wholereducesum(partials, scratch, 64, chunks, 1, 1, 8)
    T.barrier_all()
    T.tile.wholereducesum(partials, partials, chunks, 1, 1, 1, 8)
    T.barrier_all()


@T.macro
def silu(x, scratch):
    T.tile.mul(scratch, x, -1.0)
    T.tile.exp(scratch, scratch)
    T.tile.add(scratch, scratch, 1.0)
    T.tile.div(x, x, scratch)
    T.barrier_all()


def _delta_input(heads: int, width: int, packed_size: int):
    channels = 3 * heads
    gate_offset = 4 * heads * width
    chunks = width // 64

    @T.prim_func
    def main(
        packed: T.Tensor((packed_size,), "float16"),
        history: T.Tensor((3, channels, width), "float16"),
        weight: T.Tensor((4, channels, width), "float32"),
        gate_params: T.Tensor((2, heads), "float32"),
        mixed: T.Tensor((channels, width), "float32"),
        gates: T.Tensor((2, heads), "float32"),
    ):
        with T.Kernel(channels + 1, threads=1, is_npu=True) as channel:
            sample = T.alloc_ub((width,), "float16")
            sample_f = T.alloc_ub((width,), "float32")
            weights = T.alloc_ub((width,), "float32")
            accum = T.alloc_ub((width,), "float32")
            partials = T.alloc_ub((8,), "float32")
            ab = T.alloc_ub((heads,), "float16")
            a = T.alloc_ub((heads,), "float32")
            b = T.alloc_ub((heads,), "float32")
            gate_tmp = T.alloc_ub((heads,), "float32")
            params = T.alloc_ub((heads,), "float32")
            with T.Scope("V"):
                if channel == channels:
                    T.copy(packed[gate_offset], ab)
                    T.copy(gate_params[0, 0], params)
                    T.barrier_all()
                    T.tile.cast(a, ab, "CAST_NONE", heads)
                    T.tile.add(a, a, params)
                    T.tile.abs(gate_tmp, a)
                    T.tile.mul(gate_tmp, gate_tmp, -1.0)
                    T.tile.exp(gate_tmp, gate_tmp)
                    T.tile.add(gate_tmp, gate_tmp, 1.0)
                    T.tile.ln(gate_tmp, gate_tmp)
                    T.tile.relu(a, a)
                    T.tile.add(a, a, gate_tmp)
                    # The next DMA overwrites the UB slots read by the vector pipe.
                    T.barrier_all()
                    T.copy(gate_params[1, 0], params)
                    T.copy(packed[gate_offset + heads], ab)
                    T.barrier_all()
                    T.tile.mul(a, a, params)
                    T.tile.exp(a, a)
                    T.tile.cast(b, ab, "CAST_NONE", heads)
                    T.tile.mul(b, b, -1.0)
                    T.tile.exp(b, b)
                    T.tile.add(b, b, 1.0)
                    T.tile.fill(params, 1.0)
                    T.tile.div(b, params, b)
                    T.barrier_all()
                    T.copy(a, gates[0, 0])
                    T.copy(b, gates[1, 0])
                else:
                    T.tile.fill(accum, 0.0)
                    for i in T.serial(4):
                        if i < 3:
                            T.copy(history[i, channel, 0], sample)
                        else:
                            T.copy(packed[channel * width], sample)
                        T.copy(weight[i, channel, 0], weights)
                        T.barrier_all()
                        T.tile.cast(sample_f, sample, "CAST_NONE", width)
                        T.tile.mul(sample_f, sample_f, weights)
                        T.tile.add(accum, accum, sample_f)
                        if i > 0:
                            T.copy(sample, history[i - 1, channel, 0])
                        T.barrier_all()
                    silu(accum, sample_f)
                    if channel < 2 * heads:
                        sum_square(accum, sample_f, partials, chunks)
                        T.tile.add(partials[0:1], partials[0:1], 1e-6)
                        T.tile.sqrt(partials[0:1], partials[0:1])
                        T.barrier_all()
                        if channel < heads:
                            T.tile.mul(accum, accum, (width ** -0.5) / partials[0])
                        else:
                            T.tile.mul(accum, accum, 1.0 / partials[0])
                        T.barrier_all()
                    T.copy(accum, mixed[channel, 0])

    return main


delta_input = tilelang.jit(out_idx=[-2, -1])(_delta_input)
delta_input_into = tilelang.jit(out_idx=[])(_delta_input)


@T.macro
def delta_update(data, product, query, key, value, decay, beta, partials, result, rows, chunks):
    T.tile.mul(data, data, decay)
    # Reuse the vector operand for each row. The general M300
    # broadcast lowers to separate scalar loads and stores.
    for row in T.serial(rows):
        T.tile.mul(product[row, :], data[row, :], key)
    T.barrier_all()
    T.tile.wholereducesum(partials, product, 64, rows * chunks, 1, 1, 8)
    T.barrier_all()
    for row in T.serial(rows):
        remembered = partials[row * chunks] + partials[row * chunks + 1]
        delta = (value[row] - remembered) * beta
        T.tile.mul(product[row, :], key, delta)
    T.tile.add(data, data, product)
    for row in T.serial(rows):
        T.tile.mul(product[row, :], data[row, :], query)
    T.barrier_all()
    T.tile.wholereducesum(partials, product, 64, rows * chunks, 1, 1, 8)
    T.barrier_all()
    for row in T.serial(rows):
        result[row] = partials[row * chunks] + partials[row * chunks + 1]
    T.barrier_all()


def _validate_delta_rows(width: int, rows: int):
    # delta_update sums exactly two partials per row. AscendC WholeReduceSum
    # accepts at most 255 repeats per call, so 128 full rows require a split.
    if width != 128:
        raise ValueError("DeltaNet requires two 64-element reductions per row")
    if rows * (width // 64) > 255:
        raise ValueError("DeltaNet exceeds the WholeReduceSum limit of 255 repeats")
    # A contiguous FP32 value/result transfer must cover whole 32-byte units.
    if rows < 1 or rows % 8 or width % rows:
        raise ValueError("DeltaNet rows must be a positive multiple of 8 dividing the state width")


@tilelang.jit(out_idx=[-1])
def delta_recurrence(heads: int, width: int, rows: int = 16):
    # State is transposed to [head, value, key], making each dot product contiguous.
    _validate_delta_rows(width, rows)
    tiles = width // rows
    chunks = width // 64

    @T.prim_func
    def main(
        mixed: T.Tensor((3 * heads, width), "float32"),
        gates: T.Tensor((2, heads), "float32"),
        state: T.Tensor((heads, width, width), "float32"),
        output: T.Tensor((heads, width), "float32"),
    ):
        with T.Kernel(heads * tiles, threads=1, is_npu=True) as block:
            head, begin = block // tiles, (block % tiles) * rows
            data = T.alloc_ub((rows, width), "float32")
            product = T.alloc_ub((rows, width), "float32")
            query = T.alloc_ub((width,), "float32")
            key = T.alloc_ub((width,), "float32")
            value = T.alloc_ub((rows,), "float32")
            decay = T.alloc_ub((heads,), "float32")
            beta = T.alloc_ub((heads,), "float32")
            partials = T.alloc_ub((rows * chunks,), "float32")
            result = T.alloc_ub((rows,), "float32")
            with T.Scope("V"):
                T.copy(mixed[head, 0], query)
                T.copy(mixed[heads + head, 0], key)
                T.copy(mixed[2 * heads + head, begin], value)
                T.copy(gates[0, 0], decay)
                T.copy(gates[1, 0], beta)
                T.copy(state[head, begin, 0], data)
                T.barrier_all()
                delta_update(
                    data, product, query, key, value, decay[head], beta[head],
                    partials, result, rows, chunks,
                )
                T.copy(data, state[head, begin, 0])
                T.copy(result, output[head, begin])

    return main


@tilelang.jit(out_idx=[-1])
def delta_recurrence_block(heads: int, width: int, steps: int, keep_state: bool, rows: int = 16):
    _validate_delta_rows(width, rows)
    tiles = width // rows
    chunks = width // 64

    @T.prim_func
    def delta_block(
        mixed: T.Tensor((steps, 3 * heads, width), "float32"),
        gates: T.Tensor((steps, 2, heads), "float32"),
        state: T.Tensor((heads, width, width), "float32"),
        output: T.Tensor((steps, heads, width), "float32"),
    ):
        with T.Kernel(heads * tiles, threads=1, is_npu=True) as block:
            head, begin = block // tiles, (block % tiles) * rows
            data = T.alloc_ub((rows, width), "float32")
            product = T.alloc_ub((rows, width), "float32")
            query = T.alloc_ub((width,), "float32")
            key = T.alloc_ub((width,), "float32")
            value = T.alloc_ub((rows,), "float32")
            decay = T.alloc_ub((heads,), "float32")
            beta = T.alloc_ub((heads,), "float32")
            partials = T.alloc_ub((rows * chunks,), "float32")
            result = T.alloc_ub((rows,), "float32")
            with T.Scope("V"):
                if keep_state:
                    T.copy(state[head, begin, 0], data)
                for step in T.serial(steps):
                    T.copy(mixed[step, head, 0], query)
                    T.copy(mixed[step, heads + head, 0], key)
                    T.copy(mixed[step, 2 * heads + head, begin], value)
                    T.copy(gates[step, 0, 0], decay)
                    T.copy(gates[step, 1, 0], beta)
                    if not keep_state:
                        T.copy(state[head, begin, 0], data)
                    T.barrier_all()
                    delta_update(
                        data, product, query, key, value, decay[head], beta[head],
                        partials, result, rows, chunks,
                    )
                    if not keep_state:
                        T.copy(data, state[head, begin, 0])
                    T.copy(result, output[step, head, begin])
                    # Drain the output DMA before overwriting its UB source. In B
                    # this also orders the state store before the next state load.
                    T.barrier_all()
                if keep_state:
                    T.copy(data, state[head, begin, 0])

    return delta_block


@tilelang.jit(out_idx=[])
def delta_output(heads: int, width: int, packed_size: int, eps: float, split_scratch: bool = False):
    @T.prim_func
    def main(
        core: T.Tensor((heads, width), "float32"),
        packed: T.Tensor((packed_size,), "float16"),
        weight: T.Tensor((width,), "float32"),
        output: T.Tensor((heads * width,), "float16"),
    ):
        with T.Kernel(heads, threads=1, is_npu=True) as head:
            data = T.alloc_ub((width,), "float32")
            gate = T.alloc_ub((width,), "float32")
            scale = T.alloc_ub((width,), "float32")
            scratch = T.alloc_ub((width,), "float32")
            half_ub = T.alloc_ub((width,), "float16")
            rms = T.alloc_ub((8,), "float32")
            with T.Scope("V"):
                T.copy(core[head, 0], data)
                T.copy(packed[(3 * heads + head) * width], half_ub)
                T.copy(weight, scale)
                T.barrier_all()
                # The split variant lets the planner place the two disjoint
                # scratch lifetimes independently, with identical arithmetic.
                if split_scratch:
                    square = T.alloc_ub((width,), "float32")
                    sum_square(data, square, rms, width // 64)
                else:
                    sum_square(data, scratch, rms, width // 64)
                T.tile.mul(rms[0:1], rms[0:1], 1.0 / width)
                T.tile.add(rms[0:1], rms[0:1], eps)
                T.tile.sqrt(rms[0:1], rms[0:1])
                T.tile.cast(gate, half_ub, "CAST_NONE", width)
                T.barrier_all()
                T.tile.mul(data, data, 1.0 / rms[0])
                T.tile.mul(data, data, scale)
                silu(gate, scratch)
                T.tile.mul(data, data, gate)
                T.tile.cast(half_ub, data, "CAST_RINT", width)
                T.barrier_all()
                T.copy(half_ub, output[head * width])

    return main


@tilelang.jit(out_idx=[-1])
def attention_qkv(query_heads: int, kv_heads: int, width: int, rotary: int, eps: float):
    packed_size = (2 * query_heads + 2 * kv_heads) * width
    rotary_half = rotary // 2

    @T.prim_func
    def main(
        packed: T.Tensor((packed_size,), "float16"),
        q_weight: T.Tensor((width,), "float32"),
        k_weight: T.Tensor((width,), "float32"),
        rope: T.Tensor((2, rotary), "float32"),
        key: T.Tensor((kv_heads, width), "float16"),
        value: T.Tensor((kv_heads, width), "float16"),
        query: T.Tensor((query_heads, width), "float16"),
    ):
        with T.Kernel(query_heads + 2 * kv_heads, threads=1, is_npu=True) as head:
            half_ub = T.alloc_ub((width,), "float16")
            data = T.alloc_ub((width,), "float32")
            weight = T.alloc_ub((width,), "float32")
            scratch = T.alloc_ub((width,), "float32")
            rotated = T.alloc_ub((rotary,), "float32")
            cos = T.alloc_ub((rotary,), "float32")
            sin = T.alloc_ub((rotary,), "float32")
            rms = T.alloc_ub((8,), "float32")
            with T.Scope("V"):
                if head < query_heads + kv_heads:
                    if head < query_heads:
                        T.copy(packed[2 * head * width], half_ub)
                        T.copy(q_weight, weight)
                    else:
                        T.copy(packed[(query_heads + head) * width], half_ub)
                        T.copy(k_weight, weight)
                    T.copy(rope[0, 0], cos)
                    T.copy(rope[1, 0], sin)
                    T.barrier_all()
                    T.tile.cast(data, half_ub, "CAST_NONE", width)
                    sum_square(data, scratch, rms, width // 64)
                    T.tile.mul(rms[0:1], rms[0:1], 1.0 / width)
                    T.tile.add(rms[0:1], rms[0:1], eps)
                    T.tile.sqrt(rms[0:1], rms[0:1])
                    T.barrier_all()
                    T.tile.mul(data, data, 1.0 / rms[0])
                    T.tile.mul(data, data, weight)
                    T.barrier_all()
                    T.copy(data[rotary_half:rotary], rotated[0:rotary_half])
                    T.copy(data[0:rotary_half], rotated[rotary_half:rotary])
                    T.barrier_all()
                    T.tile.mul(rotated, rotated, sin)
                    T.tile.mul(data[0:rotary], data[0:rotary], cos)
                    T.tile.add(data[0:rotary], data[0:rotary], rotated)
                    T.tile.cast(half_ub, data, "CAST_RINT", width)
                    T.barrier_all()
                    if head < query_heads:
                        T.copy(half_ub, query[head, 0])
                    else:
                        T.copy(half_ub, key[head - query_heads, 0])
                else:
                    T.copy(packed[(query_heads + head) * width], half_ub)
                    T.barrier_all()
                    T.copy(half_ub, value[head - query_heads - kv_heads, 0])

    return main


@tilelang.jit(out_idx=[])
def attention_gate(query_heads: int, kv_heads: int, width: int):
    packed_size = (2 * query_heads + 2 * kv_heads) * width

    @T.prim_func
    def main(
        packed: T.Tensor((packed_size,), "float16"),
        attended: T.Tensor((query_heads * width,), "float16"),
        output: T.Tensor((query_heads * width,), "float16"),
    ):
        with T.Kernel(query_heads, threads=1, is_npu=True) as head:
            half_ub = T.alloc_ub((width,), "float16")
            data = T.alloc_ub((width,), "float32")
            gate = T.alloc_ub((width,), "float32")
            temp = T.alloc_ub((width,), "float32")
            with T.Scope("V"):
                T.copy(packed[(2 * head + 1) * width], half_ub)
                T.barrier_all()
                T.tile.cast(gate, half_ub, "CAST_NONE", width)
                T.barrier_all()
                T.copy(attended[head * width], half_ub)
                T.tile.mul(gate, gate, -1.0)
                T.tile.exp(gate, gate)
                T.tile.add(gate, gate, 1.0)
                T.barrier_all()
                T.tile.cast(data, half_ub, "CAST_NONE", width)
                T.tile.div(temp, data, gate)
                T.tile.cast(half_ub, temp, "CAST_RINT", width)
                T.barrier_all()
                T.copy(half_ub, output[head * width])

    return main


@tilelang.jit(out_idx=[-1])
def embedding_rows(vocab: int, width: int, rows: int | None = None):
    rows = T.symbolic("rows") if rows is None else rows

    @T.prim_func
    def main(
        tokens: T.Tensor((rows, 8), "int32"),
        table: T.Tensor((vocab, width), "float16"),
        output: T.Tensor((rows, width), "float32"),
    ):
        with T.Kernel(rows, threads=1, is_npu=True) as row:
            index = T.alloc_ub((8,), "int32")
            half_ub = T.alloc_ub((width,), "float16")
            embedding = T.alloc_ub((width,), "float32")
            with T.Scope("V"):
                T.copy(tokens[row, 0], index)
                T.barrier_all()
                T.copy(table[index[0], 0], half_ub)
                T.barrier_all()
                T.tile.cast(embedding, half_ub, "CAST_NONE", width)
                T.barrier_all()
                T.copy(embedding, output[row, 0])

    return main


@tilelang.jit(out_idx=[])
def zero_padding(width: int):
    rows = T.symbolic("rows")

    @T.prim_func
    def main(output: T.Tensor((rows, width), "float16")):
        with T.Kernel(rows, threads=1, is_npu=True) as row:
            zero = T.alloc_ub((width,), "float16")
            with T.Scope("V"):
                T.tile.fill(zero, 0.0)
                T.barrier_all()
                T.copy(zero, output[row, 0])

    return main


@tilelang.jit(out_idx=[-2, -1])
def zero_delta_cache(layers: int, heads: int, width: int, chunks: int = 1):
    if chunks < 1 or width % chunks:
        raise ValueError("Cache chunks must evenly divide the state rows")
    rows = width // chunks

    @T.prim_func
    def main(
        history: T.Tensor((layers, 3, 3 * heads, width), "float16"),
        state: T.Tensor((layers, heads, width, width), "float32"),
    ):
        with T.Kernel(layers * heads, threads=1, is_npu=True) as block:
            layer, head = block // heads, block % heads
            zero = T.alloc_ub((rows, width), "float32")
            half_ub = T.alloc_ub((width,), "float16")
            with T.Scope("V"):
                T.tile.fill(zero, 0.0)
                T.tile.fill(half_ub, 0.0)
                T.barrier_all()
                # Reuse one read-only zero tile across disjoint state rows.
                for part in T.serial(chunks):
                    T.copy(zero, state[layer, head, part * rows, 0])
                for pos in T.serial(3):
                    for channel in T.serial(3):
                        T.copy(half_ub, history[layer, pos, channel * heads + head, 0])

    return main
