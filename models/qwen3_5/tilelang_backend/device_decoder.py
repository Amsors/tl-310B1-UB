"""Device-resident Qwen3.5 text generation using TileLang kernels."""

from dataclasses import dataclass
from time import perf_counter

import torch

from device_ops import (
    attention_gate,
    attention_qkv,
    delta_input,
    delta_input_into,
    delta_output,
    delta_recurrence,
    delta_recurrence_block,
    embedding_rows,
    zero_delta_cache,
    zero_padding,
)
from qwen2_5.decode_attention import decode_attention
from qwen2_5.decode_ops import (
    residual_rmsnorm,
    swiglu,
    vocab_max_tiles,
    vocab_select,
)
from qwen_common.cube_linear import CubeLinear
from qwen_common.prefill_gemm import PREFILL_BLOCK_ROWS


@dataclass
class DeviceCache:
    keys: torch.Tensor
    values: torch.Tensor
    history: torch.Tensor
    recurrent: torch.Tensor
    position: int = 0

    def get_seq_length(self) -> int:
        return self.position


class DeltaLayer:
    def __init__(self, layer, rows: int = 16, tiling=None):
        self.heads, self.width = layer.num_k_heads, layer.head_k_dim
        if (
            self.heads != layer.num_v_heads
            or self.heads % 16
            or self.width != layer.head_v_dim
            or self.width != 128
            or layer.conv_kernel_size != 4
            or layer.conv1d.bias is not None
        ):
            raise ValueError("Unsupported Gated DeltaNet shape for the TileLang device decoder")

        projections = (
            layer.in_proj_qkv.weight, layer.in_proj_z.weight,
            layer.in_proj_a.weight, layer.in_proj_b.weight,
        )
        padding = -sum(weight.size(0) for weight in projections) % CubeLinear.tile
        self.packed = CubeLinear.pack(
            *projections, projections[0].new_zeros((padding, projections[0].size(1))),
        )
        self.output = CubeLinear(layer.out_proj.weight)
        self.packed_size = self.packed.weight_npu.size(0)
        self.input_kernel = delta_input(self.heads, self.width, self.packed_size)
        self.tiling = tiling
        if tiling is None:
            self.set_rows(rows)
        else:
            self.recurrence, self.rows = tiling.choose(
                delta_recurrence, (self.heads, self.width), (64, 32, 16, 8),
            )
        self.output_kernel = delta_output(
            self.heads, self.width, self.packed_size, layer.layer_norm_epsilon,
        )
        self.conv_weight = (
            layer.conv1d.weight.detach().squeeze(1).transpose(0, 1)
            .reshape(4, 3 * self.heads, self.width).contiguous().npu()
        )
        self.gate_params = torch.stack((layer.dt_bias, -layer.A_log.exp())).npu()
        self.norm_weight = layer.norm.weight.detach().npu()

    def set_rows(self, rows: int) -> None:
        """Select matching single-step and prefill tiling between requests."""
        self.recurrence = delta_recurrence(self.heads, self.width, rows)
        self.rows = rows
        self.tiling = None

    def mix(self, packed, history, state, out, stream: int):
        mixed, gates = self.input_kernel(
            packed, history, self.conv_weight, self.gate_params, stream=stream,
        )
        core = self.recurrence(mixed, gates, state, stream=stream)
        self.output_kernel(core, packed, self.norm_weight, out, stream=stream)

    def mix_prefill(self, packed, history, state, out, block_steps: int, stream: int):
        count = packed.size(0)
        prepare = delta_input_into(self.heads, self.width, self.packed_size)
        block_steps = min(block_steps, count)
        mixed = state.new_empty((block_steps, 3 * self.heads, self.width))
        gates = state.new_empty((block_steps, 2, self.heads))
        for begin in range(0, count, block_steps):
            steps = min(block_steps, count - begin)
            if steps == 1:
                self.mix(packed[begin], history, state, out[begin], stream)
                continue
            for step in range(steps):
                prepare(
                    packed[begin + step], history, self.conv_weight, self.gate_params,
                    mixed[step], gates[step], stream=stream,
                )
            if self.tiling is None:
                recurrence = delta_recurrence_block(self.heads, self.width, steps, True, self.rows)
            else:
                recurrence, _ = self.tiling.choose(
                    delta_recurrence_block, (self.heads, self.width, steps, True), (64, 32, 16, 8),
                )
            core = recurrence(mixed[:steps], gates[:steps], state, stream=stream)
            for step in range(steps):
                self.output_kernel(
                    core[step], packed[begin + step], self.norm_weight, out[begin + step],
                    stream=stream,
                )


class AttentionLayer:
    def __init__(self, layer, rotary: int):
        config = layer.config
        if config.attention_bias:
            raise ValueError("The TileLang device decoder requires bias-free attention")
        self.packed = CubeLinear.pack(
            layer.q_proj.weight, layer.k_proj.weight, layer.v_proj.weight,
        )
        self.output = CubeLinear(layer.o_proj.weight)
        heads, kv_heads, width = config.num_attention_heads, config.num_key_value_heads, layer.head_dim
        self.qkv = attention_qkv(heads, kv_heads, width, rotary, config.rms_norm_eps)
        self.attention = decode_attention(heads, kv_heads, width)
        self.gate = attention_gate(heads, kv_heads, width)
        self.q_weight, self.k_weight = (
            (norm.weight.detach() + 1.0).npu() for norm in (layer.q_norm, layer.k_norm)
        )

    def mix(self, packed, rope, key, value, pos: int, out, stream: int):
        query = self.qkv(
            packed, self.q_weight, self.k_weight, rope, key[pos], value[pos], stream=stream,
        )
        attended = self.attention(query, key[:pos + 1], value[:pos + 1], stream=stream)
        self.gate(packed, attended, out, stream=stream)


class DeviceDecoder:
    """Keep activations and caches on NPU through token selection."""

    @torch.inference_mode()
    def __init__(
        self, model, capacity: int, *, ub_chunks: int = 1, delta_rows: int = 16,
        tile_ub_bytes: int | None = None,
    ):
        text = model.model.language_model
        config = model.config.text_config
        width, eps = config.hidden_size, config.rms_norm_eps
        self.capacity = capacity
        self.mixer_width = config.num_attention_heads * config.head_dim
        if self.mixer_width != config.linear_num_value_heads * config.linear_value_head_dim:
            raise ValueError("The TileLang device decoder requires equal mixer output widths")
        if (ub_chunks < 1 or config.linear_key_head_dim % ub_chunks
                or (config.vocab_size // 128) % ub_chunks):
            raise ValueError("UB chunks must evenly divide the state rows and vocabulary records")
        if delta_rows not in (8, 16, 32, 64):
            raise ValueError("DeltaNet rows must be 8, 16, 32 or 64")
        self.tiling = None
        if tile_ub_bytes is not None:
            if (ub_chunks, delta_rows) != (1, 16):
                raise ValueError("Choose automatic UB tiling or manual chunks and rows")
            from ub_plan import DecoderTiling
            from qwen_common.ub_tiling import record_rows

            self.tiling = DecoderTiling(tile_ub_bytes)
            self.select_token, _ = self.tiling.choose(
                vocab_select, (config.vocab_size, 1), record_rows(config.vocab_size),
            )

        self.head = CubeLinear(model.lm_head.weight)
        self.table = (
            self.head.weight_npu if model.lm_head.weight is text.embed_tokens.weight
            else text.embed_tokens.weight.detach().half().npu()
        )
        self.zero_padding = zero_padding(self.mixer_width)
        # The JIT adapter resolves symbolic output shapes on every launch.
        self.prefill_ops, self.decode_ops = (
            (
                embedding_rows(*self.table.shape, rows=rows),
                residual_rmsnorm(width, eps, False, rows=rows),
                residual_rmsnorm(width, eps, True, rows=rows),
                swiglu(config.intermediate_size, rows=rows),
            )
            for rows in (None, 1)
        )
        self.select_tiles = vocab_max_tiles(config.vocab_size)
        if self.tiling is None:
            self.select_token = vocab_select(config.vocab_size, ub_chunks)

        # Text has the same position on all three mRoPE axes. Build the constant
        # lookup table once for the configured context capacity.
        freq = torch.arange(capacity, dtype=torch.float32)[:, None] * text.rotary_emb.inv_freq
        phase = torch.cat((freq, freq), dim=-1)
        sin = phase.sin()
        sin[:, :freq.size(1)].neg_()
        self.rope = torch.stack((phase.cos(), sin), dim=1).npu()

        self.layers = []
        self.input_weight = (text.layers[0].input_layernorm.weight + 1.0).npu()
        full_layers = 0
        delta_layers = 0
        for index, layer in enumerate(text.layers):
            if layer.layer_type == "full_attention":
                mixer = AttentionLayer(layer.self_attn, phase.size(-1))
                cache_index = full_layers
                full_layers += 1
            else:
                mixer = DeltaLayer(layer.linear_attn, delta_rows, self.tiling)
                cache_index = delta_layers
                delta_layers += 1

            next_norm = (
                text.layers[index + 1].input_layernorm
                if index + 1 < len(text.layers) else text.norm
            )
            gate_up = CubeLinear.pack(layer.mlp.gate_proj.weight, layer.mlp.up_proj.weight)
            down = CubeLinear(layer.mlp.down_proj.weight)
            for projection in (mixer.packed, mixer.output, gate_up, down):
                projection.enable_prefill()
            self.layers.append((
                mixer, cache_index,
                (layer.post_attention_layernorm.weight + 1.0).npu(),
                gate_up, down, (next_norm.weight + 1.0).npu(),
            ))
        self.kv_shape = (full_layers, capacity, config.num_key_value_heads, config.head_dim)
        state_width = config.linear_key_head_dim
        shape = (delta_layers, config.linear_num_key_heads, state_width)
        if self.tiling is None:
            self.zero_delta = zero_delta_cache(*shape, ub_chunks)
        else:
            chunks = (c for c in range(1, state_width + 1) if state_width % c == 0)
            self.zero_delta, _ = self.tiling.choose(zero_delta_cache, shape, chunks)
        torch.npu.synchronize()

    def new_cache(self) -> DeviceCache:
        keys = torch.empty(self.kv_shape, dtype=torch.float16, device=self.table.device)
        values = torch.empty_like(keys)
        history, recurrent = self.zero_delta()
        return DeviceCache(keys, values, history, recurrent)

    @staticmethod
    def input_tokens(tokens: torch.Tensor, padding: int = 0) -> torch.Tensor:
        return torch.nn.functional.pad(tokens.view(-1, 1).int(), (0, 7, 0, padding)).npu()

    @staticmethod
    def project_one(projection: CubeLinear, rows: torch.Tensor, *, stream: int) -> torch.Tensor:
        return projection.project_npu(rows.view(-1), stream=stream).view(1, -1)

    def forward(
        self, tokens: torch.Tensor, cache: DeviceCache, count: int, *, delta_block_steps: int = 1,
    ) -> torch.Tensor:
        return self._forward(
            tokens, cache, count, torch.npu.current_stream().npu_stream, delta_block_steps,
        )

    def _forward(
        self, tokens: torch.Tensor, cache: DeviceCache, count: int, stream: int,
        delta_block_steps: int = 1,
    ) -> torch.Tensor:
        pos = cache.position
        if pos + count > self.capacity:
            raise ValueError("TileLang device cache capacity exceeded")
        rows = tokens.size(0)
        embedding_kernel, initial_norm, add_norm, activate = (
            self.decode_ops if rows == 1 else self.prefill_ops
        )
        project = self.project_one if rows == 1 else CubeLinear.project_rows
        embedding = embedding_kernel(tokens, self.table, stream=stream)
        residual, normalized = initial_norm(embedding, embedding, self.input_weight, stream=stream)
        mixed = torch.empty((rows, self.mixer_width), device=self.table.device, dtype=torch.float16)
        if count < rows:
            self.zero_padding(mixed[count:], stream=stream)
        for mixer, index, post_weight, gate_up, down, next_weight in self.layers:
            packed = project(mixer.packed, normalized, stream=stream)
            if isinstance(mixer, DeltaLayer):
                history, state = cache.history[index], cache.recurrent[index]
                if delta_block_steps > 1 and count > 1:
                    mixer.mix_prefill(
                        packed[:count], history, state, mixed[:count], delta_block_steps, stream,
                    )
                else:
                    for row in range(count):
                        mixer.mix(packed[row], history, state, mixed[row], stream)
            else:
                key, value = cache.keys[index], cache.values[index]
                for row in range(count):
                    position = pos + row
                    mixer.mix(
                        packed[row], self.rope[position], key, value, position, mixed[row], stream,
                    )
            update = project(mixer.output, mixed, stream=stream)
            residual, normalized = add_norm(residual, update, post_weight, stream=stream)
            packed = project(gate_up, normalized, stream=stream)
            update = project(down, activate(packed, stream=stream), stream=stream)
            residual, normalized = add_norm(residual, update, next_weight, stream=stream)
        cache.position = pos + count
        return normalized

    def append(self, tokens: torch.Tensor, cache: DeviceCache, *, delta_block_steps: int = 1) -> None:
        if not 1 <= delta_block_steps <= PREFILL_BLOCK_ROWS:
            raise ValueError(f"DeltaNet block length must be in [1, {PREFILL_BLOCK_ROWS}]")
        if cache.position + tokens.numel() > self.capacity:
            raise ValueError("TileLang device cache capacity exceeded")
        for chunk in tokens.view(-1).split(PREFILL_BLOCK_ROWS):
            count = chunk.numel()
            if count:
                padding = PREFILL_BLOCK_ROWS - count if count > 1 else 0
                self.forward(
                    self.input_tokens(chunk, padding), cache, count,
                    delta_block_steps=delta_block_steps,
                )
        torch.npu.synchronize()

    def step(self, token: torch.Tensor, cache: DeviceCache) -> tuple[torch.Tensor, torch.Tensor]:
        stream = torch.npu.current_stream().npu_stream
        normalized = self._forward(token.view(1, 8), cache, 1, stream)
        logits = self.head.project_npu(normalized.view(-1), stream=stream)
        best = self.select_tiles(logits, stream=stream)
        return self.select_token(best, stream=stream), logits

    def generate(self, token, cache, steps, eos, collect_logits=False):
        token_ids, logits, times = [], [], []
        for _ in range(steps):
            start = perf_counter()
            if token.device.type == "cpu":
                token = self.input_tokens(token)[0]
            token, scores = self.step(token, cache)
            token_id = token.cpu()[0].item()
            times.append(perf_counter() - start)
            token_ids.append(token_id)
            if collect_logits:
                logits.append(scores.cpu().float())
            if token_id in eos:
                break
        return token_ids, logits, times
