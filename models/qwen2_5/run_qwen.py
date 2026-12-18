"""Run Qwen2.5-0.5B-Instruct with TileLang on Ascend 310B1."""

import argparse
import sys
import time
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import Cache
from transformers.models.qwen2.modeling_qwen2 import (
    ALL_ATTENTION_FUNCTIONS,
    Qwen2Attention,
    Qwen2MLP,
    Qwen2RMSNorm,
    apply_rotary_pos_emb,
    eager_attention_forward,
)

from decode_ops import embedding_lookup, residual_rmsnorm, swiglu, vocab_max_tiles, vocab_select
from npu_cache import NpuDecodeCache

models_dir = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(models_dir))
from qwen_common.cube_linear import CubeLinear  # noqa: E402
from qwen_common.prefill_gemm import PREFILL_BLOCK_ROWS  # noqa: E402
from prefill_attention import (  # noqa: E402
    MAX_PREFILL_ROWS,
    prefill_context,
    prefill_qkv,
    prefill_scores,
    prefill_softmax,
)
vendor_examples = models_dir.parent / "tilelang-ascend" / "examples"
sys.path.insert(0, str(vendor_examples / "normalization"))
from rms_norm import _rms_norm  # noqa: E402


class PackedMLP(torch.nn.Module):
    """Use one GEMV for the two projections with the same input."""

    def __init__(self, mlp: Qwen2MLP):
        super().__init__()
        self.gate_up = CubeLinear.pack(mlp.gate_proj.weight, mlp.up_proj.weight)
        self.down = CubeLinear(mlp.down_proj.weight)
        self.act_fn = mlp.act_fn
        self.swiglu = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.swiglu is not None:
            inputs = x.squeeze(0).half()
            tokens = inputs.size(0)
            if tokens > 1:
                padding = -tokens % PREFILL_BLOCK_ROWS
                inputs = torch.nn.functional.pad(inputs, (0, 0, 0, padding))
            return self.project(inputs.npu())[:tokens].cpu().unsqueeze(0).to(x.dtype)
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down(self.act_fn(gate) * up)

    def project(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.size(0) == 1:
            gate_up = self.gate_up.project_npu(inputs.view(-1)).view(1, -1)
            hidden = self.swiglu(gate_up).view(-1)
            return self.down.project_npu(hidden).view(1, -1)
        return self.down.project_rows(self.swiglu(self.gate_up.project_rows(inputs)))


class PackedAttention(torch.nn.Module):
    """Share one Cube QKV projection between prefill and decode."""

    def __init__(self, attention: Qwen2Attention):
        super().__init__()
        self.config = attention.config
        self.layer_idx = attention.layer_idx
        self.head_dim = attention.head_dim
        self.num_key_value_groups = attention.num_key_value_groups
        self.scaling = attention.scaling
        self.is_causal = attention.is_causal
        projections = (attention.q_proj, attention.k_proj, attention.v_proj)
        self.qkv_sizes = tuple(proj.out_features for proj in projections)
        self.qkv = CubeLinear.pack(*(proj.weight for proj in projections))
        self.qkv.bias = torch.cat([proj.bias.detach() for proj in projections])
        self.o_proj = CubeLinear(attention.o_proj.weight)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        past_key_value: Cache | None = None,
        cache_position: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        input_shape = hidden_states.shape[:-1]
        head_shape = (*input_shape, -1, self.head_dim)
        q, k, v = (
            tensor.reshape(head_shape).transpose(1, 2)
            for tensor in self.qkv(hidden_states).split(self.qkv_sizes, dim=-1)
        )
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        if past_key_value is not None:
            k, v = past_key_value.update(
                k, v, self.layer_idx, {"cos": cos, "sin": sin, "cache_position": cache_position},
            )
        attention = eager_attention_forward
        if self.config._attn_implementation == "sdpa" and not kwargs.get("output_attentions"):
            attention = ALL_ATTENTION_FUNCTIONS["sdpa"]
        sliding_window = None
        if self.config.use_sliding_window and self.layer_idx >= self.config.max_window_layers:
            sliding_window = self.config.sliding_window
        context, weights = attention(
            self, q, k, v, attention_mask, dropout=0.0, scaling=self.scaling,
            sliding_window=sliding_window, **kwargs,
        )
        return self.o_proj(context.reshape(*input_shape, -1).contiguous()), weights


class NpuRotaryEmbedding(torch.nn.Module):
    """Prepare one pair of RoPE coefficient vectors for all decoder layers."""

    def __init__(self, rotary: torch.nn.Module):
        super().__init__()
        self.rotary = rotary

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor):
        cos, sin = self.rotary(x, position_ids)
        signed_sin = sin.flatten().clone()
        signed_sin[:signed_sin.numel() // 2].neg_()
        return cos.flatten().npu(), signed_sin.npu()


class NpuAttention(torch.nn.Module):
    """Run an unpadded, single-token Qwen2 attention sublayer on NPU."""

    def __init__(self, attention: PackedAttention, qkv_kernel, attention_kernel):
        super().__init__()
        self.layer_idx = attention.layer_idx
        self.head_dim = attention.head_dim
        self.qkv = attention.qkv
        self.qkv_sizes = [size // self.head_dim for size in attention.qkv_sizes]
        self.output = attention.o_proj
        self.biases = [
            bias.view(-1, self.head_dim).contiguous().npu()
            for bias in self.qkv.bias.split(attention.qkv_sizes)
        ]
        self.qkv_kernel = qkv_kernel
        self.attention_kernel = attention_kernel

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        past_key_value: NpuDecodeCache,
        **kwargs,
    ) -> tuple[torch.Tensor, None]:
        if hidden_states.shape[:2] != (1, 1):
            raise ValueError("NPU attention requires one token and batch size 1")
        vector = hidden_states.flatten().half().npu()
        result = self.project(vector, position_embeddings, past_key_value).cpu()
        return result.to(hidden_states.dtype).view_as(hidden_states), None

    def project(self, vector, position_embeddings, past_key_value):
        projections = self.qkv.project_npu(vector).view(-1, self.head_dim).split(self.qkv_sizes)
        q, k, v = self.qkv_kernel(*projections, *self.biases, *position_embeddings)
        keys, values = past_key_value.update(
            k[None, :, None, :], v[None, :, None, :], self.layer_idx,
        )
        # The occupied prefix ends at the current token. No causal mask is needed.
        context = self.attention_kernel(q, keys, values)
        return self.output.project_npu(context).view(1, -1)


def prepare_npu_attention(model, prefix, steps: int) -> NpuDecodeCache:
    from decode_attention import decode_attention
    from qkv_rope import qkv_bias_rope

    config = model.config
    q_heads = config.num_attention_heads
    kv_heads = config.num_key_value_heads
    head_dim = model.model.layers[0].self_attn.head_dim
    if (q_heads, kv_heads, head_dim) != (14, 2, 64) or config.use_sliding_window:
        raise ValueError("NPU attention requires Qwen2.5-0.5B heads and full attention")
    qkv_kernel = qkv_bias_rope(q_heads, kv_heads, head_dim)
    attention_kernel = decode_attention()
    cache = prefix if isinstance(prefix, NpuDecodeCache) else NpuDecodeCache(
        prefix, len(model.model.layers), kv_heads, head_dim, steps,
    )
    for layer in model.model.layers:
        layer.self_attn = NpuAttention(layer.self_attn, qkv_kernel, attention_kernel)
    model.model.rotary_emb = NpuRotaryEmbedding(model.model.rotary_emb)
    return cache


class TileRMSNorm(torch.nn.Module):
    """Run the RMS reduction and normalization on NPU for one token."""

    def __init__(self, norm: Qwen2RMSNorm):
        super().__init__()
        self.weight = norm.weight
        width = self.weight.numel()
        self.kernel = _rms_norm(
            1, width, 1, width, eps=norm.variance_epsilon, dtype="float", m300=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalized = self.kernel(x.reshape(1, -1).float().npu()).cpu()
        return self.weight * normalized.reshape_as(x).to(x.dtype)


class DeviceDecoder:
    """Keep the FP32 residual and FP16 projection inputs on the device."""

    def __init__(self, model):
        self.model = model
        width, eps = model.config.hidden_size, model.config.rms_norm_eps
        self.initial_norm = residual_rmsnorm(width, eps, False)
        self.add_norm = residual_rmsnorm(width, eps, True)
        self.weights = [
            (layer.input_layernorm.weight.detach().npu(),
             layer.post_attention_layernorm.weight.detach().npu())
            for layer in model.layers
        ]
        self.final_weight = model.norm.weight.detach().npu()
        self.embedding = None

    def enable_embedding(self, weight):
        kernel = embedding_lookup(*weight.shape)
        self.embedding = kernel, weight

    def __call__(self, token, cache, device_token):
        position = torch.tensor([[cache.get_seq_length()]], dtype=torch.long)
        if self.embedding is None:
            residual = self.model.embed_tokens(token).view(1, -1).npu()
        else:
            lookup, weight = self.embedding
            if device_token is None:
                device_token = torch.nn.functional.pad(token.view(-1).int(), (0, 7)).npu()
            residual = lookup(device_token, weight)
        # The rotary module uses the CPU parameter only for its dtype and device.
        rope = self.model.rotary_emb(self.model.norm.weight, position)
        return self.run_layers(
            residual, lambda layer, inputs: layer.self_attn.project(inputs.view(-1), rope, cache),
        ).view(-1)

    def run_layers(self, residual, attention):
        residual, normalized = self.initial_norm(residual, residual, self.weights[0][0])
        for index, (layer, (_, post_weight)) in enumerate(zip(self.model.layers, self.weights)):
            update = attention(layer, normalized)
            residual, normalized = self.add_norm(residual, update, post_weight)
            update = layer.mlp.project(normalized)
            # Fuse the second residual add with the next layer's input norm.
            next_layer = index + 1
            next_weight = (
                self.weights[next_layer][0] if next_layer < len(self.weights) else self.final_weight
            )
            residual, normalized = self.add_norm(residual, update, next_weight)
        return normalized


class DevicePrefill:
    """Build the decode KV cache directly from the padded device prefix."""

    def __init__(self, decoder, length, steps):
        self.decoder = decoder
        self.length = length
        model = decoder.model
        self.rows = (length + PREFILL_BLOCK_ROWS - 1) // PREFILL_BLOCK_ROWS * PREFILL_BLOCK_ROWS
        self.heads = model.config.num_attention_heads
        self.kv_heads = model.config.num_key_value_heads
        self.dim = model.layers[0].self_attn.head_dim
        if (self.heads, self.kv_heads, self.dim) != (14, 2, 64) or model.config.use_sliding_window:
            raise ValueError("NPU prefill attention requires Qwen2.5-0.5B heads and full attention")
        shape = (self.heads, self.kv_heads, self.dim)
        self.qkv = prefill_qkv(*shape)
        self.scores = prefill_scores(*shape)
        self.softmax = prefill_softmax(self.heads, self.rows, self.dim)
        self.context = prefill_context(*shape)
        self.cache = NpuDecodeCache(
            None, len(model.layers), self.kv_heads, self.dim, steps,
            device_prefix_length=length, min_capacity=self.rows,
        )
        self.biases = [layer.self_attn.qkv.bias.view(-1, self.dim).npu() for layer in model.layers]

    def __call__(self, input_ids):
        model = self.decoder.model
        embedding = model.embed_tokens(input_ids[:, :self.length]).squeeze(0)
        padded = torch.nn.functional.pad(embedding, (0, 0, 0, self.rows - self.length)).npu()
        positions = torch.arange(self.rows).unsqueeze(0)
        cos, sin = model.rotary_emb(embedding, positions)
        cos, sin = cos.squeeze(0).npu(), sin.squeeze(0)
        sin[:, :self.dim // 2].neg_()
        signed_sin = sin.npu()
        valid = (positions <= positions.T) & (positions < self.length)
        mask = torch.zeros(self.rows, self.rows).masked_fill_(~valid, float("-inf")).npu()

        def attention(layer, inputs):
            module = layer.self_attn
            index = module.layer_idx
            packed = module.qkv.project_rows(inputs)
            q, k, v = self.qkv(
                packed, self.biases[index], cos, signed_sin,
                self.cache.keys[index][:self.rows], self.cache.values[index][:self.rows],
            )
            probs = self.softmax(self.scores(q, k), mask)
            return module.o_proj.project_rows(self.context(probs, v))

        self.decoder.run_layers(padded, attention)
        return self.cache


def prefill(model, input_ids: torch.Tensor):
    if input_ids.shape[1] == 1:
        return None
    return model.model(input_ids[:, :-1], use_cache=True).past_key_values


def prepare_projections(model, *, use_npu_swiglu: bool = False) -> None:
    activation = swiglu(model.config.intermediate_size) if use_npu_swiglu else None
    for layer in model.model.layers:
        layer.mlp = PackedMLP(layer.mlp)
        layer.mlp.swiglu = activation
        layer.self_attn = PackedAttention(layer.self_attn)
    linears = [(name, module) for name, module in model.named_modules()
               if isinstance(module, torch.nn.Linear)]
    for name, linear in linears:
        model.set_submodule(name, CubeLinear(linear.weight, linear.bias))


def decode(
    model, token: torch.Tensor, cache, steps: int, eos: set[int], collect_logits: bool,
    step_times: list[float] | None = None,
    *,
    device_decoder=None,
    device_argmax=None,
) -> tuple[list[int], list[torch.Tensor]]:
    tokens = []
    logits = []
    device_token = None
    for _ in range(steps):
        start = time.perf_counter()
        if device_decoder is not None:
            vector = device_decoder(token, cache, device_token)
            scores = model.lm_head.project_npu(vector)
        elif device_argmax is not None:
            output = model.model(token, past_key_values=cache, use_cache=True)
            cache = output.past_key_values
            vector = output.last_hidden_state[0, -1].half().npu()
            scores = model.lm_head.project_npu(vector)
        else:
            output = model(token, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = output.past_key_values
            scores = output.logits[0, -1]
        if device_argmax is not None:
            reduce_tiles, select_token = device_argmax
            device_token = select_token(reduce_tiles(scores))
            token = device_token[:1].cpu().long().view(1, 1)
        else:
            scores = scores.cpu() if device_decoder is not None else scores
            token = scores.argmax().view(1, 1)
        if collect_logits:
            logits.append(scores.cpu() if device_argmax is not None else scores)
        token_id = token.item()
        tokens.append(token_id)
        if step_times is not None:
            step_times.append(time.perf_counter() - start)
        if token_id in eos:
            break
    return tokens, logits


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Local Qwen2.5-0.5B-Instruct checkpoint")
    parser.add_argument("--prompt", default="What is 2 + 2? Answer in one short sentence.")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--check", action="store_true", help="Compare against CPU FP32 decoding")
    parser.add_argument("--npu-rmsnorm", action="store_true",
                        help="Run the decode RMSNorm normalization on TileLang")
    parser.add_argument("--npu-attention", action="store_true",
                        help="Run decode attention and keep the KV cache on NPU")
    parser.add_argument("--npu-prefill", action="store_true",
                        help="Run batched prefill projections on NPU")
    parser.add_argument("--npu-prefill-attention", action="store_true",
                        help=f"Build the prefix KV cache on NPU for up to {MAX_PREFILL_ROWS} tokens")
    parser.add_argument("--npu-swiglu", action="store_true",
                        help="Keep SwiGLU between the MLP projections on NPU")
    parser.add_argument("--npu-argmax", action="store_true",
                        help="Select the greedy token on NPU")
    parser.add_argument("--vocab-ub-bytes", type=int,
                        help="Select the final argmax tile within this UB budget (implies --npu-argmax)")
    parser.add_argument("--npu-residual", action="store_true",
                        help="Keep decode residuals and full RMSNorm on NPU; implies NPU attention and SwiGLU")
    parser.add_argument("--npu-embedding", action="store_true",
                        help="Read decode embeddings on NPU; implies device residuals and argmax")
    parser.add_argument("--sdpa", action="store_true",
                        help="Use PyTorch SDPA for attention on CPU")
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    args.npu_residual |= args.npu_embedding
    args.npu_argmax |= args.npu_embedding or args.vocab_ub_bytes is not None
    if args.vocab_ub_bytes is not None:
        from tilelang.engine.ascend_ub import M300_UB_BYTES

        if not 64 <= args.vocab_ub_bytes <= M300_UB_BYTES or args.vocab_ub_bytes % 32:
            parser.error(f"--vocab-ub-bytes requires a multiple of 32 in [64, {M300_UB_BYTES}]")
    args.npu_attention |= args.npu_residual or args.npu_prefill_attention
    args.npu_swiglu |= args.npu_residual or args.npu_prefill_attention
    args.npu_prefill |= args.npu_prefill_attention
    if args.npu_residual and args.npu_rmsnorm:
        parser.error("--npu-residual already runs the complete decode RMSNorm on NPU")

    torch.set_num_threads(2)
    start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=torch.float32, attn_implementation="eager",
    ).eval()
    print(f"CPU model and tokenizer load: {time.perf_counter() - start:.2f} s", flush=True)
    start = time.perf_counter()
    input_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}],
        add_generation_prompt=True, return_tensors="pt",
    )
    tokenize_time = time.perf_counter() - start
    eos_ids = model.generation_config.eos_token_id
    eos = set(eos_ids if isinstance(eos_ids, list) else [eos_ids])
    token = input_ids[:, -1:]
    if args.check:
        reference_ids, reference_logits = decode(
            model, token, prefill(model, input_ids), args.max_new_tokens, eos, True,
        )
        print(f"CPU token IDs = {reference_ids}", flush=True)

    if args.sdpa:
        model.config._attn_implementation = "sdpa"

    request_start = time.perf_counter()
    device_layers = None
    device_prefill = None
    prefix_length = input_ids.numel() - 1
    use_device_prefill = args.npu_prefill_attention and 0 < prefix_length <= MAX_PREFILL_ROWS
    if args.npu_prefill:
        prepare_projections(model, use_npu_swiglu=args.npu_swiglu)
        if prefix_length > 1 or use_device_prefill:
            for module in model.model.modules():
                if isinstance(module, CubeLinear):
                    module.enable_prefill()
        if use_device_prefill:
            device_layers = DeviceDecoder(model.model)
            device_prefill = DevicePrefill(device_layers, prefix_length, args.max_new_tokens)
        elif args.npu_prefill_attention and prefix_length > MAX_PREFILL_ROWS:
            print(f"Prefix exceeds {MAX_PREFILL_ROWS} tokens; using NPU projections and CPU attention",
                  flush=True)
        torch.npu.synchronize()
        print(f"Prepared NPU prefill in "
              f"{time.perf_counter() - request_start:.2f} s", flush=True)
    start = time.perf_counter()
    cache = device_prefill(input_ids) if device_prefill is not None else prefill(model, input_ids)
    if device_prefill is not None:
        torch.npu.synchronize()
    prefill_path = ("NPU attention" if device_prefill is not None
                    else "NPU projection" if args.npu_prefill else "CPU")
    print(f"{prefill_path} prefill ({prefix_length} tokens): "
          f"{time.perf_counter() - start:.2f} s", flush=True)
    start = time.perf_counter()
    if not args.npu_prefill:
        prepare_projections(model, use_npu_swiglu=args.npu_swiglu)
    if args.npu_attention:
        cache = prepare_npu_attention(model, cache, args.max_new_tokens)
        print(f"Prepared NPU attention and KV cache ({cache.capacity} tokens)", flush=True)
    if args.npu_rmsnorm:
        norms = [(name, module) for name, module in model.named_modules()
                 if isinstance(module, Qwen2RMSNorm)]
        for name, norm in norms:
            model.set_submodule(name, TileRMSNorm(norm))
        print(f"Prepared {len(norms)} TileLang RMSNorm modules", flush=True)
    device_decoder = (device_layers or DeviceDecoder(model.model)) if args.npu_residual else None
    if args.npu_embedding:
        if not model.config.tie_word_embeddings:
            parser.error("--npu-embedding requires tied input and output embeddings")
        device_decoder.enable_embedding(model.lm_head.weight_npu)
    device_argmax = None
    if args.npu_argmax:
        vocab = model.config.vocab_size
        if args.vocab_ub_bytes is None:
            selector = vocab_select(vocab)
        else:
            from qwen_common.ub_tiling import plan_vocabulary

            plan = plan_vocabulary(vocab_select, vocab, args.vocab_ub_bytes)
            selector = plan.compile()
            print(f"Vocabulary UB plan: {plan.args[-1]} records per tile, "
                  f"{plan.peak}/{plan.budget} bytes, {len(plan.rejected)} rejected")
        device_argmax = vocab_max_tiles(vocab), selector
    torch.npu.synchronize()
    print(f"Prepared {sum(isinstance(m, CubeLinear) for m in model.modules())} "
          f"TileLang projections in {time.perf_counter() - start:.2f} s", flush=True)

    step_times = []
    start = time.perf_counter()
    token_ids, actual_logits = decode(
        model, token, cache, args.max_new_tokens, eos, args.check, step_times,
        device_decoder=device_decoder, device_argmax=device_argmax,
    )
    elapsed = time.perf_counter() - start
    before_decode = tokenize_time + (start - request_start)
    first_token = before_decode + step_times[0]
    end_to_end = before_decode + elapsed
    print(f"TileLang token IDs = {token_ids}")
    print(tokenizer.decode(token_ids, skip_special_tokens=True))
    print(f"Decode: {len(token_ids)} tokens in {elapsed:.2f} s "
          f"({len(token_ids) / elapsed:.2f} tokens/s)")
    print(f"First token: {first_token:.2f} s (decode step {step_times[0]:.3f} s); "
          f"end-to-end token generation: {end_to_end:.2f} s")
    if len(step_times) > 1:
        print(f"Subsequent decode steps: "
              f"{sum(step_times[1:]) / (len(step_times) - 1):.3f} s/token")
    if args.check:
        if token_ids != reference_ids:
            raise AssertionError("Greedy token IDs differ from CPU reference")
        max_error = max(
            (actual - expected).abs().max().item()
            for actual, expected in zip(actual_logits, reference_logits, strict=True)
        )
        print(f"CPU comparison: token IDs match; max absolute logits error = {max_error:.6f}")


if __name__ == "__main__":
    main()
