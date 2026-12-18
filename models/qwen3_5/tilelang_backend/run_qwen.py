"""Run Qwen3.5-0.8B text generation with TileLang on Ascend 310B1."""

import argparse
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer, PreTrainedTokenizerBase, Qwen3_5ForConditionalGeneration
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from qwen_common.cube_linear import CubeLinear  # noqa: E402
from qwen_common.prefill_gemm import PREFILL_BLOCK_ROWS  # noqa: E402


class PrefillCubeLinear(CubeLinear):
    """Keep CPU weights for new multi-token prefixes in the interactive service."""

    def __init__(self, linear: torch.nn.Linear):
        super().__init__(linear.weight, linear.bias)
        self.cpu_linear = linear

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(1) > 1:
            return self.cpu_linear(x)
        return super().forward(x)


def load_model(path: Path) -> tuple[Qwen3_5ForConditionalGeneration, PreTrainedTokenizerBase]:
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        path, local_files_only=True, dtype=torch.float32, attn_implementation="eager",
    ).eval()
    return model, tokenizer


def encode_prompt(tokenizer: PreTrainedTokenizerBase, prompt: str) -> torch.Tensor:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True, enable_thinking=False, return_dict=True, return_tensors="pt",
    )["input_ids"]


def eos_tokens(
    model: Qwen3_5ForConditionalGeneration, tokenizer: PreTrainedTokenizerBase,
) -> set[int]:
    eos_ids = model.generation_config.eos_token_id
    if eos_ids is None:
        eos_ids = tokenizer.eos_token_id
    return set(eos_ids if isinstance(eos_ids, list) else [eos_ids])


def prepare_projections(
    model: Qwen3_5ForConditionalGeneration, *, keep_cpu_prefill: bool = False,
) -> tuple[int, int]:
    """Offload aligned decode projections in the text model."""
    text_model = model.model.language_model
    projections = [
        (name, module)
        for name, module in text_model.named_modules()
        if isinstance(module, torch.nn.Linear)
    ]
    cpu_projections = 0
    for name, linear in projections:
        if not CubeLinear.supports_shape(*linear.weight.shape):
            # The per-head Gated DeltaNet a/b projections have only 16 output rows.
            cpu_projections += 1
            continue
        projection = (
            PrefillCubeLinear(linear) if keep_cpu_prefill else CubeLinear(linear.weight, linear.bias)
        )
        text_model.set_submodule(name, projection)
    model.lm_head = CubeLinear(model.lm_head.weight, model.lm_head.bias)
    torch.npu.synchronize()
    return len(projections) - cpu_projections + 1, cpu_projections


def prefill(
    model: Qwen3_5ForConditionalGeneration, input_ids: torch.Tensor,
) -> Qwen3_5DynamicCache | None:
    prefix = input_ids[:, :-1]
    if prefix.size(1) == 0:
        return None
    return model.model.language_model(prefix, use_cache=True).past_key_values


def decode_step(
    model: Qwen3_5ForConditionalGeneration,
    token: torch.Tensor,
    cache: Qwen3_5DynamicCache | None,
) -> tuple[torch.Tensor, Qwen3_5DynamicCache]:
    output = model.model.language_model(token, past_key_values=cache, use_cache=True)
    return model.lm_head(output.last_hidden_state)[0, -1], output.past_key_values


def decode(
    model: Qwen3_5ForConditionalGeneration,
    token: torch.Tensor,
    cache: Qwen3_5DynamicCache | None,
    steps: int,
    eos: set[int],
    collect_logits: bool,
) -> tuple[list[int], list[torch.Tensor], list[float]]:
    token_ids, logits, times = [], [], []
    for _ in range(steps):
        start = time.perf_counter()
        scores, cache = decode_step(model, token, cache)
        token = scores.argmax().view(1, 1)
        token_id = token.item()
        times.append(time.perf_counter() - start)
        token_ids.append(token_id)
        if collect_logits:
            logits.append(scores)
        if token_id in eos:
            break
    return token_ids, logits, times


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Local Qwen3.5-0.8B checkpoint")
    parser.add_argument("--prompt", default="What is 2 + 2? Answer in one short sentence.")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--check", action="store_true", help="Compare against CPU FP32 decoding")
    parser.add_argument("--hybrid", action="store_true", help="Use CPU layers with TileLang GEMV")
    parser.add_argument(
        "--tile-ub-bytes", type=int,
        help="Use planner-guided UB tiles for vocabulary selection, DeltaNet and cache reset",
    )
    parser.add_argument(
        "--ub-chunks", type=int, default=1,
        help="Split cache initialization and token selection into this many equal UB tiles",
    )
    parser.add_argument(
        "--delta-rows", type=int, choices=(8, 16, 32, 64), default=16,
        help="State rows per UB tile for DeltaNet prefill and decode (default: 16)",
    )
    parser.add_argument(
        "--delta-block-steps", type=int, choices=range(1, PREFILL_BLOCK_ROWS + 1), default=1,
        help="DeltaNet time block length for NPU prefill (default: 1)",
    )
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if args.hybrid and (args.delta_block_steps != 1 or args.delta_rows != 16):
        parser.error("--delta-block-steps and --delta-rows require the NPU-resident decoder")
    if args.ub_chunks < 1 or (args.hybrid and args.ub_chunks != 1):
        parser.error("--ub-chunks must be positive and requires the NPU-resident decoder")
    if args.tile_ub_bytes is not None:
        from tilelang.engine.ascend_ub import M300_UB_BYTES

        if args.hybrid or args.ub_chunks != 1 or args.delta_rows != 16:
            parser.error("--tile-ub-bytes requires the NPU decoder and default manual settings")
        if not 0 < args.tile_ub_bytes <= M300_UB_BYTES or args.tile_ub_bytes % 32:
            parser.error(f"--tile-ub-bytes requires a positive multiple of 32 up to {M300_UB_BYTES}")

    start = time.perf_counter()
    model, tokenizer = load_model(args.model)
    print(f"CPU model and tokenizer load: {time.perf_counter() - start:.2f} s")

    request_start = time.perf_counter()
    input_ids = encode_prompt(tokenizer, args.prompt)
    tokenize_time = time.perf_counter() - request_start
    token = input_ids[:, -1:]
    eos = eos_tokens(model, tokenizer)
    if args.check:
        reference_ids, reference_logits, _ = decode(
            model, token, prefill(model, input_ids), args.max_new_tokens, eos, True,
        )
        print(f"CPU token IDs = {reference_ids}")

    if args.hybrid:
        start = time.perf_counter()
        cache = prefill(model, input_ids)
        prefill_time = time.perf_counter() - start
        print(f"CPU prefill ({input_ids.size(1) - 1} tokens): {prefill_time:.2f} s")
        start = time.perf_counter()
        projections, cpu_projections = prepare_projections(model)
        prep_time = time.perf_counter() - start
        print(f"Prepared {projections} TileLang projections in {prep_time:.2f} s")
        print(f"CPU decode projections with unaligned dimensions: {cpu_projections}")
        token_ids, actual_logits, times = decode(
            model, token, cache, args.max_new_tokens, eos, args.check,
        )
    else:
        from device_decoder import DeviceDecoder

        start = time.perf_counter()
        device = DeviceDecoder(
            model, input_ids.size(1) + args.max_new_tokens - 1, ub_chunks=args.ub_chunks,
            delta_rows=args.delta_rows, tile_ub_bytes=args.tile_ub_bytes,
        )
        prep_time = time.perf_counter() - start
        print(f"Prepared TileLang device decoder in {prep_time:.2f} s")
        del model
        start = time.perf_counter()
        device_cache = device.new_cache()
        device.append(input_ids[:, :-1], device_cache, delta_block_steps=args.delta_block_steps)
        prefill_time = time.perf_counter() - start
        print(f"NPU prefill ({input_ids.size(1) - 1} tokens): {prefill_time:.2f} s")
        token_ids, actual_logits, times = device.generate(
            token, device_cache, args.max_new_tokens, eos, args.check,
        )
        if device.tiling is not None:
            for line in device.tiling.report():
                print(line)
    elapsed = sum(times)
    before_decode = tokenize_time + prefill_time + prep_time
    print(f"TileLang token IDs = {token_ids}")
    print(tokenizer.decode(token_ids, skip_special_tokens=True))
    print(f"Decode: {len(token_ids)} tokens in {elapsed:.2f} s "
          f"({len(token_ids) / elapsed:.2f} tokens/s)")
    print(f"First token: {before_decode + times[0]:.2f} s (decode step {times[0]:.3f} s)")
    print(f"End-to-end token generation: {before_decode + elapsed:.2f} s")
    if len(times) > 1:
        print(f"Subsequent decode steps: {sum(times[1:]) / (len(times) - 1):.3f} s/token")
    if args.check:
        if not all(scores.isfinite().all().item() for scores in actual_logits + reference_logits):
            raise AssertionError("Non-finite logits in CPU comparison")
        if token_ids != reference_ids:
            raise AssertionError("Greedy token IDs differ from CPU reference")
        max_error = max(
            (actual - expected).abs().max().item()
            for actual, expected in zip(actual_logits, reference_logits, strict=True)
        )
        print(f"CPU comparison: token IDs match; max absolute logits error = {max_error:.6f}")


if __name__ == "__main__":
    main()
