"""Qwen2.5 request timing and decode/prefill ablations."""

import argparse
from pathlib import Path
import sys
from time import perf_counter

from common import QWEN25, ROOT, Records, board, measure, save_request

PROMPT = "What is 2 + 2? Answer in one short sentence."
BACKGROUND = "This is a line of background information. "
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
MODES = {
    "cpu": (),
    "cpu-sdpa": ("sdpa",),
    "projection": (),
    "attention": ("attention",),
    "swiglu": ("attention", "swiglu"),
    "swiglu-argmax": ("attention", "swiglu", "argmax"),
    "residual": ("attention", "swiglu", "residual"),
    "residual-argmax": ("attention", "swiglu", "residual", "argmax"),
    "embedding": ("attention", "swiglu", "residual", "argmax", "embedding"),
    "rmsnorm": ("rmsnorm",),
    "mixed-eager": ("attention", "gemm"),
    "mixed-sdpa": ("attention", "gemm", "sdpa"),
    "mixed-swiglu": ("attention", "gemm", "sdpa", "swiglu"),
    "device": ("attention", "gemm", "swiglu", "device_prefill"),
}


def load_model(path, attention):
    import torch
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, torch_dtype=torch.float32, attn_implementation=attention,
    ).eval()


def prefill(model, ids):
    return model.model(ids[:, :-1], use_cache=True).past_key_values


def cpu_decode(model, token, cache, steps, eos):
    ids, times = [], []
    for _ in range(steps):
        start = perf_counter()
        output = model(token, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = output.past_key_values
        token = output.logits[0, -1].argmax().view(1, 1)
        token_id = token.item()
        times.append(perf_counter() - start)
        ids.append(token_id)
        if token_id in eos:
            break
    return ids, times


class TileLangRequests:
    def __init__(self, model, flags, steps):
        import torch
        import torch_npu

        sys.path.insert(0, str(ROOT / "models/qwen2_5"))
        import run_qwen as q2

        self.torch, self.q2, self.model = torch, q2, model
        self.steps = steps
        self.cpu_model = None
        q2.prepare_projections(model, use_npu_swiglu="swiglu" in flags)
        if "gemm" in flags:
            for module in model.model.modules():
                if isinstance(module, q2.CubeLinear):
                    module.enable_prefill()

        self.layers = model.model.layers
        self.prefill_attn = [layer.self_attn for layer in self.layers]
        self.prefill_rope = model.model.rotary_emb
        self.prefill_decoder = q2.DeviceDecoder(model.model) if "device_prefill" in flags else None
        self.attention = "attention" in flags
        if self.attention:
            q2.prepare_npu_attention(model, None, steps)
        self.decode_attn = [layer.self_attn for layer in self.layers]
        self.decode_rope = model.model.rotary_emb
        if "rmsnorm" in flags:
            norms = [(name, module) for name, module in model.named_modules()
                     if isinstance(module, q2.Qwen2RMSNorm)]
            for name, module in norms:
                model.set_submodule(name, q2.TileRMSNorm(module))
        self.decoder = q2.DeviceDecoder(model.model) if "residual" in flags else None
        if "embedding" in flags:
            self.decoder.enable_embedding(model.lm_head.weight_npu)
        self.argmax = None
        if "argmax" in flags:
            vocab = model.config.vocab_size
            self.argmax = q2.vocab_max_tiles(vocab), q2.vocab_select(vocab)
        self.torch_npu_version = torch_npu.__version__
        torch.npu.synchronize()

    def switch_layers(self, attention, rotary):
        for layer, module in zip(self.layers, attention, strict=True):
            layer.self_attn = module
        self.model.model.rotary_emb = rotary

    def case(self, ids, eos):
        torch, q2 = self.torch, self.q2
        device_prefill = None
        if self.prefill_decoder is not None:
            device_prefill = q2.DevicePrefill(self.prefill_decoder, ids.numel() - 1, self.steps)
        torch.npu.synchronize()

        def execute():
            prefix_timing = {}

            def prepare():
                if device_prefill is not None:
                    cache = device_prefill.cache
                    device_prefill.cache = q2.NpuDecodeCache(
                        None, len(self.layers), device_prefill.kv_heads, device_prefill.dim, self.steps,
                        device_prefix_length=device_prefill.length, min_capacity=cache.capacity,
                    )
                self.switch_layers(self.prefill_attn, self.prefill_rope)
                start = perf_counter()
                try:
                    cache = device_prefill(ids) if device_prefill else prefill(
                        self.cpu_model if self.cpu_model is not None else self.model, ids,
                    )
                    if self.cpu_model is None:
                        torch.npu.synchronize()
                finally:
                    self.switch_layers(self.decode_attn, self.decode_rope)
                now = perf_counter()
                prefix_timing["prefix_compute_ms"] = (now - start) * 1000
                if self.attention and device_prefill is None:
                    cache = q2.NpuDecodeCache(
                        cache, len(self.layers), self.model.config.num_key_value_heads,
                        self.layers[0].self_attn.head_dim, self.steps,
                    )
                    torch.npu.synchronize()
                    prefix_timing["kv_upload_ms"] = (perf_counter() - now) * 1000
                return cache

            def decode(cache):
                times = []
                generated, _ = q2.decode(
                    self.model, ids[:, -1:], cache, self.steps, eos, False, times,
                    device_decoder=self.decoder, device_argmax=self.argmax,
                )
                return generated, times

            return measure(prepare, decode) | prefix_timing

        return execute


def benchmark(args):
    import torch
    from transformers import AutoTokenizer, __version__ as transformers_version

    if args.cases is None:
        short_ablations = {"swiglu", "swiglu-argmax", "residual", "residual-argmax", "embedding", "rmsnorm"}
        args.cases = ["short"] if args.backend in short_ablations else ["short", "long"]
    flags = MODES[args.backend]
    cpu_only = args.backend in {"cpu", "cpu-sdpa"}
    attention = "sdpa" if "sdpa" in flags else "eager"
    records = Records(args.output)
    records.add("metadata", model="qwen25", backend=args.backend, revision=REVISION,
                attention=attention, cpu_threads=2, interop_threads=1, flags=flags, **board())
    with torch.inference_mode():
        start = perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(args.weights, local_files_only=True)
        model = load_model(args.weights, attention)
        eos_ids = model.generation_config.eos_token_id
        eos = set(eos_ids if isinstance(eos_ids, list) else [eos_ids])
        loaded = perf_counter()
        setup = {"model_load_s": loaded - start, "eos": sorted(eos),
                 "torch": torch.__version__, "transformers": transformers_version}
        engine = None
        if not cpu_only:
            engine = TileLangRequests(model, flags, args.steps)
            if "gemm" not in flags:
                start = perf_counter()
                engine.cpu_model = load_model(args.weights, attention)
                setup["cpu_prefix_model_load_s"] = perf_counter() - start
            setup["prepare_s"] = perf_counter() - loaded - setup.get("cpu_prefix_model_load_s", 0)
            setup["torch_npu"] = engine.torch_npu_version
        records.add("setup", **setup)
        for label in args.cases:
            prompt = PROMPT if label == "short" else BACKGROUND * 27 + PROMPT
            ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], add_generation_prompt=True, return_tensors="pt",
            )
            case = f"q25-{label}"
            records.add("input", case=case, input_ids=ids[0].tolist(), prompt=prompt,
                        prefix_tokens=ids.numel() - 1)
            start = perf_counter()
            if engine:
                request = engine.case(ids, eos)
            else:
                def request():
                    return measure(
                        lambda: prefill(model, ids),
                        lambda cache: cpu_decode(model, ids[:, -1:], cache, args.steps, eos),
                    )
            records.add("case_setup", case=case, elapsed_s=perf_counter() - start)
            for rep in range(-1, args.repeats):
                row = request()
                save_request(records, rep, case, args.backend, args.steps, eos, row)
                print(case, rep + 1, f'TTFT {row["ttft_ms"]:.1f} ms', flush=True)
            records.add("board", case=case, **board())


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=[*MODES, "ablations"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, default=QWEN25 / "weights")
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--cases", nargs="+", choices=["short", "long"], default=None)
    args = parser.parse_args()
    if args.repeats is None:
        args.repeats = 3 if args.backend == "cpu-sdpa" else 5
    if args.repeats < 1 or args.steps < 1:
        parser.error("Need at least one repetition and one output token")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if args.backend != "ablations":
        benchmark(args)
        return

    import gc
    import traceback

    args.output.mkdir(parents=True, exist_ok=True)
    failures = []
    for backend in MODES:
        if backend in {"cpu", "device"}:
            continue
        output = args.output / f"qwen25-{backend}.jsonl"
        if output.exists():
            continue
        config = argparse.Namespace(**(vars(args) | {
            "backend": backend, "output": output, "repeats": 3,
        }))
        print(f"START {backend}", flush=True)
        try:
            benchmark(config)
        except Exception:
            traceback.print_exc()
            failures.append(backend)
        gc.collect()
        if hasattr(torch, "npu") and torch.npu.is_initialized():
            torch.npu.empty_cache()
        print(f"END {backend}", flush=True)
    if failures:
        raise SystemExit("Failed Qwen2.5 configurations: " + ", ".join(failures))


if __name__ == "__main__":
    main()
