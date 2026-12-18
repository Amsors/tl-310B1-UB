"""Compare two compile settings for the original delta_output inside the same Qwen3.5 decoder."""

import argparse
from hashlib import sha256
import os
from pathlib import Path
from unittest.mock import patch

import tilelang
from tilelang.engine.ascend_ub import select_ub_tile
import torch

from check_qwen35 import CASES, EOS, cpu_reference, encode_prompt, load_cpu, tensor_digest
from common import QWEN35, Records, board
import device_decoder as decoder
from stress_ub import BUDGET


def file_digest(path: Path):
    h = sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def state(cache):
    """Exclude unused KV capacity, which is not initialized by the model."""
    values = {}
    for key in ("history", "recurrent", "keys", "values"):
        tensor = getattr(cache, key).cpu()
        if key in ("keys", "values"):
            tensor = tensor[:, : cache.position]
        assert torch.isfinite(tensor).all()
        values[key] = tensor_digest([tensor])
    return dict(position=cache.position, **values)


class Output:
    def __init__(self, factory, records: Records):
        self.factory = factory
        self.records = records
        self.args = None
        self.kernels = {}
        self.active = "base"
        self.calls = 0

    def compile(self, *args):
        # The decoder supplies its own shape and epsilon. Keep split_scratch
        # at the factory's default and share one pair across matching layers.
        assert len(args) == 4
        if self.args is not None:
            assert self.args == args
            return self
        self.args = args
        for name in ("base", "split"):
            cfg = {"tl.ascend_auto_sync": True, "tl.ascend_ub_strategy": "compact"}
            if name == "split":
                cfg["tl.ascend_ub_live_range_split"] = True
            choice = select_ub_tile(self.factory, [args], budget=BUDGET, pass_configs=cfg)
            kernel = choice.compile()
            self.kernels[name] = kernel
            assert ("scratch_ubv1" in kernel.get_kernel_source()) == (name == "split")
            self.records.add(
                "kernel",
                policy=name,
                args=args,
                peak=choice.peak,
                live=choice.live,
                source_sha256=choice.source_sha256,
                binary_sha256=file_digest(Path(kernel.adapter.lib._name)),
            )
            print("delta_output", args, name, choice.peak, flush=True)
        return self

    def __call__(self, *args, **kwargs):
        self.calls += 1
        return self.kernels[self.active](*args, **kwargs)


def run(device, switch, policy, ids, budget, layers):
    switch.active = policy
    switch.calls = 0
    cache = device.new_cache()
    device.append(ids[:, :-1], cache, delta_block_steps=8)
    prefill = state(cache)
    assert cache.position == ids.numel() - 1 and switch.calls == layers * cache.position
    tokens, scores, _ = device.generate(ids[:, -1:], cache, budget, EOS, collect_logits=True)
    assert cache.position == ids.numel() + len(tokens) - 1
    assert switch.calls == layers * cache.position and all(torch.isfinite(x).all() for x in scores)
    result = dict(
        tokens=tokens,
        calls=switch.calls,
        prefill=prefill,
        final=state(cache),
        logits_sha256=tensor_digest(scores),
        logits_shape=[len(scores), scores[0].numel()],
    )
    print(policy, "calls", switch.calls, "tokens", tokens, flush=True)
    return result, scores


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, default=QWEN35 / "weights")
    args = parser.parse_args()
    if not __debug__ or os.getenv("TL_ASCEND_UB_STRATEGY"):
        parser.error("Enable assertions and unset the global UB strategy")
    weights = sorted(args.weights.glob("*.safetensors"))
    assert weights
    records = Records(args.output)
    records.add(
        "run",
        capacity=512,
        delta_rows=16,
        block=8,
        budget=BUDGET,
        hashes={p.name: file_digest(p) for p in [args.weights / "config.json", *weights]},
        library_sha256=file_digest(Path(tilelang._LIB_PATH)),
        **board(),
    )
    model, tokenizer, _ = load_cpu(args.weights)
    switch = Output(decoder.delta_output, records)
    with patch.object(decoder, "delta_output", switch.compile):
        device = decoder.DeviceDecoder(model, 512, delta_rows=16)
    layers = [layer for layer, *_ in device.layers if isinstance(layer, decoder.DeltaLayer)]
    assert layers and all(x.output_kernel is switch for x in layers)
    records.add("model", layers=len(device.layers), delta_layers=len(layers))
    for i, (name, text, budget) in enumerate(CASES):
        ids = encode_prompt(tokenizer, text)
        variants = {}
        order = ("base", "split") if i % 2 == 0 else ("split", "base")
        print(name, "input tokens", ids.numel(), flush=True)
        for policy in order:
            row, scores = run(device, switch, policy, ids, budget, len(layers))
            records.add("device", case=name, policy=policy, **row)
            variants[policy] = row
        assert variants["base"] == variants["split"], name
        cpu, aligned = cpu_reference(model, ids, row["tokens"], scores, budget)
        records.add(
            "check",
            case=name,
            planned_tokens=budget,
            prompt=text,
            input_ids=ids[0].tolist(),
            cpu_ids=cpu,
            cpu_max_abs=max(x["max_abs"] for x in aligned),
            cpu_agree=cpu == row["tokens"],
            bitwise=True,
        )
        print(name, "CPU tokens agree", cpu == row["tokens"], flush=True)
    records.add("end", **board())


if __name__ == "__main__":
    main()
