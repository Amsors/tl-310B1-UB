"""Interleave Qwen3.5 requests with manual and automatically selected UB tiles."""

import argparse
from hashlib import sha256
from pathlib import Path
import random
import sys

import torch
import torch_npu  # noqa: F401

from bench_qwen35 import EOS, REVISION, input_ids, load_cpu
from common import QWEN35, ROOT, Records, board, measure, save_request

sys.path.insert(0, str(ROOT / "models/qwen3_5/tilelang_backend"))
from device_decoder import DeviceDecoder  # noqa: E402

CAPACITY = 512
BLOCK = 8


def request(device, ids, steps, *, check=False):
    def prepare():
        cache = device.new_cache()
        device.append(ids[:, :-1], cache, delta_block_steps=BLOCK)
        return cache

    def decode(cache):
        tokens, scores, times = device.generate(ids[:, -1:], cache, steps, EOS, check)
        assert cache.position == len(tokens) + ids.numel() - 1
        if check:
            full = torch.stack(scores)
            assert torch.isfinite(full).all()
            output["logits_sha256"] = sha256(full.numpy().tobytes()).hexdigest()
        return tokens, times

    output = {}
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    before = torch.npu.memory_allocated()
    output.update(measure(prepare, decode))
    output["extra_bytes"] = torch.npu.max_memory_allocated() - before
    return output


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, default=QWEN35 / "weights")
    parser.add_argument("--lengths", nargs="+", type=int, default=[20, 128])
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--budgets", nargs="+", type=int, default=[34816, 18432, 14400])
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=21)
    parser.add_argument("--seed", type=int, default=310)
    args = parser.parse_args()
    if min(args.steps, args.warmups) < 1 or args.repeats < 0:
        parser.error("Expected positive steps and warmups and nonnegative repeats")
    if min(args.lengths) <= 1 or max(args.lengths) + args.steps - 1 > CAPACITY:
        parser.error("Input and output must fit the fixed cache and include a prefix")
    if any(len(set(xs)) != len(xs) for xs in (args.budgets, args.lengths)):
        parser.error("Expected unique budgets and unique input lengths")
    records = Records(args.output)
    choices = {"manual": dict(ub_chunks=4, delta_rows=32)}
    choices.update({f"budget-{b}": dict(tile_ub_bytes=b) for b in args.budgets})
    records.add(
        "run",
        experiment="decoder",
        revision=REVISION,
        choices=choices,
        lengths=args.lengths,
        capacity=CAPACITY,
        block=BLOCK,
        steps=args.steps,
        seed=args.seed,
        repeats=args.repeats,
        warmups=args.warmups,
        **board(),
    )
    model, _, _ = load_cpu(args.weights)
    rng = random.Random(args.seed)
    # Each decoder owns a resident copy of the same checkpoint. Exclude all
    # weight transfers and specializations, including the shorter last block.
    engines = {}
    for name, options in choices.items():
        engines[name] = DeviceDecoder(model, CAPACITY, **options)
        print(name, "resident", torch.npu.memory_allocated(), flush=True)
    del model
    inputs = {str(n): torch.tensor([input_ids(n)]) for n in args.lengths}
    expected = {}
    for case, ids in inputs.items():
        for name, device in engines.items():
            row = request(device, ids, args.steps, check=True)
            key = row["generated_ids"], row["logits_sha256"]
            if key != expected.setdefault(case, key):
                raise ArithmeticError(f"Different device scores on {case}/{name}")
            records.add(
                "check",
                case=case,
                backend=name,
                input_ids=ids[0].tolist(),
                generated_ids=key[0],
                logits_sha256=key[1],
            )
    for name, device in engines.items():
        if device.tiling is not None:
            for (factory, _), plan in device.tiling.plans.items():
                records.add(
                    "tile",
                    backend=name,
                    factory=factory.__name__,
                    args=plan.args,
                    peak=plan.peak,
                    live=plan.live,
                    rejected=plan.rejected,
                    source_sha256=plan.source_sha256,
                )
    for rep in range(-args.warmups, args.repeats):
        order = list(inputs)
        rng.shuffle(order)
        for case in order:
            backends = list(engines)
            rng.shuffle(backends)
            for name in backends:
                row = request(engines[name], inputs[case], args.steps)
                if row["generated_ids"] != expected[case][0]:
                    raise ArithmeticError(f"Unstable output on {case}/{name}/{rep}")
                save_request(records, rep, case, name, args.steps, EOS, row)
                print(rep + 1, case, name, round(row["total_ms"], 2), flush=True)
    records.add("end", **board())


if __name__ == "__main__":
    main()
