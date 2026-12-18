"""Interleave final argmax tiles on one Qwen2.5 decoder and identical prompts."""

import argparse
from pathlib import Path
import random
import sys
from time import perf_counter_ns

import torch
from transformers import AutoTokenizer

from bench_qwen25 import (
    BACKGROUND,
    PROMPT,
    REVISION,
    TileLangRequests,
    cpu_decode,
    load_model,
    prefill,
)
from common import QWEN25, ROOT, Records, board, save_request
from inspect_ub import inspect_kernel

sys.path.insert(0, str(ROOT / "models"))
from qwen_common.ub_tiling import plan_vocabulary  # noqa: E402

FLAGS = ("attention", "gemm", "swiglu", "device_prefill", "residual", "embedding", "argmax")
PROMPTS = {
    "short": PROMPT,
    "chinese": "请只用一个短句回答，中国的首都是哪里？",
    "long": BACKGROUND * 27 + PROMPT,
}


def measure_selection(records, selectors, n, rng):
    case = torch.zeros(n, 8, dtype=torch.float32)
    case[:, 0] = torch.linspace(-100, -1, n)
    case[:, 1] = torch.arange(n) * 128 + 127
    data = case.npu()
    count = 32
    names = list(selectors)
    for i in range(-3, 31):
        rng.shuffle(names)
        for name in names:
            kernel = selectors[name]
            torch.npu.synchronize()
            start = perf_counter_ns()
            for _ in range(count):
                result = kernel(data)
            torch.npu.synchronize()
            microseconds = (perf_counter_ns() - start) / (1000 * count)
            assert result.cpu()[0].item() == n * 128 - 1
            if i >= 0:
                records.add("selector", repeat=i + 1, backend=name, count=count, us=microseconds)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, default=QWEN25 / "weights")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=21)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--budgets", nargs="+", type=int, default=[19040, 12608, 8192])
    parser.add_argument("--seed", type=int, default=310)
    args = parser.parse_args()
    if min(args.steps, args.warmups) < 1 or args.repeats < 0:
        parser.error("Expected positive steps and warmups and nonnegative repeats")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    records = Records(args.output)
    records.add(
        "run",
        revision=REVISION,
        flags=FLAGS,
        repeats=args.repeats,
        warmups=args.warmups,
        seed=args.seed,
        steps=args.steps,
        **board(),
    )
    rng = random.Random(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.weights, local_files_only=True)
    model = load_model(args.weights, "eager")
    eos_ids = model.generation_config.eos_token_id
    eos = set(eos_ids if isinstance(eos_ids, list) else [eos_ids])
    vocab = model.config.vocab_size
    inputs = {}
    for case, text in PROMPTS.items():
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            add_generation_prompt=True,
            return_tensors="pt",
        )
        ref, _ = cpu_decode(model, ids[:, -1:], prefill(model, ids), args.steps, eos)
        inputs[case] = ids
        records.add("reference", case=case, prompt=text, input_ids=ids[0].tolist(), cpu=ref)
        print(case, "CPU", ids.numel(), ref, flush=True)
    engine = TileLangRequests(model, FLAGS, args.steps)
    first, plain = engine.argmax
    selectors = {"plain": plain}
    records.add(
        "kernel", backend="plain", rows=vocab // 128, **inspect_kernel(plain.get_kernel_source())
    )
    for budget in args.budgets:
        plan = plan_vocabulary(engine.q2.vocab_select, vocab, budget)
        name = f"budget-{budget}"
        selectors[name] = plan.compile()
        records.add(
            "kernel",
            backend=name,
            budget=budget,
            rows=plan.args[-1],
            rejected=plan.rejected,
            **inspect_kernel(selectors[name].get_kernel_source()),
        )
    measure_selection(records, selectors, vocab // 128, rng)
    requests = {case: engine.case(ids, eos) for case, ids in inputs.items()}
    baseline = {}
    for rep in range(-args.warmups, args.repeats):
        cases = list(requests)
        rng.shuffle(cases)
        for case in cases:
            order = list(selectors)
            rng.shuffle(order)
            for name in order:
                engine.argmax = first, selectors[name]
                row = requests[case]()
                actual = row["generated_ids"]
                if actual != baseline.setdefault(case, actual):
                    raise ArithmeticError(f"Changed token stream for {case}/{name}/{rep}")
                save_request(records, rep, case, name, args.steps, eos, row)
                print(rep + 1, case, name, round(row["total_ms"], 2), actual, flush=True)
    records.add("end", **board())


if __name__ == "__main__":
    main()
