"""Replay the exact lowerings from the on-device benchmarks and time UB selection alone."""

import argparse
import json
from pathlib import Path
import random
from time import perf_counter_ns

from common import Records, board


def operand_bytes(op, args):
    """A single mandatory UB operand in each of these fixed kernel implementations."""
    if op == "bias_gelu":
        return 4 * args[-1]  # raw
    if op == "batch_norm":
        width = args[3] if len(args) == 4 else args[0]
        return 4 * args[2] * width  # x
    if op == "patches":
        positions = args[4] if len(args) == 5 else args[2] ** 2
        return 2 * positions * args[1]  # patch
    if op == "global_mean":
        return 4 * (args[0] if args else 512)  # acc
    if op == "vocab_select":
        return 32 * args[2]  # records
    if op == "zero_delta_cache":
        return 4 * (args[2] // args[3]) * args[2]  # zero
    if op in ("delta_recurrence", "delta_recurrence_block"):
        return 4 * args[1] * args[-1]  # data
    raise ValueError(f"Missing operand bound for {op}")


def groups(root):
    """Keep kernels which needed retries, plus a first-choice control at 40960 bytes."""
    result = {
        "bert-5120": [],
        "rn-40960-first": [],
        "rn-40960": [],
        "rn-1792": [],
        "25-12608": [],
        "35-14400": [],
    }
    for name, budgets in (
        ("bert-time", [5120]),
        ("rn-wide-time", [40960, 1792]),
        ("25-vocab", [12608]),
        ("35-decoder", [14400]),
    ):
        model = name.split("-")[0]
        with (root / (name + ".jsonl")).open() as f:
            rows = map(json.loads, f)
            meta = next(rows)
            assert meta["kind"] == "run"
            for row in rows:
                if row["kind"] not in ("kernel", "tile"):
                    continue
                if model in ("bert", "rn"):
                    budget = row["budget"]
                    if budget not in budgets or row["policy"] != f"inplace@{budget}":
                        continue
                    op, args = row["factory"], row["selected"]
                else:
                    (budget,) = budgets
                    if row["backend"] != f"budget-{budget}":
                        continue
                    if model == "25":
                        vocab = row["rejected"][0][0][0]
                        op, args = "vocab_select", [vocab, 1, row["rows"]]
                    else:
                        op, args = row["factory"], row["args"]
                group = f"{model}-{budget}"
                rejected = row["rejected"]
                if not rejected:
                    if group != "rn-40960" or op != "batch_norm":
                        continue
                    group += "-first"
                assert all(
                    peak > budget and peak >= live >= operand_bytes(op, trial)
                    for trial, peak, live in rejected
                )
                assert 0 < operand_bytes(op, args) <= row["peak"] <= budget
                result[group].append(
                    dict(
                        op=op,
                        args=args,
                        budget=budget,
                        rejected=rejected,
                        peak=row["peak"],
                        source_sha256=row["source_sha256"],
                    )
                )
            assert row["kind"] == "end", name
    assert all(result.values())
    return result


def replay(factories, group, policy):
    from tilelang.engine.ascend_ub import select_ub_tile

    times, sources, tries = [], [], []
    config = {"tl.ascend_ub_strategy": "inplace"}
    for record in group:
        op, budget = record["op"], record["budget"]
        factory = factories[op]
        failures = [] if policy == "known" else record["rejected"]
        candidates = [tuple(x) for x, _, _ in failures] + [tuple(record["args"])]
        start = perf_counter_ns()
        if policy == "screened":
            # No planner diagnostics or successful tile metadata are passed to this filter.
            candidates = [x for x in candidates if operand_bytes(op, x) <= budget]
        plan = select_ub_tile(factory, candidates, budget=budget, pass_configs=config)
        times.append(perf_counter_ns() - start)
        assert plan.args == tuple(record["args"]) and plan.peak == record["peak"]
        assert plan.source_sha256 == record["source_sha256"]
        assert plan.rejected == tuple(
            (tuple(x), span, live) for x, span, live in failures if tuple(x) in candidates
        )
        sources.append(plan.source_sha256)
        tries.append(1 + len(plan.rejected))
        del plan
    return dict(ns=times, ms=sum(times) * 1e-6, sources=sources, attempts=tries)


def main():
    from qwen2_5.decode_ops import vocab_select
    from qwen3_5.tilelang_backend.device_ops import (
        delta_recurrence,
        delta_recurrence_block,
        zero_delta_cache,
    )
    from ub_transfer.conv_ops import batch_norm, global_mean, patches
    from ub_transfer.ops import bias_gelu

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Write next to the four timed inputs")
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--seed", type=int, default=310)
    args = parser.parse_args()
    if not __debug__ or args.repeats <= 0 or args.warmups < 0:
        parser.error("Enable assertions, use positive repeats and nonnegative warmups")
    factories = {
        op.__name__: op
        for op in (
            bias_gelu,
            batch_norm,
            patches,
            global_mean,
            vocab_select,
            zero_delta_cache,
            delta_recurrence,
            delta_recurrence_block,
        )
    }
    jobs = groups(args.output.parent)
    records = Records(args.output)
    records.add(
        "run",
        experiment="selection",
        groups=jobs,
        repeats=args.repeats,
        warmups=args.warmups,
        seed=args.seed,
        **board(),
    )
    rng = random.Random(args.seed)
    for repeat in range(1 - args.warmups, args.repeats + 1):
        cases = list(jobs)
        rng.shuffle(cases)
        for case in cases:
            order = ["known", "ordered", "screened"]
            rng.shuffle(order)
            for policy in order:
                data = replay(factories, jobs[case], policy)
                records.add(
                    "warmup" if repeat <= 0 else "request",
                    case=case,
                    policy=policy,
                    repeat=repeat,
                    **data,
                )
        print("selection", repeat, flush=True)
    records.add("end", **board())


if __name__ == "__main__":
    main()
