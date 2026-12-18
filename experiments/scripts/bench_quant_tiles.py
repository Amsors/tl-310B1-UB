"""Test whether a larger feasible add + RMSNorm + INT8 tile saves request time on M300."""

import argparse
from hashlib import sha256
import random
from time import perf_counter_ns

import torch

from bench_quant_loop import build, compare, inputs, single_vector
from common import Records, board
from scan_ub import EXAMPLES, capture_input, example, load_example, plan
from stress_ub import BUDGET

# 4096 has no aligned divisor between 512 and 1024. It is a no-change control.
CASES = ((16, 1792), (128, 3584), (128, 4096), (128, 7168))
POLICIES = ("compact", "auto", "loop", "loop-wide")


def kernels(records, m, n):
    """For fixed 16 rows, try the largest aligned divisor first."""
    candidates = [k for k in range(1024, 63, -64) if n % k == 0]
    artifacts = {}
    compiled = {}
    selected = {}
    for policy in POLICIES:
        strategy = "loop" if policy == "loop-wide" else policy
        # Give both baselines the full search. The separate fixed-width
        # loop control isolates the relocation from the change in tile size.
        choices = [selected["compact"][0]] if policy == "loop" else candidates
        rejected = []
        for tile in choices:
            if tile not in artifacts:
                prim, config = example("quant_norm", (m, n, m, n, 16, tile, 1e-6, "float16"))
                prim = single_vector(prim)
                before, _ = capture_input(prim, config)
                artifacts[tile] = prim, config, before
            prim, config, before = artifacts[tile]
            stats = plan(before, config, strategy)
            if stats["status"] in ("capacity", "fragmented", "rejected"):
                rejected.append(dict(tile=tile, **stats))
                continue
            if stats["status"] != "fits":
                raise RuntimeError(f"Cannot use {strategy} at {m}x{n}/{tile}: {stats}")
            key = (strategy, tile)
            if key not in compiled:
                compiled[key] = build(prim, config, strategy, stats)
            kernel = compiled[key]
            stats["source_sha256"] = sha256(kernel.get_kernel_source().encode()).hexdigest()
            selected[policy] = tile, kernel
            records.add(
                "kernel",
                case=f"{m}x{n}",
                policy=policy,
                tile=tile,
                rejected=rejected,
                iterations=n // tile,
                **stats,
            )
            print(m, n, policy, tile, stats["peak"], flush=True)
            break
        else:
            raise ValueError(f"No feasible tile for {m}x{n}/{policy}")
    return selected


def validate_widths(records, golden, variants, m, n, trials):
    """Change only the reduction width. Keep FP16 sums, INT8 values and scales separate."""
    for seed in range(trials):
        host = inputs(m, n, seed)
        reference = golden(*host)
        device = [t.npu() for t in host]
        fixed, wide = (
            tuple(t.cpu() for t in variants[name][1](*device)) for name in ("loop", "loop-wide")
        )
        left, right = compare(host, reference, fixed), compare(host, reference, wide)
        delta = (fixed[0].int() - wide[0].int()).abs()
        scales = (fixed[2] - wide[2]).abs()
        assert torch.equal(fixed[1], wide[1]) and delta.max().item() <= 1
        if variants["loop"][0] == variants["loop-wide"][0]:
            assert left == right
        records.add(
            "pair",
            case=f"{m}x{n}",
            seed=seed,
            fixed=left,
            wide=right,
            changed=delta.count_nonzero().item(),
            max_int_error=delta.max().item(),
            changed_scales=scales.count_nonzero().item(),
            max_scale_error=scales.max().item(),
        )
        if seed % 25 == 0:
            print(
                m,
                n,
                "paired seed",
                seed,
                "INT8 differences",
                delta.count_nonzero().item(),
                flush=True,
            )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--seed", type=int, default=310)
    parser.add_argument(
        "--order-seed", type=int, help="Change policy order without changing inputs"
    )
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=31)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument(
        "--pairs", type=int, default=0, help="Extra untimed comparisons of both widths"
    )
    args = parser.parse_args()
    if min(args.warmups, args.repeats, args.pairs) < 0 or args.batch <= 0:
        parser.error("Expected nonnegative trial counts and positive batch")
    order_seed = args.seed if args.order_seed is None else args.order_seed
    records = Records(args.output)
    records.add(
        "run",
        experiment="quant_tiles",
        policies=POLICIES,
        shapes=CASES,
        budget=BUDGET,
        repeats=args.repeats,
        warmups=args.warmups,
        batch=args.batch,
        pairs=args.pairs,
        seed=args.seed,
        order_seed=order_seed,
        **board(),
    )
    golden = load_example(EXAMPLES["quant_norm"][0]).golden_add_rms_norm_dynamic_quant
    rng = random.Random(order_seed)
    selected = {(m, n): kernels(records, m, n) for m, n in CASES}
    for m, n in CASES:
        name = f"{m}x{n}"
        variants = selected[m, n]
        host = inputs(m, n, args.seed)
        reference = golden(*host)
        device = [t.npu() for t in host]
        hashes, baseline = {}, {}
        for policy, (tile, kernel) in variants.items():
            result = tuple(t.cpu() for t in kernel(*device))
            metrics = compare(host, reference, result)
            if hashes.setdefault(tile, metrics["sha256"]) != metrics["sha256"]:
                raise ArithmeticError(f"Different outputs at fixed tile {tile}")
            baseline[policy] = result
            records.add("check", case=name, policy=policy, **metrics)
        for rep in range(-args.warmups, args.repeats):
            order = list(variants)
            rng.shuffle(order)
            for policy in order:
                _, kernel = variants[policy]
                torch.npu.synchronize()
                start = perf_counter_ns()
                for _ in range(args.batch):
                    actual = kernel(*device)
                torch.npu.synchronize()
                elapsed = (perf_counter_ns() - start) * 1e-6 / args.batch
                for out, expected in zip(actual, baseline[policy], strict=True):
                    if not torch.equal(out.cpu(), expected):
                        raise ArithmeticError(f"Unstable output {name}/{policy}/{rep}")
                records.add(
                    "request" if rep >= 0 else "warmup",
                    repeat=rep + 1,
                    case=name,
                    policy=policy,
                    ms=elapsed,
                )
        validate_widths(records, golden, variants, m, n, args.pairs)
    records.add("end", **board())


if __name__ == "__main__":
    main()
