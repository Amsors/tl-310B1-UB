"""Select and benchmark M300 UB tiles with the same arithmetic at each fixed width."""

import argparse
from hashlib import sha256
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import tilelang
from tilelang.engine.ascend_ub import select_ub_tile
import torch

from bench_instances import copy_libraries
import bench_quant_loop as quant
from bench_ub import CASES, init_bytes, sample
from bench_ub_split import DMA, SPLIT, as_bytes
from common import Records, board
from scan_ub import EXAMPLES, load_example
from stress_ub import BUDGET

FUSED = load_example(EXAMPLES["quant_norm"][0])
VECTOR = "tl.ascend_ub_vector_broadcast"
SHAPES = (
    "qwen",
    "16x1024",
    "16x1920",
    "16x2048",
    "128x1024",
    "128x1792",
    "128x1920",
    "128x2048",
    "128x4096",
    "128x8192",
)
ROW_SHAPES = ("32x1024", "64x512", "128x512", "128x1024", "128x2048", "128x4096")
DELTA = CASES["delta_output_sync"]


@tilelang.jit(out_idx=[], pass_configs=FUSED.pass_configs)
def fused(m: int, n: int, width: int):
    """Same aligned example and M300 sub-block mapping as the fixed-tile comparison."""
    assert m % 16 == 0 and n % width == 0 and width % 64 == 0
    prim = FUSED._kernel_impl.__wrapped__(m, n, m, n, 16, width, 1e-6, "float16")
    return quant.single_vector(prim)


@tilelang.jit(out_idx=[], pass_configs=FUSED.pass_configs)
def batched(m: int, n: int, width: int, rows: int):
    """Vary the number of independent records and keep the reduction order."""
    assert rows in (16, 32, 64, 128) and m % rows == 0 and n % width == 0
    prim = FUSED._kernel_impl.__wrapped__(m, n, m, n, rows, width, 1e-6, "float16")
    return quant.single_vector(prim)


def policies(case: str, axis: str = "columns", broadcast: bool = False):
    """Fixed arms isolate placement. Wider arms re-run the same ordered search."""
    cfg = {"tl.ascend_auto_sync": True, "tl.ascend_ub_strategy": "compact"}
    if case == "qwen":
        for name, opts in (("base", {}), ("split", {SPLIT: True})):
            choice = select_ub_tile(
                DELTA.factory, [DELTA.args], budget=BUDGET, pass_configs={**cfg, **opts}
            )
            yield name, choice, None
        return

    m, n = map(int, case.split("x"))
    if axis == "columns":
        candidates = [(m, n, w) for w in range(1024, 63, -64) if n % w == 0]
        factory, suffix = fused, "_wide"
    else:
        width = 256 if n == 512 else 512
        # Each of the two vector sub-blocks handles either 8192 or 4096 elements.
        candidates = [(m, n, width, 2 * count // width) for count in (8192, 4096)]
        factory, suffix = batched, "_rows"
    cfg["tl.ascend_ub_loop_reuse"] = True

    def choose(args, **extra):
        return select_ub_tile(factory, args, budget=BUDGET, pass_configs={**cfg, **extra})

    base = choose(candidates)
    fixed = base.args[2]
    yield "base", base, fixed
    dma = {SPLIT: True, DMA: True}
    variants = [("split", {SPLIT: True}), ("dma", dma)]
    if broadcast:
        variants = [("dma", dma), ("vector", {VECTOR: True}), ("vector_dma", {**dma, VECTOR: True})]
    for name, enabled in variants:
        wide = choose(candidates, **enabled)
        if wide.args == base.args:
            yield name, wide, fixed
        else:
            assert wide.args[-1] > base.args[-1]
            yield name, choose([base.args], **enabled), fixed
            yield name + suffix, wide, wide.args[2]


def build(records, case, axis, broadcast):
    compiled = {}
    for name, choice, width in policies(case, axis, broadcast):
        start = perf_counter_ns()
        kernel = choice.compile()
        ms = (perf_counter_ns() - start) / 1e6
        source = kernel.get_kernel_source()
        assert init_bytes(source) == choice.peak <= BUDGET
        assert not kernel.adapter.result_idx and not kernel.adapter.workspace_idx
        assert not kernel.adapter.auto_gm_idx
        assert (name in ("base", "vector")) == ("_ubv1" not in source)
        if case != "qwen":
            assert ("in0_ub_ubv1" in source) == ("dma" in name)
        paired = {}
        if name.startswith("vector"):
            control = "base" if name == "vector" else name.removeprefix("vector_")
            original = compiled[control][0].get_kernel_source()
            assert original.count("tl::ascend::Broadcast<float, 2, 0, false>") == 2
            assert original.count("tl::ascend::Broadcast<float, 2, 1, false>") == 1
            assert source.count("tl::ascend::M300VectorBroadcast<") == 3
            restored = source.replace("M300VectorBroadcast", "Broadcast")
            assert restored == original
            paired["restored_sha256"] = sha256(restored.encode()).hexdigest()
        else:
            assert "M300VectorBroadcast" not in source
        records.add(
            "kernel",
            case=case,
            policy=name,
            width=width,
            args=choice.args,
            peak=choice.peak,
            live=choice.live,
            rejected=choice.rejected,
            jit_ms=ms,
            source_sha256=choice.source_sha256,
            binary_sha256=sha256(Path(kernel.adapter.lib._name).read_bytes()).hexdigest(),
            barriers=source.count("PipeBarrier<"),
            events=source.count("SetFlag<"),
            **paired,
        )
        compiled[name] = (kernel, width)
        print(case, name, width, choice.peak, "B", round(ms), "ms JIT", flush=True)
    return compiled


def tensors(case: str, seed: int):
    if case == "qwen":
        ref = sample(DELTA, seed)
        return ref.inputs, ref.outputs, ref.tolerance
    host = quant.inputs(*map(int, case.split("x")), seed)
    return host, FUSED.golden_add_rms_norm_dynamic_quant(*host), None


def inputs_outputs(host, ref):
    # Generate and poison on CPU: all device arithmetic in this experiment
    # belongs to a measured TileLang kernel.
    return [x.npu() for x in host] + [
        torch.full_like(x, torch.nan if x.is_floating_point() else -128).npu() for x in ref
    ]


def check_outputs(case, host, ref, result, tolerance):
    if case == "qwen":
        torch.testing.assert_close(result[0], ref[0], rtol=tolerance, atol=tolerance)
        return {"max_error": (result[0].float() - ref[0].float()).abs().max().item()}
    assert not (result[0] == -128).any()
    return quant.compare(host, ref, result)


def validate(records, case, kernels, trials):
    # All independently loaded copies run on the timing seed. Later seeds
    # rotate through copies. Equal-width variants must match byte for byte.
    summary = dict(
        changed=0,
        scale_changed=0,
        max_int=0,
        max_scale=0.0,
        max_cpu_scale=0.0,
        max_cpu_int=0,
        cpu_changed={},
        max_cpu_error=0.0,
    )
    digests = {name: sha256() for name in kernels}
    timed = {}
    for seed in range(trials):
        host, ref, tolerance = tensors(case, seed)
        device = inputs_outputs(host, ref)
        gold = {}
        for name, (copies, width) in kernels.items():
            for index in range(3) if seed == 0 else [seed % 3]:
                # A fresh, poisoned output distinguishes skipped stores from
                # the previous variant leaving the expected answer in memory.
                out = inputs_outputs([], ref)
                copies[index](*device[: len(host)], *out)
                result = [x.cpu() for x in out]
                bits = as_bytes(result)
                if width in gold:
                    assert bits == gold[width][0], (case, seed, name, index)
                else:
                    metrics = check_outputs(case, host, ref, result, tolerance)
                    key = str(width)
                    summary["cpu_changed"][key] = summary["cpu_changed"].get(key, 0) + metrics.get(
                        "changed", 0
                    )
                    summary["max_cpu_error"] = max(
                        summary["max_cpu_error"], metrics.get("max_error", 0)
                    )
                    summary["max_cpu_scale"] = max(
                        summary["max_cpu_scale"], metrics.get("max_scale_error", 0)
                    )
                    summary["max_cpu_int"] = max(
                        summary["max_cpu_int"], metrics.get("max_int_error", 0)
                    )
                    gold[width] = bits, result
            if seed == 0:
                timed[name] = sha256(bits).hexdigest()
            digests[name].update(bits)
        if len(gold) == 2:
            (_, base), (_, wide) = gold.values()
            torch.testing.assert_close(base[1], wide[1], rtol=0, atol=0)
            diff = (base[0].int() - wide[0].int()).abs()
            summary["changed"] += diff.count_nonzero().item()
            summary["scale_changed"] += (base[2] != wide[2]).count_nonzero().item()
            summary["max_int"] = max(summary["max_int"], diff.max().item())
            summary["max_scale"] = max(summary["max_scale"], (base[2] - wide[2]).abs().max().item())
            assert summary["max_int"] <= 1
        else:
            assert len(gold) == 1
        if seed == 0:
            args = device
    records.add(
        "validation",
        case=case,
        seeds=trials,
        same_width_bitwise=True,
        **summary,
        digest={k: v.hexdigest() for k, v in digests.items()},
    )
    return args, len(ref), timed


def measure(records, case, kernels, rng, opts):
    device, count, digests = validate(records, case, kernels, opts.trials)
    order = [(name, index) for name in kernels for index in range(3)]
    for rep in range(-opts.warmup, opts.repeats):
        rng.shuffle(order)
        values = []
        for name, index in order:
            kernel = kernels[name][0][index]
            torch.npu.synchronize()
            t0 = perf_counter_ns()
            for _ in range(opts.batch):
                kernel(*device)
            torch.npu.synchronize()
            elapsed_ns = perf_counter_ns() - t0
            values.append((name, index, elapsed_ns))
            bits = as_bytes([x.cpu() for x in device[-count:]])
            assert sha256(bits).hexdigest() == digests[name], (case, name, rep)
        records.add("batch", case=case, repeat=rep, times_ns=values)
    print("Checked and timed", case, flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--axis", choices=("columns", "rows"), default="columns")
    parser.add_argument(
        "--broadcast", action="store_true", help="Cross UB splitting with vector broadcast"
    )
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--seed", type=int, default=3103)
    parser.add_argument(
        "--prepare", action="store_true", help="Compile only and populate the cache"
    )
    parser.add_argument("--trials", type=int, default=11)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=31)
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()
    if min(args.trials, args.warmup, args.repeats, args.batch) <= 0 or not __debug__:
        parser.error("Use positive counts and keep assertions enabled")
    choices = SHAPES if args.axis == "columns" else ROW_SHAPES
    if args.broadcast:
        choices = tuple(c for c in choices if c != "qwen")
    if args.cases is None:
        args.cases = choices
    if not set(args.cases) <= set(choices):
        parser.error(f"Choose from {choices} for {args.axis}")
    if len(set(args.cases)) != len(args.cases):
        parser.error("Choose each case only once")
    rng = random.Random(args.seed)
    cases = list(args.cases)
    rng.shuffle(cases)
    records = Records(args.output)
    records.add(
        "run",
        axis=args.axis,
        broadcast=args.broadcast,
        prepare=args.prepare,
        cases=cases,
        batch=args.batch,
        seed=args.seed,
        warmup=args.warmup,
        repeats=args.repeats,
        trials=args.trials,
        budget=BUDGET,
        library_sha256=sha256(Path(tilelang._LIB_PATH).read_bytes()).hexdigest(),
        **board(),
    )
    programs = {case: build(records, case, args.axis, args.broadcast) for case in cases}
    if not args.prepare:
        with TemporaryDirectory(dir=args.output.parent) as tmp:
            loaded = {case: {} for case in cases}
            targets = [(case, name) for case in cases for name in programs[case]]
            rng.shuffle(targets)
            for ordinal, (case, name) in enumerate(targets):
                kernel, width = programs[case][name]
                copies = copy_libraries(kernel, Path(tmp), ordinal, records)
                loaded[case][name] = copies, width
            for case in cases:
                ordered = {name: loaded[case][name] for name in programs[case]}
                measure(records, case, ordered, rng, args)
    records.add("end", **board())


if __name__ == "__main__":
    main()
