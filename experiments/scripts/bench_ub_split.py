"""Check automatic UB splitting against identical-input kernels on the M300 board."""

import argparse
from hashlib import sha256
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import tilelang
import torch
from tilelang import tvm
from tilelang.jit.adapter.libgen import resolve_compile_flags

import bench_quant_loop as quant
from bench_ub import CASES, check_offsets, init_bytes, sample
from common import ROOT, Records, board
from probe_ub_split import check_same_body, manual_copy
from scan_ub import EXAMPLES, capture_input, example, load_example, options, plan
from stress_ub import BUDGET

SPLIT = "tl.ascend_ub_live_range_split"
DMA = "tl.ascend_ub_split_dma"
ORIGINS = "tl.ascend_ub_split_origins"
RECOVERED = ((16, 1920, 960), (16, 2880, 960), (16, 4800, 960))
DMA_CASES = (
    (16, 1024, 1024),
    (16, 1088, 1088),
    (32, 512, 512),
    (32, 576, 576),
    (64, 256, 256),
    (64, 288, 288),
    (16, 2048, 1024),
    (16, 3072, 1024),
    (16, 4096, 1024),
    (16, 5120, 1024),
    (32, 1024, 512),
    (64, 512, 256),
    (16, 1792, 896),
    (16, 1920, 960),
    (32, 896, 448),
)


def undo_names(before: tvm.IRModule, after: tvm.IRModule) -> dict:
    """Erase only new allocations and rename back. Compare every instruction, in order."""
    tir = tvm.tir
    ((_, original),) = before.functions_items()
    ((_, rewritten),) = after.functions_items()
    attrs = rewritten.attrs
    names = {v.name: v for v in attrs["address_map"]}
    origins = dict(attrs.get(ORIGINS, {}))
    substitutions = {names[k]: names[v] for k, v in origins.items()}
    allocs = {}

    def collect(stmt):
        if isinstance(stmt, tir.Allocate):
            allocs[stmt.buffer_var] = stmt

    tir.stmt_functor.post_order_visit(rewritten.body, collect)
    for new, old in substitutions.items():
        a, b = allocs[new], allocs[old]
        assert a.dtype == b.dtype
        assert new.type_annotation.storage_scope == old.type_annotation.storage_scope == "shared.ub"
        for field in ("extents", "annotations", "condition"):
            tvm.ir.assert_structural_equal(getattr(a, field), getattr(b, field))
        for key in ("initial_buffer_shapes", "buffer_shapess", "logic_buffer_shapes"):
            if key in attrs and old in attrs[key]:
                tvm.ir.assert_structural_equal(attrs[key][old], attrs[key][new])
        assert int(attrs["size_map"][new]) == int(attrs["size_map"][old])

    def remove(stmt):
        return stmt.body if stmt.buffer_var in substitutions else stmt

    clean = tir.stmt_functor.ir_transform(rewritten.body, None, remove, ["tir.Allocate"])
    clean = tir.stmt_functor.substitute(clean, substitutions)
    tvm.ir.assert_structural_equal(original.body, clean)
    return origins


def check_plan(before, config: dict, strategy: str, repeats: int = 0) -> dict:
    """Use exactly the same input module and limit for both policies."""
    result = plan(before, config, strategy)
    if result["status"] in ("capacity", "fragmented"):
        return result
    assert result["status"] == "fits", result
    planner = tilelang.transform.AscendMemoryPlanning()
    times = []
    with tvm.transform.PassContext(opt_level=3, config=options(config, strategy, BUDGET)):
        after = planner(before)
        for _ in range(repeats):
            t0 = perf_counter_ns()
            after = planner(before)
            times.append((perf_counter_ns() - t0) / 1000)
    result["origins"] = undo_names(before, after)
    if times:
        result["pass_median_us"] = median(times)
    return result


def compile_checked(prim, config: dict, strategy: str, result: dict, flags=None):
    """Require agreement between the pass, the full lowering and the actual JIT source."""
    cfg = options(config, strategy, BUDGET)
    with tvm.transform.PassContext(opt_level=3, config=cfg):
        start = perf_counter_ns()
        artifact = tilelang.lower(prim, target="ascendc", platform="M300")
        result["lower_ms"] = (perf_counter_ns() - start) / 1e6
    source = artifact.kernel_source
    assert init_bytes(source) == result["peak"]
    check_offsets(source, result["buffers"])
    start = perf_counter_ns()
    result["compiler_flags"] = resolve_compile_flags("ascendc", cfg, flags)
    kernel = tilelang.compile(
        prim, out_idx=[], target="ascendc", platform="M300", pass_configs=cfg, compile_flags=flags
    )
    result["jit_ms"] = (perf_counter_ns() - start) / 1e6
    assert source == kernel.get_kernel_source(), "JIT kernel differs from fresh lowering"
    result["source_sha256"] = sha256(source.encode()).hexdigest()
    result["binary_sha256"] = sha256(Path(kernel.adapter.lib._name).read_bytes()).hexdigest()
    result["barriers"] = source.count("PipeBarrier<")
    result["events"] = source.count("SetFlag<")
    return kernel


def as_bytes(outputs) -> bytes:
    return b"".join(x.contiguous().numpy().tobytes() for x in outputs)


def quant_kernels(shape: tuple, manual_factory, records: Records) -> dict:
    """Keep the input shape, tiling, thread mapping and reduction order fixed."""
    m, n, block = shape
    args = (m, n, m, n, m, block, 1e-6, "float16")
    func, config = example("quant_norm", args)
    prim = quant.single_vector(func)
    before, _ = capture_input(prim, config)
    variants = [("original", prim, before), ("split", prim, before)]
    if shape in RECOVERED:
        manual = quant.single_vector(manual_factory(*args))
        other, _ = capture_input(manual, config)
        check_same_body(before, other)
        variants.append(("manual", manual, other))
    kernels = {}
    for name, func, mod in variants:
        cfg = {**config, SPLIT: name == "split"}
        stats = check_plan(mod, cfg, "loop", 31)
        print(shape, name, stats["status"], stats.get("peak"), stats.get("origins"), flush=True)
        if name == "original" and shape in RECOVERED:
            assert stats["status"] == "capacity" and stats["live"] > BUDGET
        else:
            assert stats["status"] == "fits"
            if shape in RECOVERED:
                assert stats["peak"] <= 194848
            kernels[name] = compile_checked(func, cfg, "loop", stats)
        records.add("kernel", shape=shape, variant=name, **stats)
    assert len(kernels) == 2
    return kernels


@torch.inference_mode()
def check_quant(shape: tuple, kernels: dict, records: Records, seeds: int) -> None:
    m, n, _ = shape
    golden = load_example(EXAMPLES["quant_norm"][0]).golden_add_rms_norm_dynamic_quant
    digest = sha256()
    worst = {}
    changed = 0
    for seed in range(seeds):
        host = quant.inputs(m, n, seed)
        ref = golden(*host)
        inputs = [x.npu() for x in host]
        previous = None
        for name, kernel in kernels.items():
            outputs = [
                torch.full_like(x, torch.nan if x.is_floating_point() else -128).npu() for x in ref
            ]
            kernel(*inputs, *outputs)
            result = [x.cpu() for x in outputs]
            assert not (result[0] == -128).any()
            bits = as_bytes(result)
            assert previous is None or bits == previous, (shape, seed, name)
            previous = bits
        # Once all output bytes agree, a single CPU comparison covers both kernels.
        metrics = quant.compare(host, ref, result)
        changed += metrics["changed"]
        for key, value in metrics.items():
            if key.startswith("max_"):
                worst[key] = max(worst.get(key, 0), value)
        digest.update(previous)
    print(shape, seeds, "bitwise identical", changed, worst, flush=True)
    records.add(
        "checks",
        shape=shape,
        seeds=seeds,
        bitwise=True,
        cpu_int8_changed=changed,
        sha256=digest.hexdigest(),
        **worst,
    )


def quantization(records: Records, seeds: int) -> None:
    source = ROOT / "tilelang-ascend" / (EXAMPLES["quant_norm"][0] + ".py")
    with TemporaryDirectory() as tmp:
        manual = manual_copy(source.read_text(), Path(tmp) / "quant_split_control.py")
        for shape in (*RECOVERED, *quant.CASES):
            kernels = quant_kernels(shape, manual, records)
            check_quant(shape, kernels, records, seeds)


def dma_quantization(records: Records, seeds: int) -> None:
    """Keep tiling fixed, including when the previous best planner fails capacity."""
    source = ROOT / "tilelang-ascend" / (EXAMPLES["quant_norm"][0] + ".py")
    with TemporaryDirectory() as tmp:
        manual = {
            name: manual_copy(source.read_text(), Path(tmp) / f"{name}_input.py", inputs=mode)
            for name, mode in (("serial", "serial"), ("manual", "split"))
        }
        for shape in DMA_CASES:
            m, n, block = shape
            args = (m, n, m, n, m, block, 1e-6, "float16")
            func, config = example("quant_norm", args)
            prim = quant.single_vector(func)
            before, _ = capture_input(prim, config)
            kernels = {}
            for name, opts in (("original", {}), ("split", {SPLIT: True})):
                cfg = {**config, **opts}
                stats = check_plan(before, cfg, "loop", 11)
                if stats["status"] == "fits":
                    kernels[name] = compile_checked(prim, cfg, "loop", stats)
                else:
                    assert stats["status"] == "capacity" and stats["live"] > BUDGET
                records.add("kernel", shape=shape, variant=name, **stats)
            if not kernels:
                variant = "manual" if block == n else "serial"
                control = quant.single_vector(manual[variant](*args))
                other, _ = capture_input(control, config)
                if variant == "manual":
                    check_same_body(before, other, split_inputs=True)
                stats = check_plan(other, config, "loop", 11)
                assert stats["status"] == "fits"
                assert ("in1_ub" in stats["buffers"]) == (variant == "manual")
                kernels[variant] = compile_checked(control, config, "loop", stats)
                records.add("kernel", shape=shape, variant=variant, **stats)
            print(shape, "control", list(kernels), stats["peak"], flush=True)
            cfg = {**config, SPLIT: True, DMA: True}
            improved = check_plan(before, cfg, "loop", 11)
            if "manual" in kernels:
                assert improved["peak"] == stats["peak"]
            else:
                assert improved["peak"] < stats["peak"]
            assert sorted(improved["origins"].values()) == [
                "in0_ub",
                "in1_ub",
                "tmp_fp32",
                "tmp_fp32",
            ]
            for name, flags in (("dma", None), ("dma_off", ["--cce-auto-sync=off"])):
                result = dict(improved)
                kernels[name] = compile_checked(prim, cfg, "loop", result, flags)
                assert ("--cce-auto-sync=off" in result["compiler_flags"]) == bool(flags)
                records.add("kernel", shape=shape, variant=name, **result)
            print(shape, "DMA", improved["peak"], flush=True)
            check_quant(shape, kernels, records, seeds)


@torch.inference_mode()
def qwen(records: Records, seeds: int) -> None:
    case, hand = CASES["delta_output_sync"], CASES["delta_split_sync"]
    config = {"tl.ascend_auto_sync": True}
    prim = case.factory.__wrapped__(*case.args)
    manual = hand.factory.__wrapped__(*hand.args)
    before, _ = capture_input(prim, config)
    other, _ = capture_input(manual, config)
    kernels = {}
    for name, func, mod in (
        ("original", prim, before),
        ("split", prim, before),
        ("manual", manual, other),
    ):
        cfg = {**config, SPLIT: name == "split"}
        stats = check_plan(mod, cfg, "compact", 51)
        print(name, stats, flush=True)
        assert stats["peak"] == (2336 if name == "original" else 1824)
        if name == "split":
            assert stats["origins"] == {"scratch_ubv1": "scratch"}
            buffers = stats["buffers"]
            assert buffers["scratch"] == buffers["gate"]
            assert buffers["scratch_ubv1"] == buffers["scale"]
        kernels[name] = compile_checked(func, cfg, "compact", stats)
        records.add("kernel", variant=name, shape=case.args, **stats)

    digest = sha256()
    worst = 0.0
    for seed in range(seeds):
        ref = sample(case, seed)
        expected = ref.outputs[0]
        inputs = [x.npu() for x in ref.inputs]
        previous = None
        for name, kernel in kernels.items():
            output = torch.full_like(expected, torch.nan).npu()
            kernel(*inputs, output)
            actual = output.cpu()
            torch.testing.assert_close(actual, expected, rtol=ref.tolerance, atol=ref.tolerance)
            worst = max(worst, (actual.float() - expected.float()).abs().max().item())
            bits = as_bytes([actual])
            assert previous is None or previous == bits, (seed, name)
            previous = bits
        digest.update(previous)
    print("Qwen", seeds, "bitwise identical; CPU max abs", worst, flush=True)
    records.add(
        "checks",
        shape=case.args,
        seeds=seeds,
        bitwise=True,
        cpu_max_abs=worst,
        sha256=digest.hexdigest(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--suite", choices=["qwen", "quant", "dma"], default="qwen")
    parser.add_argument("--seeds", type=int, default=101)
    args = parser.parse_args()
    if args.seeds <= 0 or not __debug__:
        parser.error("Use a positive number of seeds and keep assertions enabled")
    records = Records(args.output)
    records.add(
        "run",
        suite=args.suite,
        seeds=args.seeds,
        platform="M300",
        budget=BUDGET,
        library_sha256=sha256(Path(tilelang._LIB_PATH).read_bytes()).hexdigest(),
        **board(),
    )
    if args.suite == "qwen":
        qwen(records, args.seeds)
    elif args.suite == "dma":
        dma_quantization(records, args.seeds)
    else:
        quantization(records, args.seeds)
    records.add("end", **board())


if __name__ == "__main__":
    main()
