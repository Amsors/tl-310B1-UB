"""Check automatic UB splitting against identical-input kernels on the M300 board."""

import argparse
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import tilelang
import torch
from tilelang import tvm

from bench_ub import CASES, check_offsets, init_bytes, sample
from common import Records, board
from scan_ub import capture_input, options, plan
from stress_ub import BUDGET

SPLIT = "tl.ascend_ub_live_range_split"
ORIGINS = "tl.ascend_ub_split_origins"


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


def compile_checked(prim, config: dict, strategy: str, result: dict):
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
    kernel = tilelang.compile(prim, out_idx=[], target="ascendc", platform="M300", pass_configs=cfg)
    result["jit_ms"] = (perf_counter_ns() - start) / 1e6
    assert source == kernel.get_kernel_source(), "JIT kernel differs from fresh lowering"
    result["source_sha256"] = sha256(source.encode()).hexdigest()
    result["binary_sha256"] = sha256(Path(kernel.adapter.lib._name).read_bytes()).hexdigest()
    result["barriers"] = source.count("PipeBarrier<")
    result["events"] = source.count("SetFlag<")
    return kernel


def as_bytes(outputs) -> bytes:
    return b"".join(x.contiguous().numpy().tobytes() for x in outputs)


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
    parser.add_argument("--seeds", type=int, default=101)
    args = parser.parse_args()
    if args.seeds <= 0 or not __debug__:
        parser.error("Use a positive number of seeds and keep assertions enabled")
    records = Records(args.output)
    records.add(
        "run",
        seeds=args.seeds,
        platform="M300",
        budget=BUDGET,
        library_sha256=sha256(Path(tilelang._LIB_PATH).read_bytes()).hexdigest(),
        **board(),
    )
    qwen(records, args.seeds)
    records.add("end", **board())


if __name__ == "__main__":
    main()
