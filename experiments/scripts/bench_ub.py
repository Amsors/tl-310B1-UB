"""Measure static M300 UB layouts and optionally validate and time kernels on 310B1."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re
from statistics import median
import sys
from time import perf_counter_ns
from typing import Callable

import torch
import torch.nn.functional as F
import torch_npu
import tilelang
from tilelang import tvm

from common import ROOT, Records, board
from stress_ub import BUDGET, STRATEGIES

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "models"))
from ascend310b.examples.elementwise.elementwise_add_310b import vec_add
from ascend310b.examples.sigmoid.sigmoid_310b import sigmoid
from qwen2_5 import decode_ops as decode
from qwen2_5.decode_attention import decode_attention
from qwen2_5.prefill_attention import prefill_qkv, prefill_softmax
from qwen3_5.tilelang_backend import device_ops as delta


@dataclass(frozen=True)
class Case:
    factory: Callable
    args: tuple
    auto_sync: bool = False


CASES = {
    "add": Case(vec_add, (1024, 1024, 64, 128)),
    "add_large": Case(vec_add, (1024, 1024, 128, 128)),
    # Same number of elements at both capacity boundaries, with no tail tile.
    "add_127": Case(vec_add, (127 * 191, 128, 127, 128)),
    "add_191": Case(vec_add, (127 * 191, 128, 191, 128)),
    "add_192": Case(vec_add, (192 * 128, 128, 192, 128)),
    "sigmoid": Case(sigmoid, (1024, 1024, 64, 128)),
    "sigmoid_sync": Case(sigmoid, (1024, 1024, 64, 128), True),
    "sigmoid_large_sync": Case(sigmoid, (1024, 1024, 128, 128), True),
    "swiglu": Case(decode.swiglu, (3584, 1)),
    "rmsnorm": Case(decode.residual_rmsnorm, (1024, 1e-6, False, 1)),
    "residual_rmsnorm": Case(decode.residual_rmsnorm, (1024, 1e-6, True, 1)),
    "delta_output": Case(delta.delta_output, (16, 128, 8320, 1e-6)),
    "delta_output_sync": Case(delta.delta_output, (16, 128, 8320, 1e-6), True),
    "delta_split": Case(delta.delta_output, (16, 128, 8320, 1e-6, True)),
    "delta_split_sync": Case(delta.delta_output, (16, 128, 8320, 1e-6, True), True),
    "attention_gate": Case(delta.attention_gate, (8, 2, 256)),
    "attention_gate_sync": Case(delta.attention_gate, (8, 2, 256), True),
    "prefill_softmax": Case(prefill_softmax, (14, 128, 64)),
    "prefill_qkv": Case(prefill_qkv, (14, 2, 64)),
    "attention_qkv": Case(delta.attention_qkv, (8, 2, 256, 64, 1e-6)),
    "decode_attention": Case(decode_attention, (8, 2, 256)),
    "delta_input": Case(delta.delta_input, (16, 128, 8320)),
    "delta_recurrence": Case(delta.delta_recurrence, (16, 128)),
    "delta_block": Case(delta.delta_recurrence_block, (16, 128, 8, True)),
    "vocab_max_tiles": Case(decode.vocab_max_tiles, (248320,)),
    "vocab_select": Case(decode.vocab_select, (248320,)),
    "embedding_rows": Case(delta.embedding_rows, (248320, 1024, 1)),
}
POLICIES = {**STRATEGIES, "inplace": {"tl.ascend_ub_strategy": "inplace"}}
SEEDS = (3101, 3102, 3103)
CHUNK_CASES = {
    f"{name}_{chunks}": Case(factory, (*params, chunks))
    for name, factory, params in (
        ("zero_delta_cache", delta.zero_delta_cache, (18, 16, 128)),
        ("vocab_select", decode.vocab_select, (248320,)),
    )
    for chunks in (1, 2, 4)
}
DELTA_ROWS = (8, 16, 32, 64)
DELTA_CASES = {
    f"delta_single_{rows}": Case(delta.delta_recurrence, (16, 128, rows)) for rows in DELTA_ROWS
} | {
    f"delta_{mode}_{rows}": Case(delta.delta_recurrence_block, (16, 128, 8, keep, rows))
    for mode, keep in (("reload", False), ("keep", True))
    for rows in DELTA_ROWS
}


def init_bytes(source: str) -> int:
    return int(re.search(r"InitBuffer\(ascend_ub,\s*(\d+)\)", source)[1])


def check_offsets(source: str, buffers: dict) -> None:
    # GetWithOffset takes an element count followed by a byte offset.
    fields = re.findall(r"auto (\w+) = ascend_ub\.GetWithOffset<\w+>\(\d+,\s*(\d+)\)", source)
    offsets = {name: int(offset) for name, offset in fields}
    expected = {name: pair[0] for name, pair in buffers.items()}
    assert offsets == expected, (offsets, expected)


@tvm.ir.instrument.pass_instrument
class PlannerInput:
    """Keep the pre-planning module for repeatable pass-only measurements."""

    def run_before_pass(self, mod, info):
        if info.name == "tl.AscendMemoryPlanning":
            self.module = mod


def layout(prim, config: dict, pass_repeats: int = 0) -> dict:
    capture = PlannerInput() if pass_repeats else None
    instruments = [capture] if capture else []
    with tvm.transform.PassContext(opt_level=3, config=config, instruments=instruments):
        try:
            artifact = tilelang.lower(prim, target="ascendc", platform="M300")
        except tvm.error.TVMError as error:
            if "Memory allocation failed for:" in str(error) or "UB layout exceeds budget" in str(
                error
            ):
                return {"status": "rejected"}
            raise
    attrs = artifact.device_mod.functions_items()[0][1].attrs
    buffers = {
        v.name: [int(addr), int(attrs["size_map"][v])]
        for v, addr in attrs["address_map"].items()
        if v.type_annotation.storage_scope == "shared.ub"
    }
    peak = max(sum(pair) for pair in buffers.values())
    requested = init_bytes(artifact.kernel_source)
    check_offsets(artifact.kernel_source, buffers)
    assert all(offset % 32 == size % 32 == 0 and offset >= 0 for offset, size in buffers.values())
    result = dict(
        buffers=buffers,
        peak=peak,
        requested=requested,
        source_sha256=sha256(artifact.kernel_source.encode()).hexdigest(),
        status="fits" if peak <= requested <= BUDGET else "overflow",
    )
    if config["tl.ascend_ub_strategy"]:
        result["live"] = int(attrs["tl.ascend_ub_live_bytes"])
        assert result["live"] <= peak == int(attrs["tl.ascend_ub_bytes"]) == requested <= BUDGET
    if config.get("tl.ascend_ub_path_steps"):
        result["path_iterations"] = int(attrs["tl.ascend_ub_path_iterations"])
    if capture:
        planner = tilelang.transform.AscendMemoryPlanning()
        times = []
        with tvm.transform.PassContext(opt_level=3, config=config):
            planner(capture.module)
            for _ in range(pass_repeats):
                start = perf_counter_ns()
                planned = planner(capture.module)
                times.append((perf_counter_ns() - start) / 1000)
        addresses = planned.functions_items()[0][1].attrs["address_map"]
        assert {v.name: int(a) for v, a in addresses.items() if v.name in buffers} == {
            name: pair[0] for name, pair in buffers.items()
        }
        result["pass_median_us"] = median(times)
    return result


@dataclass
class Reference:
    inputs: list[torch.Tensor]
    outputs: list[torch.Tensor]
    # Some kernels also update a cache passed as an input.
    state: tuple[int, torch.Tensor] | None = None
    # Vocab records have undefined padding lanes.
    lanes: int | None = None
    tolerance: float = 0.002


def sample(case: Case, seed: int) -> Reference:
    """Generate the same CPU tensors for every policy and related ablation."""
    rng = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.randn(*shape, generator=rng)

    if case.factory == vec_add:
        a, b = rand(*case.args[:2]), rand(*case.args[:2])
        return Reference([a, b], [a + b], tolerance=0)
    if case.factory == sigmoid:
        x = rand(*case.args[:2])
        return Reference([x], [x.sigmoid()], tolerance=0.003)
    if case.factory == decode.swiglu:
        x = rand(1, 7168).half()
        gate, up = x.float().chunk(2, dim=-1)
        return Reference([x], [(F.silu(gate) * up).half()])
    if case.factory == decode.residual_rmsnorm:
        x, update, weight = rand(1, 1024), rand(1, 1024), rand(1024)
        if case.args[2]:
            update = update.half()
            y = x + update.float()
        else:
            y = x
        norm = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6)
        return Reference([x, update, weight], [y, (norm * weight).half()])
    if case.factory == delta.delta_output:
        x, packed, weight = rand(16, 128), rand(8320).half(), rand(128)
        gate = packed[6144:8192].float().view(16, 128)
        norm = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
        result = norm * weight * F.silu(gate)
        return Reference([x, packed, weight], [result.flatten().half()])
    if case.factory == delta.attention_gate:
        packed, x = rand(5120).half(), rand(2048).half()
        gate = packed.view(-1, 256)[1:16:2].flatten().float()
        return Reference([packed, x], [(x.float() * gate.sigmoid()).half()])
    if case.factory == prefill_softmax:
        scores = rand(14, 128, 128).half()
        mask = torch.full((128, 128), -1e4).triu(1)
        return Reference([scores, mask], [(scores.float() / 8 + mask).softmax(-1).half()])
    if case.factory == prefill_qkv:
        rows = 64
        packed, bias = rand(rows, 18 * 64).half(), rand(18, 64)
        cos, sin = rand(rows, 64), rand(rows, 64)
        heads = packed.float().view(rows, 18, 64) + bias
        qk = heads[:, :16]
        rotated = qk * cos[:, None] + qk.roll(32, -1) * sin[:, None]
        q, k = rotated.half().split([14, 2], dim=1)
        v = heads[:, 16:].half()
        outputs = [k, v, q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)]
        return Reference([packed, bias, cos, sin], outputs)
    if case.factory == delta.attention_qkv:
        packed, qw, kw, rope = rand(5120).half(), rand(256), rand(256), rand(2, 64)
        heads = packed.view(20, 256)

        def rotate(x, weight):
            data = F.rms_norm(x.float(), (256,), weight, 1e-6)
            front = data[:, :64]
            data[:, :64] = front * rope[0] + front.roll(32, -1) * rope[1]
            return data.half()

        q, k = rotate(heads[:16:2], qw), rotate(heads[16:18], kw)
        return Reference([packed, qw, kw, rope], [k, heads[18:], q])
    if case.factory == decode_attention:
        q, k, v = rand(8, 256).half(), rand(27, 2, 256).half(), rand(27, 2, 256).half()
        cache = [x.float().transpose(0, 1).repeat_interleave(4, dim=0) for x in (k, v)]
        result = F.scaled_dot_product_attention(q.float()[:, None], *cache)
        return Reference([q, k, v], [result.flatten().half()])
    if case.factory == delta.delta_input:
        packed, history = (rand(8320) / 5).half(), (rand(3, 48, 128) / 5).half()
        weight, params = rand(4, 48, 128) / 3, rand(2, 16)
        params[1] = -params[1].abs()
        samples = torch.cat((history, packed[:6144].view(1, 48, 128)))
        q, k, v = F.silu((samples.float() * weight).sum(0)).chunk(3)

        def normalize(x):
            return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)

        mixed = torch.cat((normalize(q) / 128**0.5, normalize(k), v))
        a, b = packed[8192:8224].float().chunk(2)
        gates = torch.stack(((F.softplus(a + params[0]) * params[1]).exp(), b.sigmoid()))
        return Reference(
            [packed, history, weight, params], [mixed, gates], (1, samples[1:]), tolerance=1e-5
        )
    if case.factory in (delta.delta_recurrence, delta.delta_recurrence_block):
        steps = 1 if case.factory == delta.delta_recurrence else case.args[2]
        mixed = rand(steps, 48, 128) / 128**0.5
        gates, initial = rand(steps, 2, 16).sigmoid(), rand(16, 128, 128) / 10
        state = initial
        outputs = []
        for vectors, (decay, beta) in zip(mixed, gates, strict=True):
            q, k, v = vectors.chunk(3)
            state = state * decay[:, None, None]
            error = v - (state * k[:, None]).sum(-1)
            state = state + (error * beta[:, None])[:, :, None] * k[:, None]
            outputs.append((state * q[:, None]).sum(-1))
        result = torch.stack(outputs)
        if steps == 1:
            mixed, gates, result = mixed[0], gates[0], result[0]
        return Reference([mixed, gates, initial], [result], (2, state), tolerance=1e-5)
    if case.factory == delta.zero_delta_cache:
        layers, heads, width = case.args[:3]
        history = torch.zeros(layers, 3, 3 * heads, width, dtype=torch.float16)
        state = torch.zeros(layers, heads, width, width)
        return Reference([], [history, state], tolerance=0)
    if case.factory in (decode.vocab_max_tiles, decode.vocab_select):
        tiles = case.args[0] // 128
        scores = rand(tiles, 128).half().clamp(-5, 5)
        # Give each tile a unique maximum, and a single global winner.
        offsets = torch.randint(128, (tiles,), generator=rng)
        scores[torch.arange(tiles), offsets] = 6
        scores[seed % tiles, offsets[seed % tiles]] = 7
        values, indices = scores.float().max(-1)
        best = torch.zeros(tiles, 8)
        best[:, 0], best[:, 1] = values, indices + torch.arange(tiles) * 128
        if case.factory == decode.vocab_max_tiles:
            return Reference([scores.flatten()], [best], lanes=2, tolerance=0)
        token = torch.zeros(8, dtype=torch.int32)
        if len(case.args) > 1:
            # First, last, and equal winners straddling a chunk boundary.
            best[:, 0] = -3
            winners = ([0], [tiles - 1], [tiles // 2 - 1, tiles // 2])
            best[winners[SEEDS.index(seed)], 0] = -1
        token[0] = best[best[:, 0].argmax(), 1].int()
        return Reference([best], [token], lanes=1, tolerance=0)
    if case.factory == delta.embedding_rows:
        vocab, width, rows = case.args
        table = torch.zeros((vocab, width), dtype=torch.float16)
        index = (0, vocab // 2, vocab - 1)[seed % 3]
        tokens = torch.full((rows, 8), index, dtype=torch.int32)
        table[index] = rand(width)
        return Reference([tokens, table], [table[index : index + 1].float()], tolerance=0)
    raise ValueError(f"Missing CPU reference for {case}")


def check_and_time(case: Case, kernels: dict, repeats: int, batch: int) -> dict:
    errors = dict.fromkeys(kernels, 0.0)
    for seed in SEEDS:
        reference = sample(case, seed)
        inputs = [tensor.npu() for tensor in reference.inputs]
        expected = reference.outputs.copy()
        if reference.state:
            expected.append(reference.state[1])
        expected = [tensor[..., : reference.lanes] for tensor in expected]
        baseline = None
        for name, kernel in kernels.items():
            if reference.state:
                index = reference.state[0]
                inputs[index] = reference.inputs[index].npu()
            outputs = [
                torch.full(
                    t.shape, float("nan") if t.is_floating_point() else -1, dtype=t.dtype
                ).npu()
                for t in reference.outputs
            ]
            kernel(*inputs, *outputs)
            observed = outputs + ([inputs[reference.state[0]]] if reference.state else [])
            actual = [tensor.cpu()[..., : reference.lanes] for tensor in observed]
            for i, (got, ref) in enumerate(zip(actual, expected, strict=True)):
                assert got.isfinite().all(), (case, seed, name, i, "non-finite or unwritten output")
                tolerance = reference.tolerance
                torch.testing.assert_close(got, ref, rtol=tolerance, atol=tolerance)
                errors[name] = max(errors[name], (got.float() - ref.float()).abs().max().item())
                if baseline is not None:
                    torch.testing.assert_close(got, baseline[i], rtol=0, atol=0)
            if baseline is None:
                baseline = actual

    # Preallocated outputs. Rotate launch order to balance drift across policies.
    args = inputs + outputs
    times = {name: [] for name in kernels}
    names = list(kernels)
    for rep in range(repeats):
        for name in names:
            kernel = kernels[name]
            if reference.state:
                index = reference.state[0]
                args[index] = reference.inputs[index].npu()
            torch.npu.synchronize()
            start = perf_counter_ns()
            for _ in range(batch):
                kernel(*args)
            torch.npu.synchronize()
            times[name].append((perf_counter_ns() - start) / (1000 * batch))
        names = names[1:] + names[:1]
    return {
        name: dict(cpu_max_abs=errors[name], median_us=median(values), samples_us=values)
        for name, values in times.items()
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument(
        "--strategies",
        nargs="+",
        choices=POLICIES,
        default=["linear", "auto", "reuse", "compact", "inplace"],
    )
    parser.add_argument(
        "--device", action="store_true", help="Check all in-budget cases on NPU against CPU"
    )
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--pass-repeats", type=int, default=0, help="Time the planning pass alone")
    parser.add_argument(
        "--path-steps",
        type=int,
        default=0,
        help="Extra critical path budget for --strategies search",
    )
    parser.add_argument(
        "--compare-tiles",
        choices=("add", "qwen", "delta"),
        nargs="?",
        const="add",
        help="Interleave add, Qwen cache/argmax, or one- and eight-step DeltaNet configurations",
    )
    args = parser.parse_args()
    cases = CASES
    if args.compare_tiles == "add":
        args.cases = ["add", "add_large", "add_127", "add_191"]
        args.strategies = ["linear", "inplace"]
        args.device = True
    if args.compare_tiles in ("qwen", "delta"):
        cases = CHUNK_CASES if args.compare_tiles == "qwen" else DELTA_CASES
        args.cases = list(cases)
        args.strategies = ["inplace"]
        args.device = True
    if min(args.repeats, args.batch) < 1 or args.pass_repeats < 0:
        parser.error("repeats and batch must be positive, pass-repeats must be non-negative")
    if args.path_steps and ("search" not in args.strategies or not 1 <= args.path_steps <= 262144):
        parser.error("--path-steps requires --strategies search and a budget between 1 and 262144")
    records = Records(args.output)
    records.add(
        "metadata",
        budget=BUDGET,
        npu=torch.npu.is_available(),
        torch=torch.__version__,
        torch_npu=torch_npu.__version__,
        tilelang=tilelang.__version__,
        library_sha256=sha256(Path(tilelang._LIB_PATH).read_bytes()).hexdigest(),
        seeds=SEEDS,
        **vars(args),
        **board(),
    )
    pairs = {}
    for name in args.cases:
        case = cases[name]
        prim = case.factory.__wrapped__(*case.args)
        if case.factory in (vec_add, sigmoid):
            for tensor in prim.buffer_map.values():
                assert tuple(map(int, tensor.shape)) == case.args[:2], (name, tensor)
        layouts, kernels = {}, {}
        for strategy in args.strategies:
            config = {
                "tl.ascend_ub_strategy": "",
                "tl.ascend_auto_sync": case.auto_sync,
                **POLICIES[strategy],
            }
            if strategy == "search" and args.path_steps:
                config["tl.ascend_ub_path_steps"] = args.path_steps
            info = layout(prim, config, args.pass_repeats)
            layouts[strategy] = info
            if args.device and info["status"] == "fits":
                kernel = tilelang.compile(
                    prim, out_idx=[], target="ascendc", platform="M300", pass_configs=config
                )
                # Reject stale cached code even when its UB span happens to match.
                source = kernel.get_kernel_source()
                assert sha256(source.encode()).hexdigest() == info["source_sha256"], (
                    name,
                    strategy,
                    "cached kernel differs from current lowering",
                )
                kernels[strategy] = kernel
        if "search" in layouts and layouts.get("compact", {}).get("status") == "fits":
            assert layouts["search"]["source_sha256"] == layouts["compact"]["source_sha256"]
        print(name, {k: v.get("peak", v["status"]) for k, v in layouts.items()}, flush=True)
        records.add("layout", case=name, args=case.args, auto_sync=case.auto_sync, layouts=layouts)
        if args.compare_tiles:
            # The references depend on input shape, not on how work is tiled.
            if args.compare_tiles == "add":
                shape, tile = case.args[:2], case.args[2]
            elif args.compare_tiles == "delta":
                steps = 1 if case.factory == delta.delta_recurrence else case.args[2]
                shape, tile = (*case.args[:2], steps), name.removeprefix("delta_")
            else:
                shape, tile = case.args[:-1], case.args[-1]
            _, group = pairs.setdefault(shape, (case, {}))
            for strategy, kernel in kernels.items():
                group[f"{strategy}_{tile}"] = kernel
        elif kernels:
            measurements = check_and_time(case, kernels, args.repeats, args.batch)
            records.add("device", case=name, measurements=measurements)
            print(
                "checked",
                {k: round(v["median_us"], 2) for k, v in measurements.items()},
                flush=True,
            )
    for shape, (case, kernels) in pairs.items():
        measurements = check_and_time(case, kernels, args.repeats, args.batch)
        records.add("tile_comparison", shape=shape, measurements=measurements)
        print(shape, {k: round(v["median_us"], 2) for k, v in measurements.items()}, flush=True)


if __name__ == "__main__":
    main()
