"""Replay the UB pass on M300 compiler inputs from existing TileLang examples.

This is a static experiment. No example harness or generated device kernel is run.
"""

import argparse
from functools import lru_cache
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
import re

import tilelang
from tilelang import tvm
from tilelang.transform.pass_config import process_default_pass_config

from common import Records, ROOT
from stress_ub import BUDGET


WY = "examples_experiment/gdn/wy_fast_bwd_split/example_wy_fast_bwd_split"
EXAMPLES = {
    "wy2": (WY, "k1cv_k2cd_fused_2s"),
    "wy1": (WY, "k1cv_k2cd_fused"),
    "quant_norm": (
        "examples/add_rms_norm_dynamic_quant/add_rms_norm_dynamic_quant",
        "_kernel_impl",
    ),
    "kpool": ("examples/kpool/example_glm53_kpool_compress", "glm53_kpool_compress_kernel"),
    "lstm": ("examples/cann-bench/lstm/lstm", "_lstm_vec_kernel"),
    "depthwise": ("examples/cann-bench/depthwise_conv_2d/depthwise_conv_2d", "_dwconv_1x1"),
    "paged": ("examples/flash_attention/paged_flash_attn_bhsd", "paged_flash_attention_fwd"),
    "flash": ("examples/flash_attention/flash_attn_bhsd", "flash_attention_fwd"),
    "moe": ("examples/tile_kernels/moe/moe_topk_gate", "get_topk_gate_kernel"),
    "moe_grad": ("examples/tile_kernels/moe/moe_topk_gate", "get_topk_gate_backward_kernel"),
    "rms": ("examples/normalization/rms_norm", "_rms_norm"),
    "quant_mm": ("examples/quant_batch_matmul/example_quant_matmul", "_quant_matmul_m300"),
    "w4a4": ("examples/w4a4_matmul/example_w4a4_matmul", "float16_to_packed_int4_m300"),
    "situ": ("examples/situ_glu/situ_glu", "situ_glu"),
    "causal": ("examples/causal_conv1d/causal_conv1d_decode", "build_causal_conv1d_decode_kernel"),
    "fla": ("examples_experiment/dsa_sparse_finetune/example_fla_chunk_o", "fla_chunk_o_kernel"),
}


@lru_cache(maxsize=None)
def load_example(path):
    spec = spec_from_file_location(path.split("/")[-1], ROOT / "tilelang-ascend" / (path + ".py"))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def example(name, args):
    path, func = EXAMPLES[name]
    factory = getattr(load_example(path), func)
    if name == "causal":
        return factory(*args), {}
    overrides = factory.__jit_impl__.pass_configs
    config = process_default_pass_config("ascendc", overrides)
    config.pop("tl.ascend_ub_strategy", None)
    return factory.__wrapped__(*args), config


def shapes(name):
    if name in ("wy1", "wy2"):
        for bs, dk, dv in product((32, 48, 64), (64, 128), range(16, 129, 16)):
            if name == "wy2":
                yield 1, 2 * bs, dk, dv, bs, 2, dk
            else:
                yield 1, 3 * bs, dk, dv, bs, dk, dv
    elif name == "quant_norm":
        for m, n, reps in product((16, 32), range(128, 1089, 64), (1, 2)):
            yield m, n * reps, m, n * reps, m, n, 1e-6, "float16"
        yield 31, 1001, 32, 1024, 16, 512, 1e-6, "float16"
    elif name == "kpool":
        yield 1, 4, 128, True
        yield 1, 4, 128, False
    elif name == "lstm":
        for h, dtype in product((512, 1024, 2048, 3072, 4096, 4608, 5120), ("float16", "float")):
            yield 16, h, h, h, h * 4, 0, 0, 2, dtype
    elif name == "depthwise":
        for hw in (256, 272, 512, 784, 1024):
            yield 64, 64, hw, "float16"
    elif name == "paged":
        for b, m, d, blocks in product((64, 128), (32, 64), (64, 96, 128), (1, 2)):
            yield 1, 2, b * blocks, d, blocks, blocks, b, m
    elif name == "flash":
        yield 1, 128, 1, 512
    elif name in ("moe", "moe_grad"):
        yield from ((72, 6), (128, 4), (256, 8))
    elif name == "rms":
        for n, m, dtype in product((256, 512, 1024), (16, 32), ("float", "float16")):
            yield 64, n, m, 64, 1e-5, dtype, True
    elif name == "quant_mm":
        yield 1024, 1024, 1024, "1", 64, 128, 64, "int8", "bfloat16", "int32", "float32"
        yield 1024, 1024, 1024, "N", 64, 128, 64, "int8", "float16", "int32", "float32"
    elif name == "w4a4":
        for m in (32, 64, 128):
            yield 1024, 1024, m, 256
    elif name == "situ":
        for m in (8, 16, 32):
            yield m, 64, 0.7, 1.5, False, "bfloat16", 8, 256, 256
    elif name == "causal":
        for d in (512, 1024, 2048):
            yield 4, 1, d, "float16", True
    elif name == "fla":
        for dk, dv in product((64, 96, 128), (32, 64, 96, 128)):
            yield 1, 1024, 8, dk, dv


def wy_boundary(name):
    """Probe the larger admissible working sets, separately from the initial grid."""
    # The upstream pipeline requires 16-element fractals and caps BS, DV
    # and the L0 footprints in _validate_inputs. Here block_DK=DK, block_DV=DV.
    sides = (48, 64) if name == "wy2" else (64, 80)
    for bs, dk, dv in product(sides, range(16, 257, 16), range(16, 129, 16)):
        if (bs <= 64 and dk in (64, 128)) or dk % 128 == 0 and dk > 128:
            continue
        if bs == 48 and dk <= 128:
            continue
        l0a = max((bs + 2 * dk + dv) * bs * 2, 8 * bs * bs)
        l0b = max((dk + dv) * bs * 4, (bs + dk) * bs * 4)
        l0c = (3 * bs + dk + dv) * bs * 4
        if max(l0a, l0b) > 65536 or l0c > 131072:
            continue
        if name == "wy2":
            yield 1, 2 * bs, dk, dv, bs, 2, dk
        else:
            yield 1, 3 * bs, dk, dv, bs, dk, dv


@tvm.ir.instrument.pass_instrument
class Capture:
    """Copy-on-write lets the same module be replanned without rebuilding its schedule."""

    def run_before_pass(self, mod, info):
        if info.name == "tl.AscendMemoryPlanning":
            self.module = mod


def capture_input(prim, config):
    capture = Capture()
    config = {**config, "tl.ascend_ub_strategy": "compact"}
    failure = None
    with tvm.transform.PassContext(opt_level=3, config=config, instruments=[capture]):
        try:
            tilelang.lower(prim, target="ascendc", platform="M300")
        except tvm.error.TVMError as exc:
            if not hasattr(capture, "module"):
                raise
            failure = str(exc).splitlines()[-1][:340]
    return capture.module, failure


def options(config, policy, limit):
    config = dict(config)
    if policy in ("linear", "auto"):
        config.update({"tl.ascend_memory_planning": policy == "auto", "tl.ascend_ub_strategy": ""})
    else:
        config["tl.ascend_ub_strategy"] = {"path": "search", "loop": "compact"}.get(policy, policy)
        config["tl.ascend_ub_budget"] = limit
        if policy == "path":
            config["tl.ascend_ub_path_steps"] = 4096
        if policy == "loop":
            config["tl.ascend_ub_loop_reuse"] = True
    return config


def plan(before, config, policy, limit=BUDGET):
    config = options(config, policy, limit)
    with tvm.transform.PassContext(opt_level=3, config=config):
        try:
            after = tilelang.transform.AscendMemoryPlanning()(before)
        except tvm.error.TVMError as exc:
            message = str(exc)
            match = re.search(
                r"UB layout exceeds budget: (\d+) bytes, lower bound (\d+), limit (\d+)", message
            )
            if match:
                attempted, bound, reported = map(int, match.groups())
                assert reported == limit and attempted > limit
                return dict(
                    status="fragmented" if bound <= limit else "capacity",
                    attempted=attempted,
                    live=bound,
                )
            if "Memory allocation failed for:" in message:
                return dict(status="rejected", error=message.splitlines()[-1][:220])
            return dict(status="error", error=message.splitlines()[-1][:250])

    (func,) = (f for _, f in after.functions_items())
    attrs = func.attrs
    addresses = {
        v.name: [int(x), int(attrs["size_map"][v])]
        for v, x in attrs["address_map"].items()
        if v.type_annotation.storage_scope == "shared.ub"
    }
    peak = max((sum(pair) for pair in addresses.values()), default=0)
    result = dict(status="fits" if peak <= limit else "overflow", peak=peak, buffers=addresses)
    if policy not in ("linear", "auto"):
        result["live"] = int(attrs["tl.ascend_ub_live_bytes"])
        assert result["live"] <= peak == int(attrs["tl.ascend_ub_bytes"]) <= limit
        assert all(x >= 0 and x % 32 == 0 for pair in addresses.values() for x in pair)
    if policy == "path":
        result["steps"] = int(attrs["tl.ascend_ub_path_iterations"])
    return result


def verify(prim, config, policy, limit, result):
    """Check that a recovered plan also survives all later lowering passes."""
    with tvm.transform.PassContext(opt_level=3, config=options(config, policy, limit)):
        artifact = tilelang.lower(prim, target="ascendc", platform="M300")
    ((_, func),) = artifact.device_mod.functions_items()
    attrs = func.attrs
    addresses = {
        v.name: [int(x), int(attrs["size_map"][v])]
        for v, x in attrs["address_map"].items()
        if v.type_annotation.storage_scope == "shared.ub"
    }
    assert addresses == result["buffers"] and int(attrs["tl.ascend_ub_bytes"]) == result["peak"]
    source = artifact.kernel_source
    assert f"InitBuffer(ascend_ub, {result['peak']})" in source
    result["source_sha256"] = sha256(source.encode()).hexdigest()


def scan(prim, config):
    before, failure = capture_input(prim, config)
    policies = ("linear", "auto", "reuse", "compact", "search", "inplace", "path", "loop")
    runs = {p: plan(before, config, p) for p in policies}
    c = runs["compact"]
    tight = {}
    # Probe the lower bound only if there is a gap. This diagnostic limit
    # must never count as a recovery at the actual compiler budget.
    if c["status"] == "fits" and c["peak"] > c["live"] > 0:
        tight = {p: plan(before, config, p, c["live"]) for p in ("compact", "search", "path")}
    for group, limit in ((runs, BUDGET), (tight, c.get("live"))):
        if group and group["compact"]["status"] != "fits":
            for policy in ("search", "loop"):
                if policy in group and group[policy]["status"] == "fits":
                    verify(prim, config, policy, limit, group[policy])
    digest = sha256(before.script().encode()).hexdigest()
    return dict(
        plans=runs, at_bound=tight, compact_error=failure, input_sha256=digest, config=config
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--families", nargs="+", choices=EXAMPLES, default=list(EXAMPLES))
    parser.add_argument("--first", action="store_true")
    parser.add_argument("--wy-boundary", action="store_true")
    args = parser.parse_args()
    if args.wy_boundary:
        args.families = ["wy2", "wy1"]
    records = Records(args.output)
    records.add(
        "metadata",
        platform="M300",
        budget=BUDGET,
        families=args.families,
        first=args.first,
        wy_boundary=args.wy_boundary,
    )
    for family in args.families:
        for shape in (wy_boundary if args.wy_boundary else shapes)(family):
            print(family, shape, flush=True)
            try:
                prim, config = example(family, shape)
                result = scan(prim, config)
            except (tvm.error.TVMError, ValueError, TypeError, RuntimeError) as exc:
                error = str(exc).splitlines()[-1][:400]
                records.add("unavailable", family=family, args=shape, error=error)
                print(error)
            else:
                records.add("layout", family=family, args=shape, **result)
                for group in ("plans", "at_bound"):
                    if result[group]:
                        print(
                            group, {p: r.get("peak", r["status"]) for p, r in result[group].items()}
                        )
            if args.first:
                break


if __name__ == "__main__":
    main()
