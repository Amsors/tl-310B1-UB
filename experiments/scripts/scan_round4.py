"""Replan identical M300 inputs, undo renaming, and verify all changed instructions."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re

import tilelang
from tilelang import tvm

from bench_quant_loop import single_vector
from bench_ub import check_offsets, init_bytes
from bench_ub_split import ORIGINS, undo_names
from common import Records
from round4_cases import ARMS, BASE, BUDGET, R3, read, span, survey
from scan_ub import capture_input, example, options, plan

tir = tvm.tir


def config(cfg: dict, arm: str) -> dict:
    return options({**cfg, **BASE, **ARMS[arm]}, "loop", BUDGET)


def inspect_fusion(before, after) -> tuple:
    """Replay the rewrite on the original statements, independently of the planner."""
    ((_, ref),) = before.functions_items()
    ((_, actual),) = after.functions_items()
    attrs = actual.attrs
    names = {v.name: v for v in attrs["address_map"]}
    origins = dict(attrs.get(ORIGINS, {}))
    rename = {names[k]: names[v] for k, v in origins.items()}
    # FP32 RMSNorm retains high-level shape entries for the half-precision
    # staging buffers even though StorageRewrite already removed their allocs.
    # Only actual input allocations can have been removed by this candidate.
    allocated = set()

    def collect(node):
        if isinstance(node, tir.Allocate):
            allocated.add(node.buffer_var)

    tir.stmt_functor.post_order_visit(ref.body, collect)
    removed = {
        v
        for v in allocated
        if v.type_annotation.storage_scope == "shared.ub" and v.name not in names
    }
    active = {}
    counts = [0, 0, 0, 0]  # removed BC0, BC1, replaced Mul0, Mul1
    for key in ("initial_buffer_shapes", "buffer_shapess", "logic_buffer_shapes"):
        for var in ref.attrs[key]:
            if var in removed:
                assert var not in attrs[key] and var not in attrs["size_map"]
            else:
                tvm.ir.assert_structural_equal(attrs[key][var], ref.attrs[key][var])
        for new, old in rename.items():
            tvm.ir.assert_structural_equal(attrs[key][new], attrs[key][old])

    def restore(node):
        if isinstance(node, tir.Allocate) and node.buffer_var in rename:
            return node.body
        return node

    def rewrite(node):
        if isinstance(node, tir.Allocate) and node.buffer_var in removed:
            return node.body
        if isinstance(node, tir.SeqStmt):
            seq = [
                s
                for s in node.seq
                if not (
                    isinstance(s, tir.Evaluate)
                    and isinstance(s.value, tir.IntImm)
                    and int(s.value) == 0
                )
            ]
            return seq[0] if len(seq) == 1 else tir.SeqStmt(seq)
        if not isinstance(node, tir.Evaluate):
            return node
        call = node.value
        op = call.op.name
        a = call.args
        if op == "tl.ascend_broadcast" and a[1].args[1] in removed:
            axis = int(re.fullmatch(r"Broadcast<float, 2, ([01]), false>", a[0].value).group(1))
            active[a[1].args[1]] = (a[2], axis, a[5], a[6])
            counts[axis] += 1
            return tir.Evaluate(0)
        if op == "tl.ascend_mul" and a[2].args[1] in removed:
            src, axis, m, n = active[a[2].args[1]]
            assert int(a[3]) == int(m) * int(n)
            counts[2 + axis] += 1
            replacement = tvm.ir.Op.get("tl.ascend_m300_broadcast_mul")
            return tir.Evaluate(tir.Call(call.dtype, replacement, [a[0], a[1], src, axis, m, n]))
        return node

    clean = tir.stmt_functor.ir_transform(actual.body, None, restore, ["tir.Allocate"])
    clean = tir.stmt_functor.substitute(clean, rename)
    expected = tir.stmt_functor.ir_transform(
        ref.body, None, rewrite, ["tir.SeqStmt", "tir.Evaluate", "tir.Allocate"]
    )
    tvm.ir.assert_structural_equal(expected, clean)
    assert sum(counts[:2]) == int(attrs["tl.ascend_ub_fused_broadcasts"])
    assert sum(counts[2:]) == int(attrs["tl.ascend_ub_fused_muls"])
    return counts, origins


def inspect(before, cfg, stats):
    with tvm.transform.PassContext(opt_level=3, config=cfg):
        after = tilelang.transform.AscendMemoryPlanning()(before)
    ((_, func),) = after.functions_items()
    if "tl.ascend_ub_fused_muls" in func.attrs:
        stats["ops"], origins = inspect_fusion(before, after)
    else:
        origins = undo_names(before, after)
    stats["versions"] = len(origins)


def lower(prim, cfg: dict, stats: dict) -> str:
    with tvm.transform.PassContext(opt_level=3, config=cfg):
        artifact = tilelang.lower(prim, target="ascendc", platform="M300")
    source = artifact.kernel_source
    ((_, func),) = artifact.device_mod.functions_items()
    assert int(func.attrs["tl.ascend_ub_bytes"]) == stats["peak"] == init_bytes(source)
    actual = {
        v.name: [int(x), int(func.attrs["size_map"][v])]
        for v, x in func.attrs["address_map"].items()
        if v.type_annotation.storage_scope == "shared.ub"
    }
    assert actual == stats["buffers"]
    if stats.get("ops") or stats.get("versions"):
        check_offsets(source, actual)
    for axis in (0, 1):
        count = source.count(f"tl::ascend::M300BroadcastMul<{axis},")
        assert count == stats.get("ops", [0] * 4)[2 + axis]
    return sha256(source.encode()).hexdigest()


def sample(group, family, args, old, prior_source):
    prim, cfg = example(family, args)
    if group in ("replay", "extra", "boundary", "rows"):
        prim = single_vector(prim)
    before, _ = capture_input(prim, cfg)
    out = {}
    for arm in ARMS:
        flags = config(cfg, arm)
        stats = plan(before, flags, "loop")
        if arm == "r3" and old:
            for key in ("status", "live", "peak", "attempted"):
                assert old.get(key) == stats.get(key), (key, args, old, stats)
        out[arm] = stats
        if stats["status"] == "error":
            assert family == "flash" and "Overlapping fixed UB buffers" in stats["error"]
            continue
        assert stats["status"] in ("fits", "capacity", "fragmented"), stats
        if arm != "fusion_only":
            assert span(stats) <= span(out["r3"]), (args, out)
        if stats["status"] != "fits":
            continue
        # Verify every rewritten body. Also re-lower the final combined policy
        # for all feasible examples, including unaffected code.
        if family in ("quant_norm", "lstm", "rms") or span(stats) != span(out["r3"]):
            inspect(before, flags, stats)
        if (
            arm == "both"
            or (arm == "r3" and prior_source)
            or stats.get("ops")
            or span(stats) != span(out["r3"])
        ):
            stats["source"] = lower(prim, flags, stats)
        if arm == "r3" and prior_source:
            assert stats["source"] == prior_source, (args, prior_source, stats)
        if arm == "both" and prior_source and not stats.get("ops") and span(stats) == span(old):
            assert stats["source"] == prior_source, args
        del stats["buffers"]
    return out


def run(output):
    cases = list(survey())
    records = Records(output)
    records.add(
        "run",
        budget=BUDGET,
        cases=len(cases),
        base=BASE,
        arms=ARMS,
        library_sha256=sha256(Path(tilelang._LIB_PATH).read_bytes()).hexdigest(),
    )
    vector = {r["index"]: r["vector"] for r in read(R3 / "vector-scan.jsonl")[1:-1]}
    example_id = -1
    fits = Counter()
    for i, (group, family, args, old) in enumerate(cases):
        example_id += group == "examples"
        previous = vector.get(example_id) if group == "examples" else None
        try:
            data = sample(group, family, args, old, previous)
        except Exception:
            print("Failed", i, group, family, args, flush=True)
            raise
        records.add("layout", group=group, family=family, args=args, arms=data)
        fits.update(k for k, v in data.items() if v["status"] == "fits")
        if i % 10 == 0:
            print(i, group, family, dict(fits), flush=True)
    records.add("end", fits=fits)
    print("All layouts", len(cases), fits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    opts = parser.parse_args()
    if not __debug__:
        parser.error("Keep assertions enabled")
    run(opts.output)
