"""Compare manual UB definitions on aligned FP16 quantization kernels, without running the device."""

import argparse
from hashlib import sha256
import importlib.util
from pathlib import Path
import tempfile

from bench_quant_loop import single_vector
from common import Records, ROOT
from scan_ub import EXAMPLES, capture_input, example, plan, verify
from stress_ub import BUDGET
import tilelang


def _serial_inputs(fast: str, second_dst: str) -> str:
    """Independent control for large tiles. Cast x1 before reloading its slot with x2."""
    copy = "T.copy(x2[row_start : row_start + ROWS, col_off : col_off + block_N], in1_ub)"
    first = "T.tile.cast(xOut_fp32, in0_ub, mode=CAST_MODE, count=tile_elements)"
    second = f"T.tile.cast({second_dst}, in1_ub, mode=CAST_MODE, count=tile_elements)"
    pad, nested = " " * 24, " " * 28
    old = f"{copy}\n{pad}if need_cast:\n{nested}{first}\n{nested}{second}\n{pad}else:"
    reload = copy.replace("in1_ub", "in0_ub")
    cast = second.replace("in1_ub", "in0_ub")
    new = f"if need_cast:\n{nested}{first}\n{nested}{reload}\n{nested}{cast}\n{pad}else:\n{nested}{copy}"
    assert fast.count(old) == 1
    return fast.replace(old, new)


def manual_copy(original, tmp_path, *, inputs="original"):
    """Split three FP32 values. Optionally use separate or sequential FP16 input slots."""
    assert inputs in ("original", "split", "serial")
    declaration = "            tmp_fp32 = T.alloc_ub([ROWS, block_N], acc_dtype)"
    assert original.count(declaration) == 1
    declarations = [
        declaration.replace("tmp_fp32", name) for name in ("tmp_fp32", "tmp_product", "tmp_second")
    ]
    source = original.replace(declaration, "\n".join(declarations))

    # The first cast keeps its name. Change the product in the first scan and
    # the cast in the second scan, including each definition's only consumer.
    first, marker, second = source.partition("# PASS 2: normalize + quantize")
    assert marker

    def rename_aligned(scan, name, calls):
        fast, boundary, rest = scan.partition("# --- BOUNDARY PATH")
        assert boundary
        for call in calls:
            assert fast.count(call) == 1
            fast = fast.replace(call, call.replace("tmp_fp32", name))
        return fast + boundary + rest

    first = rename_aligned(
        first,
        "tmp_product",
        [
            "T.tile.mul(tmp_fp32, xOut_fp32, gamma_bc)",
            "T.tile.abs(xOut_fp32, tmp_fp32)",
        ],
    )
    second = rename_aligned(
        second,
        "tmp_second",
        [
            "T.tile.cast(tmp_fp32, in1_ub, mode=CAST_MODE, count=tile_elements)",
            "T.tile.add(xOut_fp32, xOut_fp32, tmp_fp32)",
        ],
    )
    if inputs == "serial":
        first = _serial_inputs(first, "tmp_fp32")
        second = _serial_inputs(second, "tmp_second")
    elif inputs == "split":
        for name in ("in0_ub", "in1_ub"):
            decl = f"            {name} = T.alloc_ub([ROWS, block_N], dtype)"
            fresh = name + "_second"
            assert first.count(decl) == 1
            first = first.replace(decl, decl + "\n" + decl.replace(name, fresh))
            second = second.replace(name, fresh)
    tmp_path.write_text(first + marker + second)
    spec = importlib.util.spec_from_file_location(tmp_path.stem, tmp_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod._kernel_impl.__wrapped__


def check_same_body(pre0, pre1, *, split_inputs=False):
    """Erase the extra allocations and rename back, then compare the whole TIR body."""
    tvm = tilelang.tvm
    tir = tvm.tir

    def body(mod):
        ((_, func),) = mod.functions_items()
        return func.body

    changes = {"tmp_product": "tmp_fp32", "tmp_second": "tmp_fp32"}
    if split_inputs:
        changes.update(in0_ub_second="in0_ub", in1_ub_second="in1_ub")
    targets = set(changes)
    expected = targets | set(changes.values())
    allocs = {}

    def identify(stmt):
        if isinstance(stmt, tir.Allocate) and stmt.buffer_var.name in expected:
            assert stmt.buffer_var.name not in allocs
            allocs[stmt.buffer_var.name] = stmt

    tir.stmt_functor.post_order_visit(body(pre1), identify)
    assert set(allocs) == expected
    for name, old in changes.items():
        base = allocs[old]
        other = allocs[name]
        assert base.dtype == other.dtype
        assert (
            base.buffer_var.type_annotation.storage_scope
            == other.buffer_var.type_annotation.storage_scope
        )
        assert tvm.ir.structural_equal(base.extents, other.extents)
        assert tvm.ir.structural_equal(base.condition, other.condition)
        assert tvm.ir.structural_equal(base.annotations, other.annotations)

    def remove(stmt):
        return stmt.body if stmt.buffer_var.name in targets else stmt

    clean = tir.stmt_functor.ir_transform(body(pre1), None, remove, ["tir.Allocate"])
    clean = tir.stmt_functor.substitute(
        clean, {allocs[name].buffer_var: allocs[old].buffer_var for name, old in changes.items()}
    )

    # AscendStorageRewrite may sort the function-entry allocation declarations
    # differently. Normalize only that unconditional contiguous prefix, keeping
    # the full metadata, and compare every computation, copy and loop in order.
    def canonical(stmt):
        assert isinstance(stmt, tir.AttrStmt) and stmt.attr_key == "thread_extent"
        decls = {}
        inside = stmt.body
        while isinstance(inside, tir.Allocate):
            assert all(isinstance(n, tir.IntImm) for n in inside.extents)
            assert isinstance(inside.condition, tir.IntImm) and int(inside.condition)
            assert inside.buffer_var.type_annotation.storage_scope == "shared.ub"
            assert inside.buffer_var.name not in decls
            decls[inside.buffer_var.name] = inside
            inside = inside.body
        assert set(decls) >= {"tmp_fp32", "gamma_bc", "in1_ub"}
        for key in sorted(decls, reverse=True):
            d = decls[key]
            inside = tir.Allocate(
                d.buffer_var, d.dtype, d.extents, d.condition, inside, d.annotations
            )
        return tir.AttrStmt(stmt.node, stmt.attr_key, stmt.value, inside)

    tvm.ir.assert_structural_equal(canonical(body(pre0)), canonical(clean), map_free_vars=True)


def run(output):
    source = ROOT / "tilelang-ascend" / (EXAMPLES["quant_norm"][0] + ".py")
    original = source.read_text()
    records = Records(output)
    records.add(
        "run",
        source=str(source.relative_to(ROOT)),
        source_sha256=sha256(original.encode()).hexdigest(),
        budget=BUDGET,
        mapping="M300 single_vector",
        strategy="loop",
    )
    with tempfile.TemporaryDirectory() as tmp:
        variant = manual_copy(original, Path(tmp) / "quant_def_use_probe.py")
        for m in (16, 32):
            for width in range(128, 1089, 64):
                args = (m, 2 * width, m, 2 * width, m, width, 1e-6, "float16")
                prim, config = example("quant_norm", args)
                new = single_vector(variant(*args))
                before, _ = capture_input(single_vector(prim), config)
                after, _ = capture_input(new, config)
                check_same_body(before, after)
                base = plan(before, config, "loop")
                split = plan(after, config, "loop")
                for result in (base, split):
                    assert result["status"] in ("capacity", "fragmented", "fits"), result
                    if "buffers" in result:
                        result["buffers"] = dict(sorted(result["buffers"].items()))
                if base["status"] != "fits" and split["status"] == "fits":
                    verify(new, config, "loop", BUDGET, split)
                records.add(
                    "layout",
                    args=args,
                    original=base,
                    manual=split,
                    same_body_after_undoing_names=True,
                )
    assert source.read_text() == original
    records.add("end", cases=32)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Fresh JSONL path for the 32 paired results")
    run(parser.parse_args().output)
