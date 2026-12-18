"""Capture the exact pre-sync UB operands and addresses for the offline course demo."""

import argparse
import json
from pathlib import Path

import tilelang
from tilelang import tvm

from audit_round3 import DATA, read
from bench_ub_split import BUDGET, CASES, DMA, SPLIT, undo_names
from bench_quant_loop import single_vector
from scan_ub import capture_input, example, options

tir = tvm.tir
PAGE = DATA / "addresses.html"
START = '<script id="trace" type="application/json">'
END = "</script>"


def trace(func, trips=2):
    # List static occurrences, counting each loop body once. Don't use
    # post_order_visit over the whole function: it deduplicates shared nodes.
    calls = []
    buffers = {v: v.name for v in func.attrs["address_map"]}
    loop = 0

    def walk(stmt, phase=0):
        nonlocal loop
        if isinstance(stmt, tir.SeqStmt):
            for child in stmt.seq:
                walk(child, phase)
        elif isinstance(stmt, tir.For):
            assert phase == 0 and int(stmt.extent) == trips
            loop += 1
            walk(stmt.body, loop)
        elif isinstance(stmt, (tir.Allocate, tir.AttrStmt)):
            walk(stmt.body, phase)
        else:
            assert isinstance(stmt, tir.Evaluate) and isinstance(stmt.value, tir.Call)
            c = stmt.value
            op = c.op.name.removeprefix("tl.ascend_")
            if op in ("tir.call_extern", "reduce"):
                op = c.args[0].value.split("<")[0].removeprefix("tl::ascend::")
            operands = []

            def visit(node):
                if isinstance(node, tir.BufferLoad):
                    node = node.buffer.data
                if isinstance(node, tir.Var) and node in buffers and buffers[node] not in operands:
                    operands.append(buffers[node])

            tir.stmt_functor.post_order_visit(c, visit)
            assert operands or op == "pipe_barrier", op
            calls.append([phase, op, operands])

    walk(func.body)
    return calls


def case(key, shape=None):
    suite, shape = (
        ("qwen", list(CASES["delta_output_sync"].args))
        if key == "qwen"
        else (
            "dma",
            shape or [16, 1792, 896],
        )
    )
    records = {
        r["variant"]: r
        for r in read(DATA / f"{suite}.jsonl")
        if r["kind"] == "kernel" and r["shape"] == shape
    }
    if key == "qwen":
        func = CASES["delta_output_sync"].factory.__wrapped__(*shape)
        cfg, strategy = {"tl.ascend_auto_sync": True}, "compact"
    else:
        m, n, width = shape
        source, cfg = example("quant_norm", (m, n, m, n, m, width, 1e-6, "float16"))
        func, strategy = single_vector(source), "loop"
    before, _ = capture_input(func, cfg)
    result = {}
    arms = {"original": {}, "split": {SPLIT: True}}
    if key != "qwen":
        arms["dma"] = {SPLIT: True, DMA: True}
    for name, extra in arms.items():
        row = records[name]
        if row["status"] == "capacity":
            continue
        with tvm.transform.PassContext(
            opt_level=3, config=options({**cfg, **extra}, strategy, BUDGET)
        ):
            after = tilelang.transform.AscendMemoryPlanning()(before)
        origins = undo_names(before, after)
        ((_, planned),) = after.functions_items()
        attrs = planned.attrs
        buffers = {
            v.name: [int(a), int(attrs["size_map"][v])] for v, a in attrs["address_map"].items()
        }
        assert origins == row["origins"] and buffers == row["buffers"]
        assert int(attrs["tl.ascend_ub_bytes"]) == row["peak"]
        ops = trace(planned, trips=1 if key == "qwen" else n // width)
        assert set(buffers) == {b for _, _, names in ops for b in names}
        if name != "original" and "original" in result:
            restored = [[phase, op, [origins.get(b, b) for b in names]] for phase, op, names in ops]
            assert restored == result["original"]["ops"]
        result[name] = dict(
            buffers=dict(sorted(buffers.items())),
            origins=dict(sorted(origins.items())),
            ops=ops,
            peak=row["peak"],
            events=row["events"],
            barriers=row["barriers"],
        )
    return result


def check_variants(template):
    """Verify every address, phase and operand used in the fixed-base analysis."""
    for row in read(DATA / "dma.jsonl"):
        if row.get("variant") != "dma":
            continue
        shape = row["shape"]
        expected = template["ops"]
        if shape[1] == shape[2]:
            expected = [[0, op, args] for _, op, args in expected]
        actual = case("quant", shape)["dma"]
        assert actual["ops"] == expected and actual["origins"] == template["origins"], shape
    print("Verified all 15 fusion traces for the fixed-base comparison")


def collect():
    boundary = {
        r["variant"]: r
        for r in read(DATA / "dma.jsonl")
        if r["kind"] == "kernel" and r["shape"] == [16, 2048, 1024]
    }
    return dict(
        qwen=case("qwen"),
        quant=case("quant"),
        budget=BUDGET,
        boundary=[boundary["original"]["live"], boundary["split"]["live"], boundary["dma"]["peak"]],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all-shapes", action="store_true", help="Also compare all measured DMA cases"
    )
    parser.add_argument("--refresh", action="store_true", help="Update embedded traces in the demo")
    parser.add_argument("--page", type=Path, default=PAGE)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Keep assertions enabled")
    page = args.page.read_text()
    head, marker, rest = page.partition(START)
    data, close, tail = rest.partition(END)
    assert marker and close
    data_now = collect()
    if args.all_shapes:
        check_variants(data_now["quant"]["dma"])
    fresh = json.dumps(data_now, separators=(",", ":"), sort_keys=True).replace("<", r"\u003c")
    if args.refresh:
        args.page.write_text(head + marker + fresh + close + tail)
    else:
        assert fresh == data, "The address walkthrough no longer matches the compiler"
    print("Verified static instructions, variables and byte spans for both examples")


if __name__ == "__main__":
    main()
