"""Capture exact GELU last-use traces plus the four neighbouring UB budgets."""

import argparse
from pathlib import Path

from tilelang import tvm

from common import Records
from plan_round5 import before_planning, library, outcome
from round4_cases import read
from scan_round5 import model_program
from trace_round4 import addresses


def annotate_trace(info, program):
    trace = addresses(program, trips=1)
    # The TVM map uses object identity. Stabilize only the address
    # dictionary, retaining the actual operand order in every call.
    trace["buffers"] = dict(sorted(trace["buffers"].items()))
    assert not trace["origins"]
    assert all(not phase for phase, _, _ in trace["ops"])
    # Record the scope of every barrier, including those not used as proof.
    barriers = []

    def capture(stmt):
        call = stmt.value
        if call.op.name == "tl.ascend_pipe_barrier":
            barriers.append(call.args[0].value)
        return stmt

    tvm.tir.stmt_functor.ir_transform(program.body, None, capture, ["tir.Evaluate"])
    assert len(barriers) == sum(op == "pipe_barrier" for _, op, _ in trace["ops"])
    info["trace"] = trace
    info["barriers"] = barriers


def collect(folder):
    models = read(folder / "models.jsonl")
    assert models[0]["library"] == library()
    records = Records(folder / "traces.jsonl")
    records.add("run", library=library())
    for r in models[1:-1]:
        if r["factory"] != "bias_gelu":
            continue
        args = tuple(r["args"])
        width = args[-1]
        prim, cfg = model_program(r["group"], r["factory"], args)
        before = before_planning(prim, cfg)
        ((_, body),) = before.functions_items()
        results = {}
        for budget in (10 * width - 32, 10 * width, 12 * width - 32, 12 * width):
            info, program = outcome(prim, cfg, before, "balanced", budget, verify=False)
            results[budget] = info
            print(args, budget, info["status"], info.get("decision", ""), flush=True)
            if program is None:
                continue
            tvm.ir.assert_structural_equal(body.body, program.body)
            annotate_trace(info, program)
        records.add("gelu", args=args, budgets=results)
    records.add("end")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Keep assertions enabled")
    collect(args.folder)
