"""Extract compiler addresses and ordered UB accesses for the three examples."""

import argparse
from hashlib import sha256
from pathlib import Path

import tilelang
from tilelang import tvm

from bench_quant_loop import single_vector
from bench_ub_split import ORIGINS
from common import Records
from round4_cases import ARMS, BASE, BUDGET, lstm_args, quant_args
from scan_round4 import config
from scan_ub import capture_input, example
from trace_ub_split import trace


def addresses(func, trips):
    tir = tvm.tir
    ops = trace(func, trips)
    attrs = func.attrs
    buffers = {v.name: [int(a), int(attrs["size_map"][v])] for v, a in attrs["address_map"].items()}
    calls = []

    def access(stmt):
        call = stmt.value
        flags = {}

        def pointer(ptr):
            if isinstance(ptr, tir.Call) and ptr.op.name == "tir.tvm_access_ptr":
                name = ptr.args[1].name
                if name in buffers:
                    flags[name] = flags.get(name, 0) | int(ptr.args[4])

        tir.stmt_functor.post_order_visit(call, pointer)
        phase, op, names = ops[len(calls)]
        assert set(names) == flags.keys(), (op, names, flags)
        calls.append([phase, op, {name: flags[name] for name in names}])
        return stmt

    tir.stmt_functor.ir_transform(func.body, None, access, ["tir.Evaluate"])
    assert len(calls) == len(ops)
    return dict(
        buffers=buffers,
        ops=calls,
        origins=dict(attrs.get(ORIGINS, {})),
        live=int(attrs["tl.ascend_ub_live_bytes"]),
        peak=int(attrs["tl.ascend_ub_bytes"]),
    )


def collect(output):
    records = Records(output)
    records.add(
        "run",
        library_sha256=sha256(Path(tilelang._LIB_PATH).read_bytes()).hexdigest(),
        arms=ARMS,
        base=BASE,
        budget=BUDGET,
    )
    cases = [
        (
            "quant_norm",
            quant_args(16, 2048, 16, 1024),
            2,
            ["r3", "broadcast", "axis0", "axis1", "both"],
        ),
        ("lstm", lstm_args(4096, "float16"), 1, ["r3", "point"]),
        ("rms", (64, 1024, 32, 64, 1e-5, "float16", True), 4, ["r3", "both"]),
    ]
    for family, args, trips, arms in cases:
        prim, cfg = example(family, args)
        if family == "quant_norm":
            prim = single_vector(prim)
        before, _ = capture_input(prim, cfg)
        for arm in arms:
            with tvm.transform.PassContext(opt_level=3, config=config(cfg, arm)):
                after = tilelang.transform.AscendMemoryPlanning()(before)
                source = tilelang.lower(prim, target="ascendc", platform="M300").kernel_source
            ((_, func),) = after.functions_items()
            row = addresses(func, trips)
            records.add(
                "trace",
                family=family,
                args=args,
                arm=arm,
                trips=trips,
                source=sha256(source.encode()).hexdigest(),
                **row,
            )
            print(family, arm, row["peak"], row["live"], len(row["ops"]))
    records.add("end")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    opts = parser.parse_args()
    if not __debug__:
        parser.error("Keep assertions enabled")
    collect(opts.output)
