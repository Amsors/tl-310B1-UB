"""Check loop UB placement against backward liveness on explicitly unrolled traces.

This pass-only test uses small static FP32 tiles. Each read or partial write is
tracked at whole-tile granularity. A full definition kills the previous value.
"""

import argparse
from itertools import combinations
import random

from common import Records


def trace(rng):
    """Mix overwrite-only temporaries, carried inputs and in-place updates."""
    sizes = [256, 256] + [rng.choice((64, 128, 192, 256)) for _ in range(rng.randint(4, 15))]
    loops = []
    for _ in range(rng.randint(1, 3)):
        body = []
        order = list(range(2, len(sizes)))
        rng.shuffle(order)
        for dst in order:
            lhs, rhs = 0, 1
            if rng.random() < 0.45:
                lhs = rng.randrange(len(sizes))
            if rng.random() < 0.15:
                rhs = dst
            count = min(sizes[dst], sizes[lhs], sizes[rhs])
            if rng.random() < 0.2:
                count -= 32
            body.append((dst, (lhs, rhs), count))
            if rng.random() < 0.75:
                body.append((None, (dst,), 0))
        loops.append((rng.randint(1, 5), body))
    outputs = tuple(rng.sample(range(len(sizes)), rng.randint(1, 3)))
    return sizes, loops, outputs


def interference(sizes, loops, outputs):
    """Derive required conflicts independently of TVM's AST order and the planner."""
    live = set(outputs)
    pairs = set()
    bound = 0
    for trips, body in reversed(loops):
        for _ in range(trips):
            for dst, inputs, count in reversed(body):
                active = live.union(inputs)
                if dst is not None:
                    active.add(dst)
                # A write must not overwrite a live output, even a dead write.
                pairs.update(combinations(sorted(active), 2))
                bound = max(bound, sum(sizes[i] * 4 for i in active))
                if dst is not None and count == sizes[dst]:
                    live.discard(dst)
                live.update(inputs)
    return pairs, bound, sorted(live)


def build(sizes, loops, outputs, initial):
    from tilelang import tvm

    tir = tvm.tir
    tiles = [
        tir.decl_buffer((size,), "float32", name=f"x{i}", scope="shared.ub")
        for i, size in enumerate(sizes)
    ]

    def access(tag, inputs, mode):
        return tir.Evaluate(
            tir.call_extern("handle", tag, *(tiles[i].access_ptr(mode) for i in inputs))
        )

    def statement(dst, inputs, count):
        if dst is None:
            return access("consume", inputs, "r")
        return tir.Evaluate(
            tir.call_intrin(
                "handle",
                tvm.ir.Op.get("tl.ascend_mul"),
                tiles[dst].access_ptr("w", extent=count),
                *(tiles[i].access_ptr("r", extent=count) for i in inputs),
                count,
            )
        )

    statements = [access("initialize", initial, "w")] if initial else []
    for i, (trips, seq) in enumerate(loops):
        statements.append(
            tir.For(
                tir.Var(f"i{i}", "int32"),
                0,
                trips,
                tir.ForKind.SERIAL,
                tir.SeqStmt([statement(*op) for op in seq]),
            )
        )
    statements.append(access("output", outputs, "r"))
    body = tir.SeqStmt(statements)
    for t in reversed(tiles):
        body = tir.Allocate(t.data, t.dtype, t.shape, tir.const(True, "bool"), body)
    prim = tir.PrimFunc([], body).with_attr("npu_platform", "M300")
    return tvm.IRModule({"main": prim}), tiles


def check(data):
    import tilelang
    from tilelang import tvm

    sizes, loops, outputs = data
    pairs, bound, initial = interference(sizes, loops, outputs)
    module, tiles = build(sizes, loops, outputs, initial)
    variants = {}
    for enabled in (False, True):
        config = {
            "tl.ascend_ub_strategy": "compact",
            "tl.ascend_auto_sync": True,
            "tl.ascend_ub_loop_reuse": enabled,
        }
        with tvm.transform.PassContext(config=config):
            attrs = tilelang.transform.AscendMemoryPlanning()(module)["main"].attrs
        peak = int(attrs["tl.ascend_ub_bytes"])
        live = int(attrs["tl.ascend_ub_live_bytes"])
        offsets = [int(attrs["address_map"][t.data]) for t in tiles]
        ends = [o + n * 4 for o, n in zip(offsets, sizes, strict=True)]
        assert all(o >= 0 and o % 32 == 0 for o in offsets)
        assert bound <= live <= peak == max(ends)
        for a, b in pairs:
            if not (ends[a] <= offsets[b] or ends[b] <= offsets[a]):
                raise ArithmeticError(f"Conflicting tiles {a}, {b} at {offsets}: {data}")
        variants["loop" if enabled else "compact"] = dict(peak=peak, live=live, offsets=offsets)
    return dict(
        sizes=sizes, loops=loops, outputs=outputs, conflicts=len(pairs), bound=bound, **variants
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--cases", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=310)
    args = parser.parse_args()
    if args.cases <= 0:
        parser.error("Expected a positive number of cases")
    records = Records(args.output)
    records.add("run", experiment="loops", seed=args.seed, cases=args.cases)
    rng = random.Random(args.seed)
    for i in range(args.cases):
        data = trace(rng)
        records.add("trace", index=i, **check(data))
        if i % 100 == 0:
            print(i, flush=True)
    records.add("end", cases=args.cases)


if __name__ == "__main__":
    main()
