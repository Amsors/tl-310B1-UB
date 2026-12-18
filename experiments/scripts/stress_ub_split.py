"""Stress automatic UB versions with repeated definitions, partial writes and loop back edges.

Expand every trip in Python. Track the last writing instruction for each 32-byte block of
the original tensors and of the planned physical memory. Also check simultaneous required
values independently by backward liveness. This is a pass test, not a DMA simulator.
"""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import median

from common import Records
from stress_ub_loops import interference


def generate(rng: random.Random) -> tuple:
    """Return tile sizes (FP32 elements) and a sequence of (trips, operations) regions."""
    width = rng.choice((32, 64, 128, 256))
    sizes = [width, width] + [
        rng.choice((width, width, width // 2)) for _ in range(rng.randint(4, 11))
    ]
    # Only the first two buffers use Fill. All other initial definitions are dense products.
    entry = [(0, (), width), (1, (), width)]
    for dst in range(2, len(sizes)):
        entry.append((dst, (0, 1), sizes[dst]))
    regions = [(0, entry)]
    for _ in range(rng.randint(1, 3)):
        ops = []
        for _ in range(rng.randint(2, 4)):
            order = list(range(2, len(sizes)))
            rng.shuffle(order)
            for dst in order:
                n = sizes[dst]
                choices = [i for i, size in enumerate(sizes) if size >= n]
                lhs, rhs = rng.choice(choices), rng.choice(choices)
                if rng.random() < 0.19:
                    lhs = dst
                if rng.random() < 0.06:
                    n -= 8
                ops.append((dst, (lhs, rhs), n))
        regions.append((rng.randint(1, 5), ops))
    # Real exit reads after the final loop.
    exits = rng.sample(range(2, len(sizes)), rng.randint(2, 4))
    regions.append((0, [(x, (x, 1), sizes[x]) for x in exits]))
    return sizes, regions


def make_module(sizes: list, regions: list):
    from tilelang import tvm

    tir = tvm.tir
    buffers = [
        tir.decl_buffer((n,), "float32", name=f"x{i}", scope="shared.ub")
        for i, n in enumerate(sizes)
    ]
    ops = {name: tvm.ir.Op.get("tl.ascend_" + name) for name in ("mul", "fill")}

    def instruction(dst, inputs, count):
        output = buffers[dst].access_ptr("w", extent=count)
        if not inputs:
            return tir.Evaluate(
                tir.call_intrin(
                    "handle",
                    ops["fill"],
                    "Fill<float>",
                    output,
                    tir.const(1.0 + dst, "float32"),
                    count,
                )
            )
        return tir.Evaluate(
            tir.call_intrin(
                "handle",
                ops["mul"],
                output,
                *(buffers[x].access_ptr("r", extent=count) for x in inputs),
                count,
            )
        )

    seq = []
    for i, (trips, body) in enumerate(regions):
        statements = [instruction(*op) for op in body]
        if trips:
            seq.append(
                tir.For(
                    tir.Var(f"i{i}", "int32"), 0, trips, tir.ForKind.SERIAL, tir.SeqStmt(statements)
                )
            )
        else:
            seq.extend(statements)
    stmt = tir.SeqStmt(seq)
    for b in reversed(buffers):
        stmt = tir.Allocate(b.data, b.dtype, b.shape, tir.const(True, "bool"), stmt)
    func = tir.PrimFunc([], stmt).with_attr("npu_platform", "M300")
    func = func.with_attr("target", tvm.target.Target("llvm -model=ascendc"))
    return tvm.IRModule({"main": func})


def decode(func, sizes: list, regions: list) -> tuple:
    """Read the actual planned operand names, by occurrence, including repeat uses."""
    from tilelang import tvm

    tir = tvm.tir
    names = {v.name: v for v in func.attrs["address_map"]}
    origins = dict(func.attrs.get("tl.ascend_ub_split_origins", {}))
    keys = [f"x{i}" for i in range(len(sizes))] + sorted(origins)
    assert set(keys) == set(names)
    index = {name: i for i, name in enumerate(keys)}
    original = [index[origins.get(name, name)] for name in keys]
    offsets = [int(func.attrs["address_map"][names[k]]) for k in keys]
    assert all(
        int(func.attrs["size_map"][names[k]]) == 4 * sizes[o]
        for k, o in zip(keys, original, strict=True)
    )
    if not origins:
        return original, offsets, regions

    cur = func.body
    while isinstance(cur, tir.Allocate):
        cur = cur.body
    seq = iter(cur.seq)
    actual = []
    for trips, ops in regions:
        if trips:
            loop = next(seq)
            assert isinstance(loop, tir.For) and int(loop.extent) == trips
            body = list(loop.body.seq)
        else:
            body = [next(seq) for _ in ops]
        translated = []
        for stmt, (dst, inputs, count) in zip(body, ops, strict=True):
            call = stmt.value
            args = list(call.args)
            assert int(args[-1]) == count
            assert call.op.name == ("tl.ascend_mul" if inputs else "tl.ascend_fill")
            ptrs = args[:-1] if inputs else args[1:2]
            values = [index[p.args[1].name] for p in ptrs]
            assert [original[v] for v in values] == [dst, *inputs]
            translated.append((values[0], tuple(values[1:]), count))
        actual.append((trips, translated))
    assert next(seq, None) is None
    return original, offsets, actual


def verify(sizes: list, plan: tuple, peak: int, live: int) -> dict:
    """Forward last-writer check and backward interference oracle, independent of C++."""
    original, offsets, regions = plan
    lengths = [sizes[o] for o in original]
    assert all(x >= 0 and x % 32 == 0 for x in offsets)
    assert peak == max(x + 4 * n for x, n in zip(offsets, lengths, strict=True))
    pairs, bound, initial = interference(lengths, [(t or 1, b) for t, b in regions], [])
    assert not initial and bound <= live <= peak
    for x, y in pairs:
        assert (
            offsets[x] + lengths[x] * 4 <= offsets[y] or offsets[y] + lengths[y] * 4 <= offsets[x]
        ), (x, y)

    expected = [[None] * (n // 8) for n in sizes]
    memory = [None] * (peak // 32)
    writer = reads = 0
    for trips, ops in regions:
        for _ in range(trips or 1):
            for dst, inputs, count in ops:
                writer += 1
                assert count > 0 and count % 8 == 0
                width = count // 8
                for src in inputs:
                    at = offsets[src] // 32
                    reference = expected[original[src]][:width]
                    assert None not in reference and reference == memory[at : at + width], (
                        writer,
                        src,
                    )
                    reads += 1
                at = offsets[dst] // 32
                expected[original[dst]][:width] = [writer] * width
                memory[at : at + width] = [writer] * width
    return dict(
        peak=peak,
        live=live,
        bound=bound,
        conflicts=len(pairs),
        reads=reads,
        added=len(original) - len(sizes),
    )


def run_case(sizes, regions) -> dict:
    import tilelang
    from tilelang import tvm

    module = make_module(sizes, regions)
    result = {}
    for name in ("original", "split"):
        cfg = {
            "tl.ascend_ub_strategy": "compact",
            "tl.ascend_auto_sync": True,
            "tl.ascend_ub_loop_reuse": True,
            "tl.ascend_ub_live_range_split": name == "split",
        }
        with tvm.transform.PassContext(config=cfg):
            func = tilelang.transform.AscendMemoryPlanning()(module)["main"]
        placement = decode(func, sizes, regions)
        peak = int(func.attrs["tl.ascend_ub_bytes"])
        live = int(func.attrs["tl.ascend_ub_live_bytes"])
        result[name] = verify(sizes, placement, peak, live)
    a, b = result.values()
    assert a["added"] == 0 and a["reads"] == b["reads"] and a["bound"] == b["bound"]
    assert a["peak"] >= b["peak"] and bool(b["added"]) == (a["peak"] > b["peak"])
    return result


def run(output: Path, seed: int, cases: int) -> None:
    rng = random.Random(seed)
    records = Records(output)
    records.add("run", seed=seed, cases=cases)
    savings, counts = [], Counter()
    for i in range(cases):
        sizes, regions = generate(rng)
        data = json.dumps([sizes, regions]).encode()
        try:
            result = run_case(sizes, regions)
        except Exception:
            print("Reproducer", i, data.decode(), flush=True)
            raise
        nloops = len(regions) - 2
        records.add("trace", index=i, input_sha256=sha256(data).hexdigest(), loops=nloops, **result)
        a, b = result.values()
        counts.update(
            dict(loops=nloops, reads=b["reads"], conflicts=b["conflicts"], added=b["added"])
        )
        if b["added"]:
            savings.append(100 * (1 - b["peak"] / a["peak"]))
        if i % 100 == 0:
            print(i, len(savings), counts, flush=True)
    assert savings
    summary = dict(
        cases=cases, improved=len(savings), median_improved_percent=median(savings), **counts
    )
    print(summary)
    records.add("end", **summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=3103)
    parser.add_argument("--cases", type=int, default=2048)
    args = parser.parse_args()
    if args.cases < 1 or not __debug__:
        parser.error("Use a positive case count, and keep assertions enabled")
    run(args.output, args.seed, args.cases)
