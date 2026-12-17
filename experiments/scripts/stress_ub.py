"""Generate straight-line TIR lifetimes and independently validate UB layouts."""

import argparse
from itertools import combinations
import random
from time import perf_counter_ns

import tilelang
import tilelang.language as T
from tilelang import tvm

from common import Records

tir = tvm.tir
BUDGET = 196352
STRATEGIES = {
    "linear": {},
    "auto": {"tl.ascend_memory_planning": True},
    "reuse": {"tl.ascend_ub_strategy": "reuse"},
    "compact": {"tl.ascend_ub_strategy": "compact"},
    "search": {"tl.ascend_ub_strategy": "search"},
}


def generate(rng: random.Random, pressure: int, tiles=(5, 12)):
    count = rng.randint(*tiles)
    events = list(range(count)) * 2
    rng.shuffle(events)
    start = [events.index(i) for i in range(count)]
    end = [len(events) - 1 - events[::-1].index(i) for i in range(count)]
    weights = [rng.randint(1, 16) for _ in start]
    live = max(sum(w for a, b, w in zip(start, end, weights) if a <= t <= b) for t in start)
    unit = 32 * (BUDGET * pressure // (100 * 32 * live))
    sizes = [w * unit for w in weights]
    return [(i,) for i in events], list(zip(start, end, sizes)), live * unit


def generate_irregular(rng: random.Random, pressure: int, tiles):
    """Use 1-3 operands per instruction and fill the requested live set exactly."""
    count = rng.randint(*tiles)
    pending = list(range(count)) * 2
    rng.shuffle(pending)
    groups = []
    times = [[] for _ in range(count)]
    while pending:
        group = []
        for _ in range(rng.randint(1, 3)):
            if not pending or pending[-1] in group:
                break
            i = pending.pop()
            times[i].append(len(groups))
            group.append(i)
        groups.append(group)

    # Live bytes can only increase on a first access. Reserve one 32-byte unit
    # per buffer, then scale independent weights subject to every live set.
    active = [
        [i for i, (start, end) in enumerate(times) if start <= t <= end]
        for t in sorted({start for start, _ in times})
    ]
    target = BUDGET * pressure // (100 * 32)
    weights = [rng.randint(1, 1024) for _ in times]
    constraints = [(target - len(ids), sum(weights[i] for i in ids)) for ids in active]
    sizes = [1 + min(space * w // total for space, total in constraints) for w in weights]
    # Add rounding slack to one member of a largest set. No other set can
    # exceed the target, even if that buffer is live at multiple peak times.
    peak = max(active, key=lambda ids: sum(sizes[i] for i in ids))
    sizes[rng.choice(peak)] += target - sum(sizes[i] for i in peak)
    intervals = [(a, b, size * 32) for (a, b), size in zip(times, sizes)]
    return groups, intervals, target * 32


def make_module(events, intervals):
    tiles = [
        tir.decl_buffer((size,), "uint8", name=f"u{i}", scope="shared.ub")
        for i, (_, _, size) in enumerate(intervals)
    ]
    statements = []
    for t, group in enumerate(events):
        operands = [tiles[i].access_ptr("w" if t == intervals[i][0] else "r") for i in group]
        statements.append(tir.Evaluate(tir.call_extern("handle", "touch", *operands)))
        statements.append(tir.Evaluate(T.barrier_all()))
    body = tir.SeqStmt(statements)
    for tile in reversed(tiles):
        body = tir.Allocate(tile.data, tile.dtype, tile.shape, tir.const(True, "bool"), body)
    func = tir.PrimFunc([], body).with_attr(
        "logic_buffer_shapes", {tile.data: tile.shape for tile in tiles}
    )
    return tvm.IRModule({"main": func}), tiles


def evaluate(module, tiles, intervals, bound, strategy, *, path_steps=0):
    planner = tilelang.transform.AscendMemoryPlanning()
    config = STRATEGIES[strategy]
    if path_steps:
        config = {**config, "tl.ascend_ub_path_steps": path_steps}
    with tvm.transform.PassContext(config=config):
        start = perf_counter_ns()
        try:
            result = planner(module)
        except tvm.error.TVMError as error:
            elapsed = perf_counter_ns() - start
            if "Memory allocation failed for:" not in str(error) and (
                "UB layout exceeds budget" not in str(error)
            ):
                raise
            return {"status": "rejected", "pass_us": elapsed / 1000}
        elapsed = perf_counter_ns() - start
    attrs = result["main"].attrs
    offsets = [int(attrs["address_map"][tile.data]) for tile in tiles]
    sizes = [int(attrs["size_map"][tile.data]) for tile in tiles]
    assert sizes == [size for _, _, size in intervals]
    assert all(offset >= 0 and offset % 32 == 0 for offset in offsets)
    ends = [offset + size for offset, size in zip(offsets, sizes)]
    for i, j in combinations(range(len(tiles)), 2):
        a, b, _ = intervals[i]
        c, d, _ = intervals[j]
        if max(a, c) <= min(b, d):
            assert ends[i] <= offsets[j] or ends[j] <= offsets[i], (intervals, offsets, i, j)
    peak = max(ends)
    assert peak >= bound
    if strategy in ("reuse", "compact", "search"):
        assert int(attrs["tl.ascend_ub_live_bytes"]) == bound
        assert int(attrs["tl.ascend_ub_bytes"]) == peak <= BUDGET
    result = {
        "status": "fits" if peak <= BUDGET else "overflow",
        "bytes": peak,
        "offsets": offsets,
        "pass_us": elapsed / 1000,
    }
    if path_steps:
        result["path_iterations"] = int(attrs["tl.ascend_ub_path_iterations"])
        assert 0 <= result["path_iterations"] <= path_steps
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--cases", type=int, default=400)
    parser.add_argument("--seed", type=int, default=3101)
    parser.add_argument("--tiles", nargs=2, type=int, default=(5, 12), metavar=("MIN", "MAX"))
    parser.add_argument(
        "--pressure",
        type=int,
        choices=(65, 80, 95, 100),
        help="Fix live-byte pressure instead of cycling through all four levels",
    )
    parser.add_argument(
        "--irregular", action="store_true", help="Group accesses and remove slack from rounding"
    )
    args = parser.parse_args()
    if args.cases <= 0:
        parser.error("--cases must be positive")
    if not 1 <= args.tiles[0] <= args.tiles[1] <= BUDGET * 65 // (100 * 32 * 16):
        parser.error("expected 1 <= MIN <= MAX with at least one 32-byte unit per weight")
    rng = random.Random(args.seed)
    records = Records(args.output)
    generator = generate_irregular if args.irregular else generate
    records.add(
        "metadata",
        budget=BUDGET,
        seed=args.seed,
        cases=args.cases,
        tiles=args.tiles,
        irregular=args.irregular,
        pressure=args.pressure,
    )
    fits = dict.fromkeys(STRATEGIES, 0)
    exact = dict.fromkeys(STRATEGIES, 0)
    for i in range(args.cases):
        pressure = args.pressure or (65, 80, 95, 100)[i % 4]
        events, intervals, bound = generator(rng, pressure, args.tiles)
        assert bound == max(
            sum(size for a, b, size in intervals if a <= t <= b) for t, _, _ in intervals
        )
        module, tiles = make_module(events, intervals)
        layouts = {}
        order = list(STRATEGIES)
        shift = i % len(order)
        for strategy in order[shift:] + order[:shift]:
            layout = evaluate(module, tiles, intervals, bound, strategy)
            layouts[strategy] = layout
            fits[strategy] += layout["status"] == "fits"
            exact[strategy] += layout.get("bytes") == bound
        if layouts["reuse"]["status"] == "fits":
            assert layouts["compact"]["bytes"] <= layouts["reuse"]["bytes"]
        if layouts["compact"]["status"] == "fits":
            assert layouts["search"]["offsets"] == layouts["compact"]["offsets"]
        records.add(
            "layout",
            index=i,
            pressure=pressure,
            intervals=intervals,
            lower_bound=bound,
            layouts=layouts,
        )
    print(f"{args.cases} layouts, fits={fits}, at lower bound={exact}")


if __name__ == "__main__":
    main()
