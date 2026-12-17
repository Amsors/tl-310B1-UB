"""Replay search on fragmented stress inputs and compare two equal attempt budgets."""

import argparse
from bisect import insort
from itertools import combinations
import json
from pathlib import Path
import random
from statistics import mean, median, quantiles


def placements(intervals, budget, initial, rotate):
    """Yield one first-fit attempt at a time, preserving state across batches."""
    order = list(initial)
    step = 0
    while True:
        busy = []
        offsets = [0] * len(order)
        for k, i in enumerate(order):
            a, b, size = intervals[i]
            pos = 0
            for left, right, start, end in busy:
                if pos + size <= left:
                    break
                if b >= start and a <= end:
                    pos = max(pos, right)
            if pos + size > budget:
                break
            insort(busy, (pos, pos + size, a, b))
            offsets[i] = pos
        else:
            yield offsets
            return
        # The generator guarantees all individual tiles fit, without pinned addresses.
        assert k > 0
        yield None
        if rotate:
            order.insert(step % k, order.pop(k))
        else:
            j = k - 1 - step % k
            order[k], order[j] = order[j], order[k]
        step += 1


def replay(intervals: list, budget: int, alternate: bool, *, scale: bool = False):
    starts = sorted(range(len(intervals)), key=lambda i: intervals[i][0])
    sizes = sorted(starts, key=lambda i: -intervals[i][2])
    pressure = [
        sum(size for a, b, size in intervals if a <= end and b >= start)
        for start, end, _ in intervals
    ]
    hard = sorted(sizes, key=lambda i: -pressure[i])
    ends = sorted(hard, key=lambda i: intervals[i][1])
    if alternate:
        # Round-robin, 9 rounds x 8 independent sequences x 32 attempts.
        # The first two sequences start with the compiler's two orders.
        batches = [
            (placements(intervals, budget, order, (i + flip) % 2 == 1), 32)
            for flip in (0, 1)
            for i, order in enumerate((hard, ends, sizes, starts))
        ] * 9
    else:
        n = max(len(intervals), 32) if scale else 32
        batches = [
            (placements(intervals, budget, hard, False), 2048 * 32**2 // n**2),
            (placements(intervals, budget, ends, True), 256 * 32**2 // n**2),
        ]

    attempts = 0
    for sequence, count in batches:
        for _ in range(count):
            attempts += 1
            offsets = next(sequence)
            if offsets is not None:
                return attempts, offsets
    assert attempts == sum(count for _, count in batches)
    return attempts, None


def validate(intervals, offsets, budget):
    for pos, (_, _, size) in zip(offsets, intervals, strict=True):
        assert 0 <= pos <= budget - size and pos % 32 == 0
    for i, j in combinations(range(len(intervals)), 2):
        a, b, width = intervals[i]
        x, y, height = intervals[j]
        if a <= y and b >= x:
            assert offsets[i] + width <= offsets[j] or offsets[j] + height <= offsets[i]


def time_repairs(inputs: list[Path], output: Path, repeats: int, path_steps: int) -> None:
    """Regenerate the original TIR and time only cases that entered bounded repair."""
    from common import Records
    from stress_ub import BUDGET, evaluate, generate, generate_irregular, make_module

    records = Records(output)
    records.add("metadata", repeats=repeats, budget=BUDGET, path_steps=path_steps)
    for path in inputs:
        times = {"fits": [], "rejected": []}
        with path.open(encoding="utf-8") as source:
            meta = json.loads(next(source))
            assert meta["budget"] == BUDGET
            rng = random.Random(meta["seed"])
            generator = generate_irregular if meta.get("irregular") else generate
            count = 0
            for row in map(json.loads, source):
                assert row["index"] == count
                count += 1
                events, intervals, bound = generator(rng, row["pressure"], meta["tiles"])
                assert (
                    list(map(list, intervals)) == row["intervals"] and bound == row["lower_bound"]
                )
                if row["layouts"]["compact"]["status"] == "fits" or bound > BUDGET:
                    continue
                expected = row["layouts"]["search"]
                if path_steps and expected["status"] == "fits":
                    continue
                module, tiles = make_module(events, intervals)
                samples = []
                for rep in range(repeats + 1):
                    layout = evaluate(
                        module, tiles, intervals, bound, "search", path_steps=path_steps
                    )
                    if path_steps and rep == 0:
                        expected = layout
                        if layout["status"] == "fits":
                            assert layout["path_iterations"] > 0
                    assert layout["status"] == expected["status"]
                    assert layout.get("offsets") == expected.get("offsets")
                    assert layout.get("path_iterations") == expected.get("path_iterations")
                    if rep:
                        samples.append(layout["pass_us"])
                times[layout["status"]].append(median(samples))
                records.add(
                    "repair",
                    seed=meta["seed"],
                    index=row["index"],
                    status=layout["status"],
                    samples_us=samples,
                    offsets=layout.get("offsets"),
                    path_iterations=layout.get("path_iterations"),
                    peak=layout.get("bytes"),
                )
            assert count == meta["cases"], "Incomplete stress results"
        for status, values in times.items():
            if values:
                p95 = (
                    quantiles(values, n=100, method="inclusive")[94]
                    if len(values) > 1
                    else values[0]
                )
                print(
                    path.name,
                    status,
                    len(values),
                    "median/p95/max us",
                    median(values),
                    p95,
                    max(values),
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="JSONL generated by stress_ub.py")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--time-repairs",
        type=Path,
        help="Time the compiler on repair cases instead of Python replay",
    )
    mode.add_argument(
        "--beyond-limit",
        type=Path,
        help="Compare scaled and full attempt budgets on cases with more than 32 tiles",
    )
    parser.add_argument(
        "--repeats", type=int, default=7, help="Timed calls per repair after warmup"
    )
    parser.add_argument(
        "--path-steps",
        type=int,
        default=0,
        help="With --time-repairs, retry search failures using this many critical path steps",
    )
    args = parser.parse_args()
    if args.path_steps and (not args.time_repairs or not 1 <= args.path_steps <= 262144):
        parser.error("--path-steps requires --time-repairs and must be between 1 and 262144")
    if args.time_repairs:
        if args.repeats < 1:
            parser.error("--repeats must be positive")
        time_repairs(args.inputs, args.time_repairs, args.repeats, args.path_steps)
        return
    output = None
    if args.beyond_limit:
        from common import Records

        output = Records(args.beyond_limit)
        output.add("metadata", min_tiles=33, max_attempts=2304)
    labels = ("compiler", "uncapped", "alternate") if output else ("compiler", "alternate")
    results = {label: [] for label in labels}
    for path in args.inputs:
        gained, lost = [], []
        with path.open(encoding="utf-8") as source:
            meta = json.loads(next(source))
            count = 0
            for row in map(json.loads, source):
                count += 1
                tiles = row["intervals"]
                if (
                    row["layouts"]["compact"]["status"] == "fits"
                    or (len(tiles) > 32) != bool(output)
                    or row["lower_bound"] > meta["budget"]
                ):
                    continue
                original = row["layouts"]["search"].get("offsets")
                candidate = {}
                for label in results:
                    attempts, offsets = replay(
                        tiles, meta["budget"], label == "alternate", scale=label == "compiler"
                    )
                    if offsets is not None:
                        validate(tiles, offsets, meta["budget"])
                    results[label].append((attempts, offsets is not None))
                    candidate[label] = dict(attempts=attempts, offsets=offsets)
                    if label == "compiler":
                        assert offsets == original, (path, row["index"])
                    elif label == "uncapped":
                        # Compare the alternative order at equal unscaled cost.
                        original = offsets
                    elif bool(offsets) != bool(original):
                        (gained if offsets else lost).append(row["index"])
                if output:
                    output.add("offline", seed=meta["seed"], index=row["index"], **candidate)
            assert count == meta["cases"], "Incomplete stress results"
        print(path.name, "gained", gained, "lost", lost)
    for label, records in results.items():
        if records:
            steps = [n for n, _ in records]
            print(label, len(steps), "mean", round(mean(steps), 2), "median", median(steps))
            print(
                {
                    limit: sum(n <= limit and ok for n, ok in records)
                    for limit in (8, 32, 128, 256, 512, 1024, 2048, 2304)
                }
            )


if __name__ == "__main__":
    main()
