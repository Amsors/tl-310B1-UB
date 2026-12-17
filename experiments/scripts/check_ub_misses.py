"""Check rejected layouts using SciPy MILP or a separate offline witness finder."""

import argparse
from itertools import combinations
import json
from math import gcd
from pathlib import Path
import subprocess
from time import perf_counter

from common import Records
from replay_ub_search import validate


def solve(intervals: list, budget: int, seconds: float) -> dict:
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp

    # Round every start down to a multiple of the GCD. Since every required
    # separation is also a multiple, the same address ordering remains valid.
    unit = gcd(*(size for _, _, size in intervals))
    assert unit > 0 and unit % 32 == 0
    capacity = budget // unit
    widths = np.array([size // unit for _, _, size in intervals])
    n = len(widths)
    edges = [
        (i, j)
        for i, j in combinations(range(n), 2)
        if max(intervals[i][0], intervals[j][0]) <= min(intervals[i][1], intervals[j][1])
    ]
    # One integer start per tile and a binary order choice per conflicting pair.
    variables = n + len(edges)
    upper = np.r_[capacity - widths, np.ones(len(edges))]
    # Reflection about the center gives an equivalent solution.
    largest = widths.argmax()
    upper[largest] //= 2
    rows = np.zeros((len(edges), variables))
    lower_gap, upper_gap = np.empty(len(edges)), np.empty(len(edges))
    for k, (i, j) in enumerate(edges):
        rows[k, i], rows[k, j], rows[k, n + k] = 1, -1, -capacity
        lower_gap[k], upper_gap[k] = widths[j] - capacity, -widths[i]

    start = perf_counter()
    result = milp(
        np.zeros(variables),
        integrality=np.ones(variables),
        bounds=Bounds(np.zeros(variables), upper),
        constraints=LinearConstraint(rows, lower_gap, upper_gap),
        options={"time_limit": seconds},
    )
    elapsed = perf_counter() - start
    if result.x is None:
        return dict(status="infeasible" if result.status == 2 else "unknown", seconds=elapsed)
    offsets = np.rint(result.x[:n]).astype(int) * unit
    ends = offsets + widths * unit
    assert min(offsets) >= 0 and max(ends) <= budget
    for i, j in edges:
        assert ends[i] <= offsets[j] or ends[j] <= offsets[i]
    return dict(status="fits", offsets=offsets.tolist(), bytes=int(max(ends)), seconds=elapsed)


def find_witness(intervals: list, budget: int, seconds: float, finder: Path) -> dict:
    """Try seeded reordering, then reserve the most heavily overlapping tiles first."""
    if not 1 <= len(intervals) <= 64:
        raise ValueError("The offline finder supports 1 to 64 buffers")
    start = perf_counter()
    ids = list(range(len(intervals)))
    pressure = [
        sum(size for a, b, size in intervals if a <= end and b >= begin)
        for begin, end, _ in intervals
    ]
    order = sorted(ids, key=lambda i: (-pressure[i], -intervals[i][2], intervals[i][0]))
    attempts = 0
    for pinned in range(min(9, len(ids))):
        head = order[:pinned]
        tail = order[pinned:] if pinned else ids
        base = sum(intervals[i][2] for i in head)
        # Reserve the entire prefix even outside the pinned tiles' lifetimes.
        lower = max(
            sum(intervals[i][2] for i in tail if intervals[i][0] <= t <= intervals[i][1])
            for t, _, _ in intervals
        )
        if base + lower > budget:
            break
        for seed in [3101] if pinned else [3101, 1729]:
            cap = 1 << (20 if pinned else 18)
            fields = [len(tail), budget - base, cap, seed]
            fields.extend(x for i in tail for x in intervals[i])
            remaining = seconds - (perf_counter() - start)
            if remaining <= 0:
                return dict(status="unknown", seconds=perf_counter() - start)
            try:
                data = subprocess.check_output(
                    [str(finder)], input=" ".join(map(str, fields)), text=True, timeout=remaining
                )
            except subprocess.TimeoutExpired:
                return dict(status="unknown", seconds=perf_counter() - start)
            tried, *positions = map(int, data.split())
            attempts += tried
            if not positions:
                continue
            offsets = [0] * len(ids)
            cursor = 0
            for i in head:
                offsets[i] = cursor
                cursor += intervals[i][2]
            for i, pos in zip(tail, positions, strict=True):
                offsets[i] = base + pos
            validate(intervals, offsets, budget)
            peak = max(offsets[i] + intervals[i][2] for i in ids)
            return dict(
                status="fits",
                offsets=offsets,
                bytes=peak,
                seed=seed,
                pinned=pinned,
                attempts=attempts,
                seconds=perf_counter() - start,
            )
    return dict(status="unknown", attempts=attempts, seconds=perf_counter() - start)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSONL from stress_ub.py")
    parser.add_argument("output", type=Path)
    parser.add_argument("--strategy", default="search")
    parser.add_argument("--finder", type=Path, help="Compiled find_ub_layout.cc instead of SciPy")
    parser.add_argument("--seconds", type=float, default=30, help="Time limit per layout")
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("--seconds must be positive")
    if args.finder:
        info = {"finder": args.finder.name}
    else:
        import scipy

        info = {"scipy": scipy.__version__}
    with args.input.open(encoding="utf-8") as source:
        metadata = json.loads(next(source))
        records = Records(args.output)
        records.add(
            "metadata", source=metadata, strategy=args.strategy, seconds=args.seconds, **info
        )
        for row in map(json.loads, source):
            if row["layouts"][args.strategy]["status"] == "fits":
                continue
            inputs = row["intervals"], metadata["budget"], args.seconds
            result = find_witness(*inputs, args.finder.resolve()) if args.finder else solve(*inputs)
            records.add("witness", index=row["index"], lower_bound=row["lower_bound"], **result)
            print(row["index"], result["status"], result.get("bytes"), flush=True)


if __name__ == "__main__":
    main()
