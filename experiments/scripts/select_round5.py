"""Select M300 UB rewrites and compatible row/column tiles without measuring a kernel."""

import argparse
from hashlib import sha256
from pathlib import Path
import random
from time import perf_counter_ns

import tilelang
from tilelang.engine.ascend_ub import UBTile, select_ub_tile

from bench_split_tiles import batched
from common import Records
from plan_round5 import flags, library, program
from round4_cases import lstm_args
from round4_timing import Variant, tile
from round5_cases import BUDGET, LABELS, cases
from round5_grid import order, order_tiles, read_grid
from scan_ub import EXAMPLES, load_example

_LSTM = load_example(EXAMPLES["lstm"][0])


@tilelang.jit(out_idx=[], pass_configs=_LSTM.PASS_CONFIGS_LSTM)
def lstm_vector(h: int, dtype: str, half: bool):
    """Keep the existing 16-row gate layout and public 13-buffer interface."""
    return program(Variant("lstm", "r3", lstm_args(h, dtype), half))[0]


def choose_quant_tile(
    m: int,
    n: int,
    widths,
    *,
    rows=(128, 64, 32, 16),
    mode="strict",
    arm="balanced",
    width_preference="power_of_two",
    budget=BUDGET,
) -> UBTile:
    """Choose an aligned M300 fused add, RMSNorm and INT8 tile.

    In strict mode supply exactly the original column width. Multiple widths
    require explicit mode="relaxed": changing W changes reduction ordering.
    Restrict widths and row counts only by sizes and a necessary live bound.
    Each remaining candidate is subject to the real memory planner and codegen.
    """
    if type(m) is not int or type(n) is not int or m <= 0 or n <= 0 or m % 16:
        raise ValueError("Expected positive sizes and a multiple of 16 rows")
    rows = tuple(dict.fromkeys(rows))
    widths = tuple(dict.fromkeys(widths))
    if not widths or any(type(w) is not int or w < 64 or w % 32 or n % w for w in widths):
        raise ValueError("Each width must divide N and be a multiple of 32 of at least 64")
    if mode not in ("strict", "relaxed") or (mode == "strict" and len(widths) != 1):
        raise ValueError("Supply one existing width or explicitly enable relaxed reductions")
    if not rows or any(type(r) is not int or r not in (16, 32, 64, 128) for r in rows):
        raise ValueError("Supported row counts are 16, 32, 64 and 128")
    if type(budget) is not int or budget % 32 or not 0 < budget <= BUDGET:
        raise ValueError("Invalid M300 budget")
    if arm not in LABELS.values():
        raise ValueError(f"Unknown controller: {arm}")
    # MulAddDst simultaneously reads two distinct (R/2) x W FP32 matrices.
    candidates = [
        tile(m, n, arm, r, w) for w in widths for r in rows if not m % r and 4 * r * w <= budget
    ]
    if not candidates:
        raise ValueError("No divisible row count satisfies the two-matrix UB lower bound")
    sequence = order_tiles(candidates, width_preference)
    args = [(m, n, v.width, v.args[4]) for v in sequence]
    return select_ub_tile(
        batched, args, budget=budget, pass_configs=flags({"tl.ascend_auto_sync": True}, arm, budget)
    )


def choose_lstm_tile(h: int, dtype: str, *, arm="balanced", budget=BUDGET) -> UBTile:
    """Select a single-launch full or half row for 16 rows without projection."""
    if type(h) is not int or h < 64 or h % 64 or dtype not in ("float", "float16"):
        raise ValueError("Use FP32 (float) or float16 with H a positive multiple of 64")
    if arm not in LABELS.values():
        raise ValueError(f"Unknown controller: {arm}")
    choices = [(h, dtype, False), (h, dtype, True)]
    return select_ub_tile(
        lstm_vector,
        choices,
        budget=budget,
        pass_configs=flags({"tl.ascend_auto_sync": True}, arm, budget),
    )


def select_one(tag, vs, arm):
    if tag == "hidden":
        return choose_lstm_tile(vs[0].args[1], vs[0].args[-1], arm=arm)
    return choose_quant_tile(
        *vs[0].args[:2],
        [v.width for v in vs],
        rows=[v.args[4] for v in vs],
        mode="relaxed" if tag == "width" else "strict",
        arm=arm,
    )


def identity(tile):
    return tile.args, tile.source_sha256, tile.peak, tile.live, tile.rejected


def verify(folder):
    lib, groups = read_grid(folder)
    assert lib == library()
    records = Records(folder / "selected.jsonl")
    seed, repeats = 5381, 5
    rng = random.Random(seed)
    records.add(
        "run",
        library=lib,
        grid=sha256((folder / "grid.jsonl").read_bytes()).hexdigest(),
        seed=seed,
        repeats=repeats,
    )
    for tag in ("rows", "hidden", "width"):
        for case, vs in cases(tag):
            entry = groups[tag][case]
            m, n = vs[0].args[:2]
            checked = {}
            for letter, arm in LABELS.items():
                chosen = select_one(tag, vs, arm)
                checked[arm] = identity(chosen)
                name = entry["picks"][letter]
                item = entry["selected"][name]
                assert (chosen.source_sha256, chosen.peak, chosen.live) == (
                    item["source"],
                    item["peak"],
                    item["live"],
                )
                expected = []
                for v in order(tag, vs):
                    plan = entry["rows"][v.name][arm]
                    args = (
                        (v.args[1], v.args[-1], v.half)
                        if tag == "hidden"
                        else (m, n, v.width, v.args[4])
                    )
                    if plan["status"] == "fits":
                        assert chosen.args == args
                        break
                    expected.append((args, plan["attempted"], plan["live"]))
                assert list(chosen.rejected) == expected, (case, letter, chosen, expected)
                records.add(
                    "select",
                    suite=tag,
                    case=case,
                    arm=arm,
                    name=name,
                    args=chosen.args,
                    peak=chosen.peak,
                    live=chosen.live,
                    source=chosen.source_sha256,
                    rejected=chosen.rejected,
                )
                del chosen
            times = []
            for _ in range(repeats):
                sample = {}
                for arm in rng.sample(tuple(LABELS.values()), len(LABELS)):
                    start = perf_counter_ns()
                    chosen = select_one(tag, vs, arm)
                    sample[arm] = perf_counter_ns() - start
                    assert identity(chosen) == checked[arm]
                    del chosen
                times.append(sample)
            records.add("select_times", suite=tag, case=case, times_ns=times)
            print(tag, case, "verified", flush=True)
    records.add("end")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Keep assertions enabled")
    verify(args.folder)
