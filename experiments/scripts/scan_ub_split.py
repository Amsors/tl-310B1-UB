"""Paired static scans for UB live-range splitting on unmodified operator code."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import tilelang

from bench_quant_loop import single_vector
from bench_ub_split import DMA, SPLIT, check_plan
from common import EXPERIMENTS, Records
from scan_ub import EXAMPLES, capture_input, example, plan, shapes, verify
from stress_ub import BUDGET


def compact_stats(result: dict) -> dict:
    return {k: v for k, v in result.items() if k != "buffers"}


def same_layout(old: dict, new: dict) -> None:
    """Compare address maps too, ignoring only extra verification fields."""
    for key in ("status", "buffers", "peak", "live", "attempted", "error"):
        assert old.get(key) == new.get(key), (key, old, new)


def inspect(
    records: Records, group: str, family: str, args: tuple, dma: bool, reference=None
) -> tuple:
    prim, cfg = example(family, args)
    if group != "examples":
        prim = single_vector(prim)
    before, _ = capture_input(prim, cfg)
    base = plan(before, cfg, "loop")
    enabled = {**cfg, SPLIT: True}
    if dma:
        enabled[DMA] = True
    if base["status"] == "error":
        # The pre-existing fixed address conflict must stay visible.
        assert family == "flash" and "Overlapping fixed UB buffers" in base["error"]
        candidate = plan(before, enabled, "loop")
        same_layout(base, candidate)
    else:
        assert base["status"] in ("fits", "capacity", "fragmented"), base
        candidate = check_plan(before, enabled, "loop")
        if base["status"] == "fits":
            assert candidate["status"] == "fits" and candidate["peak"] <= base["peak"]
        if candidate.get("origins"):
            assert candidate["peak"] < base.get("peak", base.get("attempted"))
            verify(prim, enabled, "loop", BUDGET, candidate)
        elif candidate["status"] == "fits":
            same_layout(base, candidate)
        else:
            assert candidate["attempted"] <= base["attempted"]
    if reference is not None:
        same_layout(reference["original"], base)
    if reference is not None and not dma:
        manual = reference["manual"]
        assert candidate["status"] == manual["status"]
        for k in ("peak", "live", "attempted"):
            assert candidate.get(k) == manual.get(k), (args, k, manual, candidate)
        if candidate["status"] == "fits":
            rename = {"tmp_fp32_ubv1": "tmp_product", "tmp_fp32_ubv2": "tmp_second"}
            remapped = {rename.get(v, v): addr for v, addr in candidate["buffers"].items()}
            assert remapped == manual["buffers"]
    records.add(
        "layout",
        group=group,
        family=family,
        args=args,
        original=compact_stats(base),
        split=compact_stats(candidate),
    )
    return base["status"], candidate["status"], bool(candidate.get("origins"))


def survey(output: Path, dma: bool = False) -> None:
    records = Records(output)
    records.add(
        "run",
        platform="M300",
        strategy="loop",
        dma=dma,
        budget=BUDGET,
        library_sha256=sha256(Path(tilelang._LIB_PATH).read_bytes()).hexdigest(),
    )
    tally = Counter()
    manual = EXPERIMENTS / "research" / "quant.jsonl"
    for row in map(json.loads, manual.read_text().splitlines()):
        if row["kind"] == "layout":
            pair = inspect(records, "replay", "quant_norm", tuple(row["args"]), dma, row)
            tally["replay", *pair] += 1
    print(tally, flush=True)
    for family in EXAMPLES:
        for args in shapes(family):
            tally["examples", *inspect(records, "examples", family, args, dma)] += 1
        print(family, tally, flush=True)
    # Three trips, extra widths and a new row count outside the paired replay.
    for m in (16, 32, 64):
        for width in range(64, 1025, 32):
            args = (m, 3 * width, m, 3 * width, m, width, 1e-6, "float16")
            tally["extra", *inspect(records, "extra", "quant_norm", args, dma)] += 1
    print(tally, flush=True)
    records.add("end", cases=sum(tally.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dma", action="store_true", help="Also try splitting 2D FP16 input loads")
    arguments = parser.parse_args()
    if not __debug__:
        parser.error("Keep assertions enabled")
    survey(arguments.output, arguments.dma)
