"""Rank candidate tiles from the calibration profile, then lower until the first fit."""

import argparse
from hashlib import sha256
from pathlib import Path

import tilelang
from tilelang.engine.ascend_ub import select_ub_tile

from audit_round4_timing import summary
from bench_split_tiles import batched
from common import Records
from quant_tile_cost import FEATURES, POLICIES, load_models, ordered_tiles, rankings, train
from round4_cases import ARMS, BASE, BUDGET, DATA
from round4_timing import suite


def select(candidates):
    flags = {
        "tl.ascend_auto_sync": True,
        "tl.ascend_ub_loop_reuse": True,
        "tl.ascend_ub_strategy": "compact",
        **BASE,
        **ARMS[candidates[0].arm],
    }
    args = [(v.args[0], v.args[1], v.width, v.args[4]) for v in candidates]
    tile = select_ub_tile(batched, args, budget=BUDGET, pass_configs=flags)
    count = len(tile.rejected)
    assert tile.args == args[count] and [item[0] for item in tile.rejected] == args[:count]
    return (
        tile,
        candidates[count],
        [(v.name, attempted, live) for v, (_, attempted, live) in zip(candidates, tile.rejected)],
    )


def choose_quant_tile(m, n, widths, *, arm, folder=DATA, width_preference="cost"):
    """Return a compilable UBTile for one aligned M300 kernel.

    Use a single allowed width to preserve the existing reduction order.
    Optional width_preference values "multiple_of_64" and "power_of_two"
    try those widths first and retain every remaining fallback in cost order.
    The profile only determines ordering. select_ub_tile checks each actual
    specialization on the local compiler, independent of the archived build.
    """
    path = Path(folder) / "selection.jsonl"
    models = load_models(path) if path.is_file() else train(summary(path.parent, "calibration"))
    candidates = ordered_tiles(models, m, n, arm, widths, width_preference=width_preference)
    return select(candidates)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Keep assertions enabled")
    source = summary(args.folder, "calibration")
    assert sha256(Path(tilelang._LIB_PATH).read_bytes()).hexdigest() == source["library"]
    models = train(source)
    print(models)
    out = Records(args.folder / "selection.jsonl")
    out.add("run", library=source["library"], features=FEATURES, models=models)
    winners = {}
    feasible = set()
    for case, policy, candidates in rankings(models):
        # Preserve the compiler's exact failure details even when a whole
        # width is infeasible. No exception is reclassified by this script.
        backup = winners.get((case, candidates[0].arm))
        attempts = candidates + ([backup] if backup and backup not in candidates else [])
        tile, winner, rejected = select(attempts)
        if policy in POLICIES:
            winners[case, policy] = winner
        if "_w" in policy and winner in candidates:
            feasible.add((case, winner.name))
        out.add(
            "choice",
            case=case,
            policy=policy,
            name=winner.name,
            fallback=winner not in candidates,
            peak=tile.peak,
            live=tile.live,
            rejected=rejected,
            source=tile.source_sha256,
        )
        print(case, policy, winner.name, tile.peak, len(rejected))
    grid = {(case, v.name) for case, variants in suite("validation").items() for v in variants}
    assert grid == feasible, (grid - feasible, feasible - grid)
    out.add("end")


if __name__ == "__main__":
    main()
