"""Prove the fixed-base cost of rejoining the split webs in the two course examples."""

import argparse
from collections import defaultdict
from itertools import combinations
import json

from audit_round3 import BUDGET, DATA, audit_page, read

# Two small, checkable certificates. Each pair must interfere somewhere,
# although all vertices need not occur together in any single instruction.
QWEN = "data gate half_ub rms scale scratch".split()
QUANT = "abs_max_xg gamma_1d gamma_bc gamma_fp1d in1_ub sq_acc tmp_fp32 tmp_ub xOut_fp32".split()


def segments(ops, origins):
    """Reproduce the existing planner's intervals before coalescing the webs."""
    refs, loops = defaultdict(set), defaultdict(list)
    for i, (phase, _, names) in enumerate(ops, 1):
        if phase:
            loops[phase].append(i)
        for name in names:
            refs[name].add(i)
    # Here every nontrivial loop is a positive static serial loop. Keep
    # tiles live across the entire body unless killed by their first use.
    for loop in loops.values():
        for name, touches in refs.items():
            inside = touches.intersection(loop)
            if not inside:
                continue
            _, op, args = ops[min(inside) - 1]
            dst = args[0] == name
            full = op in {"cast", "mul", "add", "div", "clamp", "round"}
            dma = op == "copy_gm_to_ub" and origins.get(name, name) in ("in0_ub", "in1_ub")
            if not (dst and (full or dma)):
                touches.update(loop)
    return {k: set(range(min(ids), max(ids) + 1)) for k, ids in refs.items()}


def check_layout(uses, size, address):
    assert uses.keys() == size.keys() == address.keys()
    assert all(v >= 0 and v % 32 == 0 for v in address.values())
    assert all(v > 0 and v % 32 == 0 for v in size.values())
    for a, b in combinations(uses, 2):
        if not uses[a].isdisjoint(uses[b]):
            assert address[a] + size[a] <= address[b] or address[b] + size[b] <= address[a], (a, b)
    return max(address[v] + size[v] for v in uses)


def prove(row, ops, clique):
    origins, buffers = row["origins"], row["buffers"]
    split = segments(ops, origins)
    size = {k: n for k, (_, n) in buffers.items()}
    address = {k: a for k, (a, _) in buffers.items()}
    assert check_layout(split, size, address) == row["peak"]
    live = max(sum(size[k] for k in split if i in split[k]) for i in range(1, len(ops) + 1))
    assert live == row["live"] == row["peak"]
    # Keep the same gaps and loop kills. Only tie each version to the
    # original variable's base, without charging twice for its storage.
    uses = defaultdict(set)
    for name, active in split.items():
        old = origins.get(name, name)
        assert size[name] == size[old] and uses[old].isdisjoint(active)
        uses[old].update(active)
    size = {name: size[name] for name in uses}
    assert len(clique) == len(set(clique)) and set(clique) <= uses.keys()
    for a, b in combinations(clique, 2):
        assert not uses[a].isdisjoint(uses[b]), (a, b)
    lower = sum(size[k] for k in clique)
    # A feasible layout matching this bound proves optimality in this
    # restricted model. No assumption that a greedy choice is optimal.
    fixed = {}
    for name in sorted(uses, key=lambda k: (-size[k], -max(uses[k]), k)):
        offset = 0
        for other in sorted(fixed, key=fixed.get):
            if uses[name].isdisjoint(uses[other]):
                continue
            if offset + size[name] <= fixed[other]:
                break
            offset = max(offset, fixed[other] + size[other])
        fixed[name] = offset
    assert check_layout(uses, size, fixed) == lower
    return dict(shape=row["shape"], single=lower, split=live, witness=fixed, clique=clique)


def audit():
    path = DATA / "addresses.html"
    audit_page(path)
    text = path.read_text().split('<script id="trace" type="application/json">')[1]
    traces = json.loads(text.split("</script>")[0])
    results = []
    for example, suite, arm, clique in (
        ("qwen", "qwen", "split", QWEN),
        ("quant", "dma", "dma", QUANT),
    ):
        template = traces[example][arm]
        for row in read(DATA / f"{suite}.jsonl"):
            if row.get("variant") != arm:
                continue
            assert row["origins"] == template["origins"]
            ops = template["ops"]
            if example == "quant" and row["shape"][1] == row["shape"][2]:
                # For a single tile the two serial loops are simplified away.
                ops = [[0, op, args] for _, op, args in ops]
            results.append(prove(row, ops, clique))
    assert len(results) == 16
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--witness", action="store_true", help="Print every fixed-base assignment")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Keep assertions enabled")
    for row in audit():
        if args.witness:
            print(json.dumps(row))
        else:
            print(
                row["shape"],
                row["single"],
                row["split"],
                "over" if row["single"] > BUDGET else "fits",
            )


if __name__ == "__main__":
    main()
