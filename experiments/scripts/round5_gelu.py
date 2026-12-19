"""Offline last-use and occupied-byte reconstruction for the original BERT GELU graphs."""

from collections import defaultdict
from itertools import combinations

from audit_round5_plans import signature, valid
from round4_cases import read

# Positions refer to inputs in the original instruction, in left-to-right order.
ALIAS_SOURCE = {"add": 0, "div": 0, "mul": 1, "muls": 0, "exp": 0}


def lifetimes(record):
    trace = record["trace"]
    buffers = trace["buffers"]
    ops = trace["ops"]
    assert not trace["origins"]
    touches = defaultdict(list)
    barriers = set()
    for step, (phase, op, mask) in enumerate(ops, 1):
        assert phase == 0
        if op == "pipe_barrier":
            assert not mask
            barriers.add(step)
        else:
            assert mask
        for name, access in mask.items():
            assert access in (1, 2, 3)
            if not touches[name]:
                assert access == 2
            touches[name].append(step)
    assert record["barriers"] == ["ALL"] * len(barriers)
    assert touches.keys() == buffers.keys()
    ranges = {k: [v[0], v[-1]] for k, v in touches.items()}
    edges = {}
    # Check physical interference independently of compiler group identifiers.
    for left, right in combinations(touches, 2):
        lo, n = buffers[left]
        hi, m = buffers[right]
        if lo + n <= hi or hi + m <= lo:
            continue
        a, b = ranges[left]
        c, d = ranges[right]
        if b < c or d < a:
            continue
        # A legal collision is one full, simultaneous transfer at a single statement.
        assert lo == hi and n == m and b == c and a < c and c - 1 in barriers
        _, op, mask = ops[c - 1]
        assert op in ALIAS_SOURCE and mask[right] == 2 and mask[left] == 1
        reads = [k for k, v in mask.items() if v & 1]
        assert reads[ALIAS_SOURCE[op]] == left
        assert c not in edges
        edges[c] = (left, right)
    assert len(edges) == record["merged"]
    use = []
    for step in range(1, len(ops) + 1):
        live = [k for k, (a, b) in ranges.items() if a <= step <= b]
        occupied = {tuple(buffers[k]) for k in live}
        use.append(sum(size for _, size in occupied))
    assert max(use) == trace["live"] == record["live"]
    assert max(x + n for x, n in buffers.values()) == trace["peak"] == record["peak"]
    return dict(ranges=ranges, edges=edges, usage=use)


def check_traces(root, lib):
    data = read(root / "traces.jsonl")
    assert data[0]["library"] == lib
    controls = [r for r in read(root / "models.jsonl") if r.get("factory") == "bias_gelu"]
    assert len(data) - 2 == len(controls) == 2
    result = {}
    for row, model in zip(data[1:-1], controls):
        assert row["kind"] == "gelu" and row["args"] == model["args"]
        n = row["args"][-1]
        limits = [10 * n - 32, 10 * n, 12 * n - 32, 12 * n]
        assert list(map(int, row["budgets"])) == limits
        refused, tight, between, full = row["budgets"].values()
        for plan in row["budgets"].values():
            if plan["status"] == "fits":
                valid(plan)
        assert refused == dict(status="capacity", attempted=10 * n, live=10 * n)
        assert (
            tight == between and tight["decision"] == "coalesce" and tight["reason"] == "pressure"
        )
        assert tight["merged"] == 6 and full["merged"] == 0 and full["decision"] == "keep"
        assert tight["trace"]["ops"] == full["trace"]["ops"]
        for p, label in ((tight, "coalesce"), (full, "r3")):
            old = model["plans"][label]
            assert signature(p) == signature(old)
            assert p["trace"]["buffers"] == {
                k: [offset, count] for k, offset, count in old["addresses"]
            }
        base, chosen = lifetimes(full), lifetimes(tight)
        assert base["ranges"] == chosen["ranges"]
        # The initial cast has three live values; no permitted edge can overlap here.
        trace = tight["trace"]
        index = next(i for i, (_, op, _) in enumerate(trace["ops"], 1) if op == "cast")
        cast = [k for k, (a, b) in chosen["ranges"].items() if a <= index <= b]
        assert set(cast) == {"inp_half", "raw", "b"}
        assert index not in chosen["edges"] and chosen["usage"][index - 1] == 10 * n
        result[str(n)] = dict(
            base=full["peak"],
            merged=tight["peak"],
            cast_step=index,
            saved=full["peak"] - tight["peak"],
            aliases=chosen["edges"],
        )
    return result
