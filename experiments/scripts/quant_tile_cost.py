"""A transparent, opt-in ranking model for the aligned M300 add/RMSNorm/INT8 kernel.

Only compare scores for the same shape and policy. The shape-dependent
constant cancels when ranking. A fixed width preserves the reduction order.
"""

from itertools import combinations
import json
from math import isclose, sqrt
from statistics import mean, median

from round4_cases import BUDGET, read
from round4_timing import ALIGNMENT, VALIDATION, calibration, choices, previous, validation

FEATURES = ("reduction_elements", "row_operations", "tiles", "blocks")
POLICIES = ("r3", "axis0")


def features(tile):
    m, n, _, _, rows, width = tile.args[:6]
    # Each vector block has rows / 2 records. Two passes over the input,
    # one row sum and one row maximum. M*N work is fixed for a given shape.
    blocks = 2 * m // rows
    trips = n // width
    return 2 * m * width, 2 * m * trips, 2 * blocks * trips, blocks


def solve(matrix, y):
    """Small dense systems on standardized columns, with partial pivoting."""
    n = len(y)
    a = [list(row) + [v] for row, v in zip(matrix, y)]
    for i in range(n):
        pivot = max(range(i, n), key=lambda j: abs(a[j][i]))
        a[i], a[pivot] = a[pivot], a[i]
        if abs(a[i][i]) < 1e-10:
            return None
        a[i] = [x / a[i][i] for x in a[i]]
        for j in range(n):
            if j != i:
                a[j] = [x - a[j][i] * t for x, t in zip(a[j], a[i])]
    return [r[-1] for r in a]


def fit(x, y):
    """Nonnegative least squares with an intercept. Enumerate 16 active sets."""
    if len(x) != len(y) or len(x) < 5 or any(len(v) != 4 for v in x):
        raise ValueError("Expected at least five observations and four work counts")
    if not all(0 < t < float("inf") for t in y):
        raise ValueError("Expected finite, positive task durations")
    if not all(0 <= v < float("inf") for row in x for v in row):
        raise ValueError("Expected finite, nonnegative work counts")
    means = [mean(col) for col in zip(*x)]
    scale = [sqrt(sum((t - m) ** 2 for t in col)) or 1.0 for col, m in zip(zip(*x), means)]
    z = [[(v - m) / s for v, m, s in zip(row, means, scale)] for row in x]
    intercept = mean(y)
    best = None
    for size in range(5):
        for subset in combinations(range(4), size):
            matrix = [[sum(row[i] * row[j] for row in z) for j in subset] for i in subset]
            rhs = [sum(row[i] * (value - intercept) for row, value in zip(z, y)) for i in subset]
            values = solve(matrix, rhs)
            if values is None or any(v < 0 for v in values):
                continue
            weights = [0.0] * 4
            for i, value in zip(subset, values):
                weights[i] = value / scale[i]
            bias = intercept - sum(a * b for a, b in zip(means, weights))
            errors = [bias + sum(a * b for a, b in zip(row, weights)) - v for row, v in zip(x, y)]
            loss = sum(e * e for e in errors)
            if best is None or loss < best[0]:
                best = loss, weights, bias
    loss, weights, bias = best
    return dict(weights=weights, intercept_us=bias, rmse_us=sqrt(loss / len(x)))


def train(data):
    # This function takes only the calibration suite. No test timings or
    # per-shape performance constants are used in candidate generation.
    (case,) = data["cases"].values()
    models = {}
    for arm in POLICIES:
        selected = [t for t in calibration() if t.arm == arm]
        durations = [
            median(case[t.name][s]["us"] for s in ("profile", "profile2")) for t in selected
        ]
        models[arm] = fit([features(t) for t in selected], durations)
    return models


def _weights(model):
    weights = model["weights"]
    if len(weights) != len(FEATURES) or any(
        type(w) not in (int, float) or not 0 <= w < float("inf") for w in weights
    ):
        raise ValueError("Invalid cost weights")
    return weights


def load_models(path):
    """Load only fitted coefficients. Later lines contain validation decisions."""
    with path.open(encoding="utf-8") as stream:
        header = json.loads(stream.readline())
    if header.get("kind") != "run" or header.get("features") != list(FEATURES):
        raise ValueError("Unexpected calibration feature order")
    models = header["models"]
    if set(models) != set(POLICIES):
        raise ValueError("Unexpected calibration policies")
    for model in models.values():
        _weights(model)
    return models


def rank(model, candidates):
    weights = _weights(model)

    def order(t):
        return sum(a * b for a, b in zip(weights, features(t))), -t.args[4], t.width

    return sorted(candidates, key=order)


def ordered_tiles(models, m, n, arm, widths, *, width_preference="cost"):
    """Order a user-supplied set of aligned widths under one fixed policy."""
    if arm not in POLICIES:
        raise ValueError(f"Expected one of {POLICIES}")
    if width_preference not in ("cost", "multiple_of_64", "power_of_two"):
        raise ValueError(f"Unknown width preference: {width_preference!r}")
    if type(m) is not int or type(n) is not int or m <= 0 or n <= 0 or m % 16:
        raise ValueError("Use positive M and N with M divisible by 16")
    widths = tuple(dict.fromkeys(widths))
    if not widths or any(type(w) is not int or w < 64 or w % 32 or n % w for w in widths):
        raise ValueError("Use divisors of N that are multiples of 32 and at least 64")
    # The original MulAddDst reads both FP32 matrices sq_acc and xOut_fp32
    # at the same time. They cannot share an address. This necessary bound
    # also excludes giant FP32 reductions rejected before memory planning.
    candidates = [
        t for t in choices(m, n, arm, widths) if 2 * 4 * (t.args[4] // 2) * t.width <= BUDGET
    ]
    if not candidates:
        raise ValueError("The two simultaneous FP32 matrices alone exceed the M300 UB budget")
    ordered = rank(models[arm], candidates)
    # Stable ordering retains every legal fallback in cost order.
    if width_preference == "multiple_of_64":
        ordered.sort(key=lambda t: t.width % 64 != 0)
    elif width_preference == "power_of_two":
        ordered.sort(key=lambda t: (t.width & (t.width - 1)) != 0)
    return ordered


def alignment_predictions(models):
    """Freeze the follow-up choices before compiling or timing any candidate."""
    result = {}
    for (m, n), widths in ALIGNMENT.items():
        policies = {}
        for arm in POLICIES:
            ordered = ordered_tiles(models, m, n, arm, widths)
            preferred = ordered_tiles(models, m, n, arm, widths, width_preference="multiple_of_64")
            power = ordered_tiles(models, m, n, arm, widths, width_preference="power_of_two")
            row = {v.width: v.name for v in ordered if v.args[4] == m}
            assert set(widths) == row.keys() and ordered[0].args[4] == preferred[0].args[4] == m
            assert power[0].args[4] == m
            policies[arm] = dict(
                original=ordered[0].name,
                prefer_64=preferred[0].name,
                power_of_two=power[0].name,
                fixed_64=row.get(64),
                fixed_128=row.get(128),
            )
        result[f"align-{m}x{n}"] = policies
    return result


def rankings(models):
    for (m, n), widths in VALIDATION.items():
        case = f"test-{m}x{n}"
        prior = previous(m, n)
        yield case, "widest", [prior]
        for arm in POLICIES:
            yield case, arm, ordered_tiles(models, m, n, arm, widths)
            for width in widths:
                yield case, f"{arm}_w{width}", ordered_tiles(models, m, n, arm, [width])


def audit_selection(folder, groups):
    from audit_round4_timing import center, compare

    records = read(folder / "selection.jsonl")
    source = groups["calibration"]
    target = groups["validation"]
    assert records[0]["library"] == source["library"] == target["library"]
    assert records[0]["features"] == list(FEATURES)
    models = train(source)
    assert records[0]["models"].keys() == models.keys()
    for arm in POLICIES:
        fitted = records[0]["models"][arm]
        for field in ("intercept_us", "rmse_us"):
            assert isclose(fitted[field], models[arm][field], abs_tol=1e-10, rel_tol=1e-8)
        assert len(fitted["weights"]) == len(FEATURES)
        for a, b in zip(fitted["weights"], models[arm]["weights"]):
            assert isclose(a, b, abs_tol=1e-10, rel_tol=1e-8) and a >= 0
    expected = list(rankings(models))
    assert list(rankings(load_models(folder / "selection.jsonl"))) == expected
    assert len(records) == len(expected) + 2
    decisions, lowered = {}, {}
    for (case, policy, candidates), row in zip(expected, records[1:-1]):
        assert row["kind"] == "choice" and row["case"] == case and row["policy"] == policy
        rejected = row["rejected"]
        assert len(rejected) <= len(candidates)
        for arg, (name, attempted, live) in zip(candidates, rejected):
            assert arg.name == name and attempted >= live > BUDGET
            assert lowered.setdefault((case, name), (attempted, live)) == (attempted, live)
        fallback = len(rejected) == len(candidates)
        if fallback:
            # All candidates of a given width failed. select_round4 appends
            # the already verified global winner as a final sentinel.
            assert "_w" in policy
            name = decisions[case, candidates[0].arm]
            assert name not in {v.name for v in candidates}
        else:
            name = candidates[len(rejected)].name
        assert row["fallback"] is fallback
        assert row["name"] == name and 0 < row["live"] <= row["peak"] <= BUDGET
        layout = row["peak"], row["live"]
        assert lowered.setdefault((case, name), layout) == layout
        src, _, size = target["binaries"][case, name]
        assert size == row["peak"] and src == row["source"]
        decisions[case, policy] = None if fallback else name
    result = {}
    for (m, n), widths in VALIDATION.items():
        case = f"test-{m}x{n}"
        items = target["cases"][case]
        variants = validation(m, n, widths)
        for v in variants:
            assert v.name == decisions[case, f"{v.arm}_w{v.width}"]
        assert set(items) == {
            decisions[case, f"{arm}_w{width}"] for arm in POLICIES for width in widths
        } - {None}
        prior = decisions[case, "widest"]
        old = decisions[case, "r3"]
        new = decisions[case, "axis0"]
        fixed = decisions[case, f"axis0_w{previous(m, n).width}"]
        # Both calibration arms favored width 128. Compare with simply
        # keeping it for all six inputs, using the largest fitting row tile.
        constant = decisions[case, "axis0_w128"]
        constant_r3 = decisions[case, "r3_w128"]
        best = min(items, key=lambda name: center(items[name]))
        result[case] = dict(
            prior=prior,
            tuned_r3=old,
            tuned_axis0=new,
            fixed_width=fixed,
            constant_width=constant,
            constant_us=round(center(items[constant]), 3),
            best_measured=best,
            us=[round(center(items[k]), 3) for k in (prior, old, new, fixed, best)],
            vs_prior=compare(items[new], items[prior]),
            vs_tuned_r3=compare(items[new], items[old]),
            fixed_vs_prior=compare(items[fixed], items[prior]),
            vs_constant=compare(items[new], items[constant]),
            tuned_r3_vs_constant=compare(items[old], items[constant_r3]),
            gap_pct=round(100 * (center(items[new]) / center(items[best]) - 1), 3),
        )
    return dict(models=models, choices=result)


if __name__ == "__main__":
    raise SystemExit("Use select_round4.py to run the compiler or audit_round4_timing.py to replay")
