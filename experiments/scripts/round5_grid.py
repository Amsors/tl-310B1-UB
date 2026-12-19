"""Round-five tile ranking and deterministic aliases, usable without TileLang."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from quant_tile_cost import load_models, rank
from round4_cases import read
from round5_cases import AUTOMATIC, BUDGET, LABELS, POLICY, R4, REFERENCES, SUITES, cases
from round5_split import ARMS as SPLIT_ARMS, protocol, split_cases

ALL = REFERENCES + AUTOMATIC
SELECTION = R4 / "selection.jsonl"
TUNING = ("cost", "multiple_of_64", "power_of_two")


def manifest():
    return dict(
        arms=ALL,
        policy=POLICY,
        budget=BUDGET,
        calibration=sha256(SELECTION.read_bytes()).hexdigest(),
        workload=sha256(Path(__file__).with_name("round5_cases.py").read_bytes()).hexdigest(),
    )


def order_tiles(tiles, preference="power_of_two", model="r3"):
    if preference not in TUNING:
        raise ValueError(preference)
    if model not in ("axis0", "r3"):
        raise ValueError(model)
    scores = load_models(SELECTION)[model]
    result = rank(scores, tiles)
    if preference == "power_of_two":
        result.sort(key=lambda t: bool(t.width & (t.width - 1)))
    if preference == "multiple_of_64":
        result.sort(key=lambda t: t.width % 64 != 0)
    return result


def order(tag, group, preference="power_of_two", model="r3"):
    return order_tiles(group, preference, model) if tag == "width" else group


def aliases(group, rows):
    """Compile identical source once per matching ABI. Prefer an actual controller build."""
    seen, variants, names = {}, [], {}
    for v in group:
        entry = rows[v.name]
        for arm in ("balanced", "capacity", *REFERENCES):
            item = entry[arm]
            if item["status"] != "fits":
                continue
            source = item["source"]
            if source not in seen:
                rep = replace(v, arm=arm)
                variants.append(rep)
                seen[source] = rep
            rep = seen[source]
            assert rep.kernel_args == v.kernel_args and rep.half == v.half
            names[v.name, arm] = rep.name
    assert len({v.name for v in variants}) == len(variants)
    return variants, names


def predictions(tag, group, rows):
    variants, names = aliases(group, rows)

    def pick(arm, ordered):
        return next((names[v.name, arm] for v in ordered if (v.name, arm) in names), None)

    sequence = order(tag, group)
    picks = {key: pick(arm, sequence) for key, arm in LABELS.items()}
    assert all(picks.values())
    if tag == "width":
        for pref in TUNING:
            picks[pref] = pick("balanced", order(tag, group, pref))
        picks["tuned_axis0"] = pick("axis0", order(tag, group, "cost", "axis0"))
        picks["tuned_r3"] = pick("r3", order(tag, group, "cost"))
        for width in (64, 128):
            picks[f"fixed_{width}"] = pick("balanced", [v for v in group if v.width == width])
    return variants, picks


def read_grid(folder):
    records = read(Path(folder) / "grid.jsonl")
    row = records[0]
    for field, value in manifest().items():
        assert row[field] == (list(value) if isinstance(value, tuple) else value)
    stream = iter(records[1:-1])
    groups = {}
    for tag in SUITES:
        items = {}
        for key, group in cases(tag):
            data = next(stream)
            assert data["kind"] == "case" and (data["suite"], data["case"]) == (tag, key)
            rows = data["plans"]
            assert list(rows) == [v.name for v in group]
            assert all(tuple(t) == ALL for t in rows.values())
            variants, picks = predictions(tag, group, rows)
            assert data["picks"] == picks and data["variants"] == [v.name for v in variants]
            selected = {v.name: rows[replace(v, arm="r3").name][v.arm] for v in variants}
            items[key] = dict(variants=variants, picks=picks, rows=rows, selected=selected)
        groups[tag] = items
    assert next(stream, None) is None
    return row["library"], groups


def grid_path(folder, tag):
    return (folder / "split" if tag == "split" else folder) / "grid.jsonl"


def read_split(folder):
    """The follow-up uses three distinct same-tile programs, with no device selection."""
    records = read(grid_path(folder, "split"))
    meta = records[0]
    assert meta == dict(kind="run", library=meta["library"], **protocol())
    batch = list(split_cases())
    assert len(records) - 2 == len(batch) == 32
    assert records[-1] == {"kind": "end", "kernels": 96}
    plans = {}
    for (case, group), entry in zip(batch, records[1:-1]):
        assert entry["kind"] == "case" and entry["case"] == case
        rows = entry["plans"]
        assert list(rows) == [*SPLIT_ARMS, "balanced"]
        assert all(r["status"] == "fits" for r in rows.values())
        chosen = {v.name: rows[v.arm] for v in group}
        assert len({r["source"] for r in chosen.values()}) == len(chosen)
        plans[case] = dict(variants=group, selected=chosen, rows={group[0].name: rows})
    return meta["library"], plans
