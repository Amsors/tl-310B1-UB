"""Build a portable Chinese-language explorer from audited live ranges and task timings."""

import argparse
import json
from pathlib import Path

from audit_round4 import audit_scan, audit_traces, intervals
from audit_round4_timing import calibration_steps, center, fixed_effects, summary
from check_round4_selection import audit_selected
from quant_tile_cost import alignment_predictions, audit_selection, load_models
from round4_cases import BUDGET, DATA, read
from round4_timing import SUITES, suite


def layouts(folder):
    scan, library, inventory = audit_scan(folder / "scan.jsonl")
    path = folder / "traces.jsonl"
    audit_traces(path, library, inventory)
    examples = scan["examples"]
    traces = {}
    for row in read(path)[1:-1]:
        layout = {k: row[k] for k in ("buffers", "ops", "origins", "live", "peak")}
        times = intervals(row)
        layout.update(occupancy=times["live"], ranges=times["ranges"])
        traces.setdefault(row["family"], {})[row["arm"]] = layout
    return {
        "traces": traces,
        "budget": BUDGET,
        "coverage": [examples["fits"][k] for k in ("r3", "both")],
        "total": examples["total"],
        "library": library,
    }


def timing_rows(group, case, variants):
    rows = []
    for v in variants:
        item = group["cases"][case][v.name]
        us = [center(item), item["profile"]["us"], item["profile2"]["us"]]
        rows.append(
            dict(
                name=v.name,
                rows=v.args[4],
                width=v.width,
                arm=v.arm,
                size=item["bytes"],
                us=[round(t, 6) for t in us],
            )
        )
    return rows


def long_rows(folder, group):
    scans = {
        tuple(r["args"]): r["arms"]
        for r in read(Path(folder) / "scan.jsonl")[1:-1]
        if r["family"] == "lstm"
    }
    effects = fixed_effects(group)
    result = {}
    for case, variants in suite("hidden").items():
        args = variants[-1].args
        plans = scans[args]
        assert plans["r3"]["status"] == "capacity"
        assert plans["point"]["peak"] == effects[case]["point"]["peak"]
        assert plans["point"]["source"] == group["binaries"][case, "point"][0]
        rows = []
        for v in variants:
            stat = effects[case][v.name]
            rows.append(
                dict(
                    blocks=v.blocks,
                    size=stat["peak"],
                    us=round(center(group["cases"][case][v.name]), 6),
                    change=stat["device"][0],
                    host=stat["host"][0],
                )
            )
        result[case] = dict(
            h=args[1],
            dtype="FP16" if args[-1] == "float16" else "FP32",
            tried=plans["r3"]["attempted"],
            rows=rows,
        )
    return result


def collect(folder, groups=None, choices=None, exact=None):
    data = layouts(folder)
    groups = groups or {tag: summary(folder, tag) for tag in SUITES}
    assert all(g["library"] == data["library"] for g in groups.values())
    target = groups["validation"]
    choices = choices or audit_selection(folder, groups)["choices"]
    exact = exact or audit_selected(folder, choices, target)
    timings = {}
    for case, variants in suite("validation").items():
        rows = timing_rows(target, case, variants)
        selection = choices[case]
        changes = exact[case][selection["tuned_axis0"]]
        timings[case] = dict(rows=rows, choice=selection, changes=changes)
    data["timings"] = timings
    predictions = alignment_predictions(load_models(Path(folder) / "selection.jsonl"))
    data["alignment"] = {
        case: dict(rows=timing_rows(groups["alignment"], case, vs), choices=predictions[case])
        for case, vs in suite("alignment").items()
    }
    data["calibration"] = calibration_steps(groups["calibration"])
    data["hidden"] = long_rows(folder, groups["hidden"])
    # Only display fixed-tile measurements for the exact program on screen.
    fixed = suite("fixed")
    for row in read(folder / "traces.jsonl")[1:-1]:
        for case, variants in fixed.items():
            for v in variants:
                if (v.family, v.arm, v.args) != (row["family"], row["arm"], tuple(row["args"])):
                    continue
                assert row["source"] == groups["fixed"]["binaries"][case, v.name][0]
                item = groups["fixed"]["cases"][case][v.name]
                data["traces"][v.family][v.arm]["us"] = round(center(item), 6)
        assert "us" in data["traces"][row["family"]][row["arm"]]
    return data


def render(data):
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    template = Path(__file__).with_name("round4_view.html").read_text()
    assert template.count("/*data*/null") == 1
    return template.replace("/*data*/null", text.replace("<", "\\u003c"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=DATA)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Keep assertions enabled")
    html = render(collect(args.folder))
    output = args.folder / "explore.html"
    if args.check:
        assert output.read_text() == html, "Rebuild the explorer with view_round4.py"
    else:
        output.write_text(html)
    print(output, "verified" if args.check else "written")
