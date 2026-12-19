"""Build a standalone Chinese-language explorer from the verified M300 traces."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from audit_round4_timing import center
from audit_round5 import board_conditions
from audit_round5_bert import report as bert_report
from audit_round5_fold import report as fold_report
from audit_round5_plans import check_grid, check_models, check_selections
from audit_round5_timing import contrasts, split_report, summary
from round4_cases import read, span
from round5_cases import BUDGET, DATA, LABELS, cases
from round5_bert import INPUTS
from round5_fold import FOLDS
from round5_gelu import check_traces, lifetimes
from round5_grid import aliases, order

TEMPLATE = Path(__file__).with_name("round5_view.html")


def gelu(root, lib):
    check_traces(root, lib)
    result = {}
    for record in read(root / "traces.jsonl")[1:-1]:
        n = record["args"][-1]
        _, small, _, large = record["budgets"].values()
        a = lifetimes(large)
        d = lifetimes(small)
        result[n] = dict(
            ops=small["trace"]["ops"],
            ranges=d["ranges"],
            edges=d["edges"],
            old=large["trace"]["buffers"],
            new=small["trace"]["buffers"],
            used=[a["usage"], d["usage"]],
            peaks=[large["peak"], small["peak"]],
        )
    return result


def tile_name(v):
    if v.family == "lstm":
        return ("半行 " if v.half else "整行 ") + str(v.kernel_args[1])
    if v.family == "rms":
        # _get_optimized_tiling changes the two hints for all six fixed RMSNorm runs.
        assert v.args[2:4] == (32, 64) and v.args[1] % 128 == 0 and v.blocks == 4
        return f"{v.args[0] // v.blocks} × 128"
    return f"{v.args[4]} × {v.width}"


def case_data(tag, case, vs, entry, trace, choice):
    _, names = aliases(vs, entry["rows"])
    markers = defaultdict(list)
    for (_, arm), name in names.items():
        markers[name].append(arm)
    picks = choice["picks"]
    source = trace["cases"][case]
    prepared = trace["extended"][case]
    programs = {}
    for v in entry["variants"]:
        k = v.name
        stats = entry["selected"][k]
        measures = source[k]
        programs[k] = dict(
            tile=tile_name(v),
            strategies=markers[k],
            peak=stats["peak"],
            blocks=v.blocks,
            source=stats["source"][:12],
            us=[round(center(measures, m), 4) for m in (True, False)],
            samples=[
                round(measures[s]["us"], 4) for s in ("profile", "profile2", "main", "repeat")
            ],
            pilot=round(measures["pilot"]["us"], 4),
            fused=stats["fused"],
            versions=stats["versions"],
            numbers=prepared.get("vs_D", {}).get(str(v.width)),
        )
    route = []
    chosen = {}
    for v in order(tag, vs):
        plans = entry["rows"][v.name]
        route.append([tile_name(v), *map(lambda a: span(plans[a]), LABELS.values())])
        for label, arm in LABELS.items():
            if label not in chosen and plans[arm]["status"] == "fits":
                info = plans[arm]
                assert names[v.name, arm] == picks[label]
                chosen[label] = dict(
                    reason=info.get("reason"),
                    match=info.get("match", arm),
                    extra=info.get("extra_plans"),
                    base=span(plans["r3"]),
                )
    short = {k: picks[k] for k in "ABCDE"}

    def estimate(kind):
        return {
            k: [round(r["delta"], 4), *[round(i, 4) for i in r["processes"]], *r.get("ci", [0, 0])]
            for k, r in choice[kind].items()
            if k in short
        }

    return dict(
        id=case,
        kind=tag,
        programs=programs,
        route=route,
        picks=short,
        chosen=chosen,
        best=choice["best"],
        gap=round(choice["gap"]["D"], 4),
        comparisons=[estimate("device"), estimate("host")],
    )


def native_results(root, lib):
    """Keep whole requests distinct from single calls on captured tensors."""
    if not (root / "fold").exists():
        return None
    fold = fold_report(root, lib, detail=True)
    groups = {}
    for section in ("encoder", "model"):
        items = []
        for name, item in fold[section]["cases"].items():
            if section == "encoder":
                token, layer = name.rsplit("-", 1)
                token = token.replace("-", "/")
                title = f"{token} · 第 {int(layer) + 1} 层"
            else:
                token = title = name
            items.append(dict(title=title, rows=INPUTS[token], **item))
        groups[section] = dict(items=items, comparisons=fold[section]["comparisons"])
    return dict(
        **groups,
        folds={k: v[1] for k, v in FOLDS.items()},
        extra=fold["extra_bias_bytes"],
        validated=fold["inputs"],
    )


def content(root):
    lib, groups, grid = check_grid(root)
    check_models(root, lib)
    check_selections(root, lib, groups)
    entries = []
    for tag, plans in groups.items():
        data = summary(root, tag, lib, plans)
        choices = contrasts(data, plans)
        for case, vs in cases(tag):
            entries.append(case_data(tag, case, vs, plans[case], data, choices[case]))
    bert = None
    if (root / "bert").exists():
        result = bert_report(root, lib)
        bert = dict(
            n=result["accuracy"]["natural"]["count"],
            top=result["accuracy"]["natural"]["top1"],
            model=result["model"]["comparisons"]["D_vs_A"]["median"],
            encoder=result["encoder"]["comparisons"]["D_vs_A"]["median"],
            echo=result["model"]["comparisons"]["echo_vs_A"]["median"],
        )
    split = None
    if (root / "split").exists():
        followup = split_report(root, lib, detail=True)
        split = dict(
            groups=followup["device"],
            checks=followup["criteria"],
            cases=[
                dict(
                    id=case,
                    **{k: r[k] for k in ("tile", "trips", "screened", "device", "span", "us")},
                )
                for case, r in followup["cases"].items()
            ],
        )
    return dict(
        budget=BUDGET,
        lib=lib,
        board=board_conditions(root, bert is not None),
        items=entries,
        gelu=gelu(root, lib),
        bert=bert,
        native=native_results(root, lib),
        split=split,
        fits=[sum(g["fits"][a] for g in grid.values()) for a in LABELS.values()],
        count=sum(g["candidates"] for g in grid.values()),
    )


def page(data):
    payload = json.dumps(data, separators=(",", ":"), ensure_ascii=False, allow_nan=False).replace(
        "<", "\\u003c"
    )
    template = TEMPLATE.read_text()
    assert template.count("__R5_DATA__") == 1
    return template.replace("__R5_DATA__", payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=DATA)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Keep assertions enabled")
    result = page(content(args.folder))
    (args.folder / "explore.html").write_text(result)
    print("Verified and rendered", len(result), "characters")
