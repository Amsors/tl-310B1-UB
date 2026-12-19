"""Reconstruct the controller, correctness checks and device estimates with Python alone."""

import argparse
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re

from audit_round4_timing import evidence
from audit_round5_bert import report as bert_report
from audit_round5_fold import report as fold_report
from audit_round5_plans import (
    check_counts,
    check_grid,
    check_models,
    check_pass,
    check_scan,
    check_selections,
)
from audit_round5_timing import DEVICE, SAMPLED, historical, pooled, report, split_report, summary
from round5_bert import STAGES as BERT_STAGES
from round5_cases import DATA, STAGES, SUITES
from round5_gelu import check_traces

FILES = ("grid", "selected", "scan", "models", "traces", "pass", "counts")
INDEX = "checksums.json"


def static_files(root):
    for name in FILES:
        yield name + ".jsonl"
    if (root / "split").exists():
        yield "split/grid.jsonl"


def trace_files(root, include_bert):
    groups = (*SUITES, "split") if (root / "split").exists() else SUITES
    for tag in groups:
        for stage in STAGES:
            yield tag, stage + ".jsonl"
        for stage in SAMPLED:
            yield tag, stage + ".csv"
    include_fold = (root / "fold").exists()
    assert not include_fold or include_bert
    for tag, include in (("bert", include_bert), ("fold", include_fold)):
        if not include:
            continue
        for stage in BERT_STAGES:
            yield tag, stage + ".jsonl"
        for stage in DEVICE:
            yield tag, stage + ".csv"


def checksums(root, include_bert):
    """Digest the uncompressed records so raw and published evidence can be compared."""
    hashes = {}
    for path in static_files(root):
        hashes[path] = sha256((root / path).read_bytes()).hexdigest()
    for tag, name in trace_files(root, include_bert):
        hashes[f"{tag}/{name}"] = sha256(evidence(root / tag, name)).hexdigest()
    return hashes


def board_conditions(root, include_bert):
    """Check timestamps and report health rather than assuming a clean board."""
    periods, temperatures = [], []
    states, codes = set(), set()
    for tag, name in trace_files(root, include_bert):
        if not name.endswith(".jsonl"):
            continue
        lines = evidence(root / tag, name).splitlines()
        bounds = [json.loads(lines[i]) for i in (0, -1)]
        start, stop = [datetime.fromisoformat(r["at"]) for r in bounds]
        assert start < stop
        periods.append((start, stop, tag, name))
        for r in bounds:
            device = next(line for line in r["npu_smi"].splitlines() if "310B1" in line)
            # The third field contains power, temperature, then huge-page counts.
            temperatures.append(int(device.split("|")[3].split()[1]))
            states.add(re.search(r"Health Status\s*:\s*(\S+)", r["health"])[1])
            codes.update(re.findall(r"\b[0-9A-F]{8}\b", r["health"]))
    periods.sort()
    for last, current in zip(periods, periods[1:]):
        assert last[1] < current[0], (last, current)
    return dict(
        stages=len(periods),
        states=sorted(states),
        codes=sorted(codes),
        temperature_c=[min(temperatures), max(temperatures)],
    )


def audit(root, *, detail=False, require_all=False):
    include_bert = (root / "bert").exists()
    if require_all:
        assert (
            include_bert and (root / "fold").exists() and (root / "split").exists()
        ), "Require original BERT, grouped BERT and independent split controls"
    index = root / INDEX
    if index.is_file():
        assert json.loads(index.read_text()) == checksums(root, include_bert)
    lib, groups, grid = check_grid(root)
    data = dict(
        library=lib,
        board=board_conditions(root, include_bert),
        grid=grid,
        prior=historical(),
        models=check_models(root, lib),
        traces=check_traces(root, lib),
        scan=check_scan(root, lib),
        planning=check_pass(root, lib),
        counts=check_counts(root, lib),
        selections=check_selections(root, lib, groups),
    )
    cases = {}
    for tag, plans in groups.items():
        measured = summary(root, tag, lib, plans)
        cases.update(measured["cases"])
        data[tag] = report(plans, measured, detail=detail)
    data["pooled"] = pooled(groups, cases)
    if (root / "split").exists():
        data["split"] = split_report(root, lib, detail=detail)
    if include_bert:
        data["bert"] = bert_report(root, lib, detail=detail)
    if (root / "fold").exists():
        data["fold"] = fold_report(root, lib, detail=detail)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=DATA)
    parser.add_argument(
        "--all", action="store_true", help="Require both BERT runs and independent split controls"
    )
    parser.add_argument(
        "--detail", action="store_true", help="Show paired estimates and intervals for each input"
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Keep assertions enabled")
    result = audit(args.folder, detail=args.detail, require_all=args.all)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
