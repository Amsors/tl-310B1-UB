"""Package reproducible fourth-round results without JIT binaries or build paths."""

import argparse
import gzip
from pathlib import Path

from audit_round4 import audit_device, audit_scan, audit_traces
from audit_round4_timing import evidence, repeated_controls, summary
from check_round4_selection import audit_selected
from quant_tile_cost import audit_selection
from qwen_round4 import SPECS, audit_qwen
from round4_timing import STAGES, SUITES
from scan_round4_models import MANIFEST, audit_models
from time_round4_pass import audit_pass


def archive(src: Path, dest: Path):
    plain = ("scan", "traces", "pass", "models", "lstm", "rms", "quant", "selection", "selected")
    artifacts = {Path(name + ".jsonl"): (src / (name + ".jsonl")).read_bytes() for name in plain}
    artifacts[Path(MANIFEST.name)] = MANIFEST.read_bytes()
    for model in SPECS:
        path = Path(f"{model}.jsonl")
        if (src / path).is_file():
            artifacts[path] = (src / path).read_bytes()
    suites = list(SUITES)
    if (src / "replica").exists():
        suites.append("replica/calibration")
        replay = Path("replica/selection.jsonl")
        artifacts[replay] = (src / replay).read_bytes()
    for tag in suites:
        names = [stage + ".jsonl" for stage in STAGES] + ["profile.csv", "profile2.csv"]
        for name in names:
            raw = evidence(src / tag, name)
            artifacts[Path(tag, name + ".gz")] = gzip.compress(raw, mtime=0)
    conflicts = [path for path in artifacts if (dest / path).exists()]
    if conflicts:
        raise FileExistsError(f"Choose a fresh directory. Already present: {conflicts}")
    for path, data in artifacts.items():
        output = dest / path
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("xb") as target:
            target.write(data)
    _, library, inventory = audit_scan(dest / "scan.jsonl")
    audit_traces(dest / "traces.jsonl", library, inventory)
    audit_pass(dest)
    audit_models(dest, library)
    for family in ("lstm", "quant", "rms"):
        audit_device(dest / (family + ".jsonl"), family, library, inventory)
    groups = {tag: summary(dest, tag) for tag in SUITES}
    assert all(group["library"] == library for group in groups.values())
    repeated_controls(dest, groups)
    choices = audit_selection(dest, groups)["choices"]
    audit_selected(dest, choices, groups["validation"])
    for model in SPECS:
        if (dest / f"{model}.jsonl").is_file():
            audit_qwen(dest, model, library, groups["validation"])
    if (dest / "replica").is_dir():
        audited = summary(dest / "replica", "calibration")
        audit_selection(dest / "replica", {**groups, "calibration": audited})
    print("Verified", len(artifacts), "files in", dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Keep assertions enabled")
    archive(args.source, args.dest)
