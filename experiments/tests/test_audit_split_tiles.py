"""The timing reconstruction must reject changed binaries, samples and task order."""

import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audit_split_tiles import DATA, Tasks, check_run, evidence  # noqa: E402


def decode(files, name="main"):
    return list(map(json.loads, files[f"tiles-{name}.jsonl"].splitlines()))


@pytest.mark.parametrize("suite", ["timing", "rows"])
def test_published_schedule(suite):
    files = evidence(DATA / suite)
    tasks = Tasks(files["op_summary.csv"])
    main, checks, _ = check_run(decode(files))
    for name in ("repeat", "profile"):
        kernels, more, _ = check_run(decode(files, name), tasks if name == "profile" else None)
        assert main == kernels and checks == more
    assert tasks.finish() == (6591 if suite == "timing" else 4056)


@pytest.mark.parametrize("fault", ["tile", "hash", "missing", "order", "output"])
def test_modified_trial_rejected(fault):
    rows = decode(evidence(DATA / "rows"))

    def first(kind):
        return next(r for r in rows if r["kind"] == kind)

    if fault == "tile":
        next(r for r in rows if r.get("policy") == "dma_rows")["args"][-1] //= 2
    elif fault == "hash":
        first("loads")["library_sha256"] = ["1" * 64] * 3
    elif fault == "missing":
        first("batch")["times_ns"].pop()
    elif fault == "order":
        first("batch")["times_ns"].reverse()
    else:
        first("validation")["digest"]["dma_rows"] = "0" * 64
    with pytest.raises(AssertionError):
        check_run(rows)


@pytest.mark.parametrize("fault", ["short", "extra", "reordered"])
def test_unmatched_profile_rejected(fault):
    files = evidence(DATA / "timing")
    lines = files["op_summary.csv"].splitlines(keepends=True)
    if fault == "short":
        lines.pop()
    elif fault == "extra":
        lines.append(lines[-1])
    else:
        lines[1], lines[2] = lines[2], lines[1]
    tasks = Tasks(b"".join(lines))
    with pytest.raises(AssertionError):
        check_run(decode(files, "profile"), tasks)
        tasks.finish()
