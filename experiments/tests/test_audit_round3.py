"""Require evidence of identical inputs, legal addresses and independent controls."""

import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audit_round3 import DATA, audit_device, audit_scan, read  # noqa: E402


def write(rows, tmp_path):
    path = tmp_path / "test.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def test_published_dma_records():
    assert audit_scan(DATA / "dma-scan.jsonl", replay=False)["examples"]["fits"] == 227
    assert audit_device(DATA / "dma.jsonl", "dma")["pairs"] == 1515


@pytest.mark.parametrize(
    "fault", ["same_binary", "bad_sync", "misaligned", "missing", "wrong_output"]
)
def test_device_checks_fail_closed(tmp_path, fault):
    rows = read(DATA / "dma.jsonl")
    dma = next(r for r in rows if r.get("variant") == "dma")
    off = next(r for r in rows if r.get("variant") == "dma_off")
    if fault == "same_binary":
        off["binary_sha256"] = dma["binary_sha256"]
    elif fault == "bad_sync":
        off["compiler_flags"] = ["-O2"]
    elif fault == "misaligned":
        off["buffers"]["in0_ub"][0] += 1
    elif fault == "missing":
        rows.remove(next(r for r in rows if r.get("variant") == "serial"))
    else:
        next(r for r in rows if r["kind"] == "checks")["bitwise"] = False
    with pytest.raises(AssertionError):
        audit_device(write(rows, tmp_path), "dma")


def test_scan_keeps_the_paired_baseline(tmp_path):
    rows = read(DATA / "dma-scan.jsonl")
    rows[1]["original"]["peak"] += 32
    with pytest.raises(AssertionError):
        audit_scan(write(rows, tmp_path), replay=False)
