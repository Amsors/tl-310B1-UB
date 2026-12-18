"""Require evidence of identical inputs, legal addresses and independent controls."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audit_round3 import DATA, audit_decoder, audit_device, audit_page, audit_scan, read  # noqa: E402


def write(rows, tmp_path):
    path = tmp_path / "test.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def test_published_dma_records():
    assert audit_scan(DATA / "dma-scan.jsonl", replay=False)["examples"]["fits"] == 227
    assert audit_device(DATA / "dma.jsonl", "dma")["pairs"] == 1515


def test_all_archives_and_pages_without_site_packages(tmp_path):
    script = DATA.parent / "scripts" / "audit_round3.py"
    output = subprocess.check_output(
        [sys.executable, "-S", str(script), "--all"], cwd=tmp_path, text=True
    )
    assert "Fixed-address bounds 16" in output
    assert "Verified 76 sources in 88 measurement arms" in output
    assert "Verified device and host comparisons for 9 + 6 cases" in output
    for count in (6591, 4056, 8788, 6084):
        assert f" {count} device tasks" in output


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


def test_demo_matches_the_fixed_tiling_measurements(tmp_path):
    path = DATA / "addresses.html"
    audit_page(path)
    text = path.read_text()
    changed = text.replace('"scratch_ubv1":[768,512]', '"scratch_ubv1":[0,512]')
    assert changed != text
    broken = tmp_path / "demo.html"
    broken.write_text(changed)
    with pytest.raises(AssertionError):
        audit_page(broken)


def test_decoder_checks_each_layer_and_state(tmp_path):
    path = DATA / "decoder.jsonl"
    assert audit_decoder(path)["calls_per_policy"] == 2466
    rows = read(path)
    for r in rows[4:6]:
        r["calls"] -= 18
    with pytest.raises(AssertionError):
        audit_decoder(write(rows, tmp_path))
    rows = read(path)
    rows[4]["prefill"]["history"] = "f" * 64
    with pytest.raises(AssertionError):
        audit_decoder(write(rows, tmp_path))
