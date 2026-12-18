"""Check that the static broadcast inventory and independent board run agree."""

import gzip
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audit_broadcast_sources import ARCHIVE, audit as check_sources, index  # noqa: E402
from audit_round3 import DATA, read  # noqa: E402
from check_vector_rms import audit as check_rms  # noqa: E402
from scan_vector_broadcast import audit as check_scan  # noqa: E402

RMS = DATA / "vector-rms.jsonl"
SCAN = DATA / "vector-scan.jsonl"


def test_selected_sources_match_measured_rms():
    stats = check_scan(SCAN)
    assert stats["generated"] == 227 and not stats["errors"]
    assert len(stats["selected"]) == 6 and sum(stats["selected"].values()) == 180
    assert stats["totals"] == dict(axis0=526, axis1=852, broadcasts=1379)
    assert check_rms(RMS, SCAN)["pairs"] == 1212


def test_archived_code_matches_the_pairings():
    records = index()
    sources = json.loads(gzip.decompress(ARCHIVE.read_bytes()))
    assert len(sources) == 76 and len(records) == 88
    check_sources(records, sources)
    name = records["columns", "16x2048", "vector_dma_wide"]["source_sha256"]
    sources[name] = sources[name].replace("M300VectorBroadcast", "Broadcast", 1)
    with pytest.raises(AssertionError):
        check_sources(records, sources)


@pytest.mark.parametrize("fault", ["source", "output", "peak", "library"])
def test_rms_mismatch_rejected(tmp_path, fault):
    rows = read(RMS)
    if fault == "peak":
        rows[1]["peak"] -= 32
    elif fault == "library":
        rows[0]["library_sha256"] = "f" * 64
    else:
        rows[1][fault][1] = "f" * 64
    broken = tmp_path / "rms.jsonl"
    broken.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(AssertionError):
        check_rms(broken, SCAN)
