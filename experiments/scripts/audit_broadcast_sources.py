"""Verify or print exact AscendC sources indexed by the paired experiment records."""

from __future__ import annotations

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re

from audit_round3 import DATA, read
from audit_split_tiles import CASES, ROW_CASES, control, expected

ARCHIVE = DATA / "vector-sources.json.gz"


def index(root: Path | None = None):
    records = {}
    for axis, cases in (("columns", CASES[1:]), ("rows", ROW_CASES)):
        if root is None:
            path = DATA / f"vector-{axis}" / "tiles-prep.jsonl.gz"
            rows = list(map(json.loads, gzip.decompress(path.read_bytes()).splitlines()))
        else:
            folder = root / "rows" if axis == "rows" else root
            rows = read(folder / "tiles-prep.jsonl")
        assert rows[0]["prepare"] and rows[0]["broadcast"] and rows[0]["axis"] == axis
        assert sorted(rows[0]["cases"]) == sorted(cases) and rows[-1]["kind"] == "end"
        keys = {(axis, c, k) for c in cases for k in expected(c, axis, True)}
        for row in rows[1:-1]:
            key = (axis, row["case"], row["policy"])
            assert row["kind"] == "kernel" and key in keys
            keys.remove(key)
            records[key] = row
        assert not keys
    return records


def collect(cache: Path, records):
    """Limit the archive to generated code for the binaries used in the measurements."""
    wanted = {r["source_sha256"]: r["binary_sha256"] for r in records.values()}
    result = {}
    for path in cache.glob("*/kernel.cu"):
        code = path.read_bytes()
        key = sha256(code).hexdigest()
        if key not in wanted:
            continue
        binary = path.with_name("kernel_lib.so")
        if sha256(binary.read_bytes()).hexdigest() == wanted[key]:
            result[key] = code.decode()
    assert wanted.keys() == result.keys()
    return result


def audit(records, sources):
    assert {r["source_sha256"] for r in records.values()} == sources.keys()
    for key, src in sources.items():
        assert sha256(src.encode()).hexdigest() == key
    for (axis, case, name), row in records.items():
        src = sources[row["source_sha256"]]
        m, n, w, *height = row["args"]
        h = height[0] // 2 if height else 8
        assert f"{m}x{n}" == case and n % w == m % h == 0
        assert f"pipe.InitBuffer(ascend_ub, {row['peak']});" in src
        assert (
            src.count("SetFlag<") == row["events"] and src.count("PipeBarrier<") == row["barriers"]
        )
        original = records[axis, case, control(name)]["source_sha256"]
        assert src.replace("M300VectorBroadcast", "Broadcast") == sources[original]
        assert src.count("M300VectorBroadcast") == (3 if name.startswith("vector") else 0)
        # Two gamma broadcasts inside the two passes; one per-row broadcast
        # between them. Each of the two scalar reductions reads h*w elements.
        assert src.count(f"(uint32_t[]){{{h}, {w}}}, (uint32_t[]){{1, {w}}}") == 2
        assert src.count(f"(uint32_t[]){{{h}, {w}}}, (uint32_t[]){{{h}, 1}}") == 1
        for op in ("kSum", "kMax"):
            call = f"tl::ascend::reduce_2d<float, reduce2d_v2::Reduce2DKind::{op}, true, {h}, {w}, -1, {w}, false>"
            assert src.count(call) == 1
        bounds = re.findall(r"for \(int32_t by\w* = 0; by\w* < (\d+);", src)
        assert bounds == ([str(n // w)] * 2 if n > w else [])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, help="Use a local vector experiment with its rows subfolder"
    )
    parser.add_argument("--cache", type=Path, help="Collect source files from measured JIT entries")
    parser.add_argument("--pack", type=Path, help="Write a new compressed source archive")
    parser.add_argument("--show", nargs=3, metavar=("AXIS", "CASE", "POLICY"))
    args = parser.parse_args()
    if not __debug__:
        parser.error("Keep assertions enabled")
    records = index(args.root)
    if args.cache:
        sources = collect(args.cache, records)
    else:
        sources = json.loads(gzip.decompress(ARCHIVE.read_bytes()))
    audit(records, sources)
    if args.pack:
        with args.pack.open("xb") as out:
            out.write(gzip.compress(json.dumps(sources, sort_keys=True).encode(), mtime=0))
    if args.show:
        key = tuple(args.show)
        if key not in records:
            parser.error("Try --show columns 16x2048 vector_dma_wide")
        print(sources[records[key]["source_sha256"]], end="")
    else:
        print("Verified", len(sources), "sources in", len(records), "measurement arms")


if __name__ == "__main__":
    main()
