"""Publish validated, replayable evidence without weights, activations or JIT binaries."""

import argparse
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from audit_round4_timing import evidence
from audit_round5 import INDEX, audit, checksums, static_files, trace_files


def archive(root, destination):
    if destination.exists():
        raise FileExistsError("Select a fresh archive directory")
    include_bert = (root / "bert").exists()
    hashes = checksums(root, include_bert)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        out = Path(tmp) / "data"
        out.mkdir()
        for path in static_files(root):
            (out / path).parent.mkdir(exist_ok=True)
            (out / path).write_bytes((root / path).read_bytes())
        for tag, name in trace_files(root, include_bert):
            (out / tag).mkdir(exist_ok=True)
            data = evidence(root / tag, name)
            if b"/home/" in data or b"/root/" in data:
                raise ValueError(f"Unexpected local path in {tag}/{name}")
            (out / tag / (name + ".gz")).write_bytes(gzip.compress(data, mtime=0))
        (out / INDEX).write_text(json.dumps(hashes, indent=2, sort_keys=True) + "\n")
        result = audit(out)
        out.rename(destination)
    print("Verified", len(hashes), "records from", result["library"], "in", destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Keep assertions enabled")
    archive(args.root, args.destination)
