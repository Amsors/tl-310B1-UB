"""Summarize M300 UB requests from a dedicated Qwen TileLang JIT cache."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re


def inspect_kernel(source: str) -> dict:
    """Calculate the aligned address span of the dense Qwen buffer types."""
    byte_width = {"float": 4, "int": 4, "half": 2, "uint8_t": 1}
    init = re.search(r"InitBuffer\(ascend_ub,\s*(\d+)\)", source)
    requested = int(init[1]) if init else 0
    access = re.compile(r"auto (\w+) = ascend_ub\.GetWithOffset<(\w+)>\((\d+),\s*(\d+)\)")
    fields = access.findall(source)
    if len(fields) != source.count("ascend_ub.GetWithOffset"):
        raise ValueError("Unrecognized UB access in generated source")
    buffers = {}
    for name, dtype, count, offset in fields:
        if dtype not in byte_width:
            raise ValueError(f"Unsupported Qwen UB type {dtype}")
        if name in buffers or int(offset) % 32:
            raise ValueError(f"Duplicate name or unaligned UB offset for {name}")
        aligned = ((int(count) * byte_width[dtype] + 31) // 32) * 32
        buffers[name] = [int(offset), aligned]
    peak = max((sum(pair) for pair in buffers.values()), default=0)
    if peak > requested:
        raise ValueError(f"Address span {peak} exceeds the request of {requested} bytes")
    # Compare code across policies without conflating relocation with a change
    # to the computation. The M300 declaration and InitBuffer share a line.
    normalized = re.sub(r"^.*InitBuffer\(ascend_ub,\s*\d+\);\n", "", source, flags=re.M)
    normalized = access.sub(r"auto \1 = ascend_ub.GetWithOffset<\2>(\3, OFFSET)", normalized)
    return dict(
        peak=peak,
        requested=requested,
        buffers=buffers,
        source_sha256=sha256(source.encode()).hexdigest(),
        normalized_sha256=sha256(normalized.encode()).hexdigest(),
    )


def compare_kernels(reference: dict, kernels: dict) -> dict:
    """Pair identical operations in two single-workload caches by normalized source."""

    def by_hash(items):
        spans = {k["normalized_sha256"]: k["peak"] for k in items.values()}
        if len(spans) != len(items):
            raise ValueError("Ambiguous pairing, use one dedicated JIT cache per workload")
        return spans

    before, after = by_hash(reference), by_hash(kernels)
    matched = before.keys() & after.keys()
    return dict(
        matched=len(matched),
        unmatched_before=len(before) - len(matched),
        unmatched_after=len(after) - len(matched),
        smaller=sum(after[h] < before[h] for h in matched),
        equal=sum(after[h] == before[h] for h in matched),
        larger=sum(after[h] > before[h] for h in matched),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="Use a fresh directory for each request variant")
    parser.add_argument("--baseline", type=Path, help="JSON report from the baseline cache")
    args = parser.parse_args()
    kernels = {
        src.parent.name: inspect_kernel(src.read_text(encoding="utf-8"))
        for src in sorted(args.cache.glob("*/kernel.cu"))
    }
    if not kernels:
        parser.error("No generated kernels found in the specified cache")
    summary = dict(
        count=len(kernels),
        using_ub=sum(k["peak"] > 0 for k in kernels.values()),
        unused_requests=sum(k["requested"] > 0 and not k["peak"] for k in kernels.values()),
        max_span=max(k["peak"] for k in kernels.values()),
        max_requested=max(k["requested"] for k in kernels.values()),
    )
    report = dict(summary=summary, kernels=kernels)
    if args.baseline:
        reference = json.loads(args.baseline.read_text(encoding="utf-8"))
        report["comparison"] = compare_kernels(reference["kernels"], kernels)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
