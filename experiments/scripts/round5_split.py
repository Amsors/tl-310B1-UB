"""Frozen follow-up controls for the additional cost of axis-0 fusion."""

from hashlib import sha256
from pathlib import Path

from round5_cases import (
    DATA,
    OLD_SUITES,
    R4,
    SUITES,
    cases,
    old_suite,
    read,
    settings as original_settings,
    tile,
)

ARMS = ("r3", "broadcast", "axis0")
WIDTHS = {
    16: (64, 128, 224, 320, 384),
    32: (64, 128, 224, 288, 320, 384),
    64: (64, 128, 224),
    128: (64, 128),
}


def split_cases():
    seen = {(96, 1536), (128, 896)}
    for suites, make in ((OLD_SUITES, lambda tag: old_suite(tag).items()), (SUITES, cases)):
        for tag in suites:
            for _, group in make(tag):
                seen.update(v.args[:2] for v in group if v.family == "quant_norm")
    seen.update(
        tuple(r["args"][:2]) for r in read(R4 / "scan.jsonl")[1:-1] if r["family"] == "quant_norm"
    )
    for rows, widths in WIDTHS.items():
        for width in widths:
            for trips in (2, 11):
                m, n = 5 * rows, trips * width
                assert (m, n) not in seen
                seen.add((m, n))
                yield f"q-{m}x{n}", [tile(m, n, arm, rows, width) for arm in ARMS]


def protocol():
    return dict(
        workload=sha256(Path(__file__).read_bytes()).hexdigest(),
        protocol=sha256((DATA / "split-protocol.md").read_bytes()).hexdigest(),
    )


def settings(tag, stage):
    if tag != "split":
        return original_settings(tag, stage)
    opts = original_settings("fixed", stage)
    opts["seed"] += 300
    return {**opts, **protocol()}
