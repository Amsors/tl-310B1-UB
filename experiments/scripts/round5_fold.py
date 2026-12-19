"""Predeclared native-budget row grouping controls. Only the existing bias_gelu is used."""

from hashlib import sha256
from pathlib import Path

from round5_bert import options
from round5_cases import DATA, LABELS

CHOICES = {**LABELS, "I": "inplace"}
TILES = (32, 16, 8, 4, 2, 1)
# Label -> (logical rows in the interface, logical rows in each block).
FOLDS = {
    "A": (32, 16),
    "D": (32, 32),
    "direct16": (16, 16),
    **{f"rows{n}": (32, n) for n in (1, 2, 4, 8)},
}
FULL = ("A", "D", "direct16")
MODEL = ("native", *FULL, "echo")
OP = ("native", *FOLDS, "echo")
WIDTH = 512


def settings(stage):
    opts = options(stage)
    opts["seed"] += 100
    opts["protocol"] = sha256((DATA / "fold-protocol.md").read_bytes()).hexdigest()
    opts["workload"] = sha256(Path(__file__).read_bytes()).hexdigest()
    opts["labels"] = list(OP if stage.startswith("profile") or stage == "prepare" else MODEL)
    return opts


def arguments(group, block):
    return (WIDTH * group, "float16", WIDTH * block)


def blocks(rows, label):
    assert rows % 32 == 0 and label in OP
    return rows // FOLDS.get(label, (1, 1))[1]
