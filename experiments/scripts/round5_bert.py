"""Fixed controls for BERT-Tiny and its two real encoder GELU calls."""

from round5_cases import BUDGET, LABELS

TIGHT = 5120
PLANS = {
    "native": ("r3", BUDGET),
    **{letter: (arm, TIGHT) for letter, arm in LABELS.items()},
    "I": ("inplace", TIGHT),
}
# B and C run in validation. If identical to A throughout, time only one of them.
DIRECT = ("native", "A", "D", "I")
TIMED = DIRECT + ("echo",)
INPUTS = {
    "city": 32,
    "city_padded": 128,
    "verb": 32,
    "number": 32,
    "subject": 32,
    "early": 64,
    "late": 64,
    "middle": 128,
    "long": 256,
    "full": 512,
    "15/8": 512,
}
# Same synthetic and natural full-length controls as round two.
CAPTURE = ("city", "early", "middle", "long", "full", "15/8")
STAGES = ("prepare", "main", "repeat", "profile", "profile2")


def options(stage):
    return dict(
        seed=5560 + STAGES.index(stage),
        repeats=19,
        warmup=3,
        batch=3 if stage.startswith("profile") else 1,
    )


def sequence(rng, cases, opts):
    for rep in range(-opts["warmup"], opts["repeats"]):
        order = list(cases)
        rng.shuffle(order)
        for case in order:
            calls = [(p, j) for p in opts.get("labels", TIMED) for j in range(3)]
            rng.shuffle(calls)
            yield rep, case, calls


def corpus_signature(rows):
    """Hash the identity, masking position, true word and device logits in corpus order."""
    from hashlib import sha256
    import json
    from audit_round4 import HASH

    indexed = {}
    for row in rows:
        if row.get("kind") != "accuracy" or "target" not in row:
            continue
        key = tuple(map(int, row["case"].split("/")))
        assert len(key) == 2 and row["size"] == 30522 and HASH.fullmatch(row["sha256"])
        value = [row[k] for k in ("case", "tokens", "rows", "position", "target", "sha256")]
        assert key not in indexed
        indexed[key] = value
    assert len(indexed) == 2067
    text = json.dumps([indexed[k] for k in sorted(indexed)], separators=(",", ":"))
    return sha256(text.encode()).hexdigest()


def historical_reference(path):
    """Rebuild the compact witness from round two's full, local validation run."""
    from hashlib import sha256
    from round4_cases import read

    rows = read(path)
    assert rows[0]["model"] == "bert" and rows[-1]["cases"] == 2067
    policies = ["linear", "inplace", "inplace@5120"]
    assert rows[0]["policies"] == policies
    signatures = {a: corpus_signature(r for r in rows if r.get("policy") == a) for a in policies}
    assert len(set(signatures.values())) == 1
    return dict(
        source="ub02/bert-full.jsonl",
        sha256=sha256(path.read_bytes()).hexdigest(),
        cases=2067,
        policies=signatures,
    )


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Rebuild the historical BERT logits reference")
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Keep assertions enabled")
    print(json.dumps(historical_reference(args.path), indent=2))
