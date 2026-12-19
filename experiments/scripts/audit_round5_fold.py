"""Check the native-budget row grouping experiment using the original model as a witness."""

from collections import Counter
import json
from types import SimpleNamespace

from audit_round4 import HASH
from audit_round4_timing import Tasks, center, evidence, summarize_samples
from audit_round5_bert import estimates, read_batches, read_common, read_prepare as original
from audit_round5_timing import DEVICE, HOST
from round5_bert import INPUTS
from round5_cases import BUDGET
from round5_fold import CHOICES, FOLDS, FULL, MODEL, OP, WIDTH, arguments, blocks, settings
from round5_gelu import lifetimes

PAIRS = (
    ("D", "A"),
    ("D", "direct16"),
    ("D", "native"),
    ("A", "native"),
    ("direct16", "native"),
    ("A", "direct16"),
    ("echo", "native"),
)


def choices(stream):
    selected = {}
    for key in CHOICES:
        row = next(stream)
        assert (row["kind"], row["label"]) == ("choice", key)
        assert HASH.fullmatch(row["source"])
        assert row["selected"] == list(arguments(32, 32 if key == "D" else 16))
        if key == "D":
            assert row["rejected"] == []
            assert row["live"] == row["peak"] == 10 * WIDTH * 32 <= BUDGET
        else:
            assert row["live"] == row["peak"] == 12 * WIDTH * 16 <= BUDGET
            missed = 12 * WIDTH * 32
            assert missed > BUDGET
            assert row["rejected"] == [[list(arguments(32, 32)), missed, missed]]
        selected[key] = row
    assert len({selected[k]["source"] for k in "ABC"}) == 1
    assert len({selected[k]["source"] for k in "ADI"}) == 3
    return selected


def check_programs(stream, stage):
    picked = choices(stream)
    trace = None
    if stage == "prepare":
        trace = next(stream)
        assert trace["kind"] == "trace" and trace["decision"] == "coalesce"
        assert trace["base_bytes"] == 196608 and trace["reason"] == "pressure"
        assert trace["source"] == picked["D"]["source"] and trace["merged"] == 6
        assert lifetimes(trace)["usage"][3] == 163840
    kernels = {}
    for key, shape in FOLDS.items():
        if stage in HOST and key not in FULL:
            continue
        load = None if stage == "prepare" else next(stream)
        row = next(stream)
        assert row["kind"] == "fold" and row["label"] == key
        assert row["args"] == list(arguments(*shape)) and row["factor"] == shape[0] // shape[1]
        assert all(HASH.fullmatch(row[k]) for k in ("source", "binary"))
        if load is not None:
            assert load["kind"] == "loads" and load["distinct"] == 3
            assert load["source_sha256"] == row["source"]
            assert load["library_sha256"] == [row["binary"]] * 3
        if key in picked:
            assert all(row[k] == picked[key][k] for k in ("source", "peak"))
        if key == "D" and trace is not None:
            assert row["buffers"] == trace["trace"]["buffers"]
        assert row["peak"] == (10 if key == "D" else 12) * row["args"][-1]
        assert max(sum(v) for v in row["buffers"].values()) == row["peak"]
        kernels[key] = row
    assert len({v["binary"] for v in kernels.values()}) == len(kernels)
    biases = [next(stream), next(stream)]
    for i, bias in enumerate(biases):
        assert (bias["kind"], bias["layer"], bias["bytes"]) == ("bias", i, 65536)
        assert all(HASH.fullmatch(bias[k]) for k in ("original", "expanded"))
    assert biases[0]["original"] != biases[1]["original"]
    return picked, kernels, biases


def read_stage(root, lib, prep, stage):
    _, native, weights, stream = read_common(
        root / "fold", lib, stage, prep["assets"], config=settings
    )
    if stage in DEVICE:
        assert native == [prep["gelu"]["native"]]
    else:
        assert native == [r for r in prep["kernels"] if r["policy"] == "native"]
        assert prep["weights"] == weights
    return check_programs(stream, stage), stream


def validate(root, lib, prep):
    records, stream = read_stage(root, lib, prep, "prepare")
    refs = {}
    for name, entry in prep["captures"].items():
        ref = next(stream)
        assert (ref["kind"], ref["tag"], ref["input"]) == ("reference", name, entry["sha256"])
        assert HASH.fullmatch(ref["sha256"])
        row = next(stream)
        assert row["kind"] == "activation" and row["tag"] == name
        assert row["hashes"] == dict.fromkeys(FOLDS, ref["sha256"])
        refs[name] = ref
    names = []
    for line in evidence(root / "bert", "prepare.jsonl").splitlines():
        old = json.loads(line)
        if old["kind"] != "accuracy":
            continue
        row = next(stream)
        assert (row["kind"], row["case"]) == ("checked", old["case"])
        assert row["hashes"] == dict.fromkeys(FULL, old["sha256"])
        names.append(old["case"])
    assert len(set(names)) == len(names) == 2077 and next(stream, None) is None
    return records, refs


def measure(root, lib, prep, records, refs, stages):
    profile = stages == DEVICE
    cases = prep["captures"] if profile else INPUTS
    labels = OP if profile else MODEL
    results = {k: {label: {} for label in labels} for k in cases}
    counts = {}
    for stage in stages:
        (picked, kernels, biases), stream = read_stage(root, lib, prep, stage)
        assert picked == records[0] and biases == records[2]
        assert all(row == records[1][k] for k, row in kernels.items())
        tasks = None
        if profile:
            # The original host process produced the inputs, the two separate
            # profilers and the fold checks must all agree on the reference.
            baseline = [
                r
                for r in map(json.loads, evidence(root / "bert", stage + ".jsonl").splitlines())
                if r["kind"] == "reference"
            ]
            assert baseline == list(refs.values())
            tasks = Tasks(evidence(root / "fold", stage + ".csv"), ops={"gelu": "main_kernel"})
            for name, capture in cases.items():
                assert next(stream) == refs[name]
                tasks.get(SimpleNamespace(family="gelu", blocks=capture["rows"]), 1)
        samples, n = read_batches(stream, settings(stage), cases, tasks, blocks)
        if tasks:
            counts[stage] = n
        summarize_samples(results, samples, stage, tasks)
    return dict(cases=results, tasks=counts)


def report(root, lib, detail=False):
    prep = original(root, lib)
    records, refs = validate(root, lib, prep)
    result = dict(
        inputs=2077,
        captures=len(refs),
        extra_bias_bytes=sum(b["bytes"] for b in records[2]),
        selected={k: [r["selected"][-1], r["peak"]] for k, r in records[0].items()},
    )
    for name, stages in (("model", HOST), ("encoder", DEVICE)):
        data = measure(root, lib, prep, records, refs, stages)
        profile = stages == DEVICE
        pairs = PAIRS + (tuple(("D", k) for k in FOLDS if k not in FULL) if profile else ())
        result[name] = estimates(data, pairs, profile=profile, detail=detail)
        if profile:
            fastest = {k: min(FOLDS, key=lambda x: center(v[x])) for k, v in data["cases"].items()}
            result[name]["fastest_grouped"] = Counter(fastest.values())
    return result
