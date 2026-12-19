"""Check the real-model controlled experiment, including its two device traces."""

from collections import defaultdict
import json
from math import isfinite
import random
from types import SimpleNamespace

from audit_round4 import HASH
from audit_round4_timing import (
    Tasks,
    center,
    evidence,
    handle_spread,
    metadata_sensitivity,
    summarize_samples,
)
from audit_round5_timing import DEVICE, HOST, control_data, describe, effects, handle_order
from round4_cases import read
from round5_bert import CAPTURE, DIRECT, INPUTS, PLANS, TIMED, corpus_signature, options, sequence
from round5_cases import DATA

CONTRASTS = (("D", "A"), ("D", "native"), ("D", "I"), ("native", "A"), ("echo", "A"))


def check_kernel_set(rows, models):
    gelu = {}
    for model in models:
        changed = model["factory"] == "bias_gelu" and model["args"][0] == 512
        items = {}
        for label, (arm, budget) in PLANS.items():
            row = next(rows)
            assert row["kind"] == "kernel" and row["factory"] == model["factory"]
            assert row["args"] == model["args"][: len(row["args"])]
            assert row["policy"] == label and row["budget"] == budget
            assert all(HASH.fullmatch(row[k]) for k in ("source", "normalized", "binary"))
            assert 0 <= row["live"] <= row["peak"] <= budget
            if changed and label not in ("native", "D"):
                before = model["plans"][arm]
                assert row["rejected"] == [[model["args"], before["peak"], before["live"]]]
                assert row["selected"] == [512, "float16", 256] and row["peak"] == 3072
            else:
                before = model["plans"]["coalesce" if changed and label == "D" else arm]
                assert not row["rejected"] and row["selected"] == model["args"]
                assert all(row[k] == before[k] for k in ("peak", "live", "source"))
            items[label] = row
        assert items["A"]["source"] == items["B"]["source"] == items["C"]["source"]
        if changed:
            gelu = items
            assert items["native"]["normalized"] == items["D"]["normalized"]
            assert items["A"]["normalized"] == items["I"]["normalized"]
            for k in ("binary", "source"):
                assert len({items[p][k] for p in DIRECT}) == len(DIRECT)
        else:
            assert items["native"]["source"] == items["A"]["source"] == items["D"]["source"]
    assert gelu and next(rows, None) is None
    return gelu


def accuracy(stream):
    examples = {}
    captures = {}
    for row in stream:
        if row["kind"] == "capture":
            k = row["case"]
            assert k in CAPTURE and row["rows"] == INPUTS[k]
            tag = f"{k.replace('/', '-')}-{row['layer']}"
            assert tag not in captures and row["tag"] == tag and HASH.fullmatch(row["sha256"])
            captures[tag] = row
            continue
        assert row["kind"] == "accuracy" and row["policy"] == "native" and row["size"] == 30522
        k = row["case"]
        assert k not in examples and HASH.fullmatch(row["sha256"])
        assert 0 <= row["position"] < row["tokens"] <= row["rows"] <= 512
        assert row["rows"] in (32, 64, 128, 256, 512)
        assert row["top1"] == (row["cpu"][0] == row["npu"][0])
        assert row["top5_overlap"] == len(set(row["cpu"]) & set(row["npu"]))
        assert all(
            len(set(row[a])) == 5 and all(0 <= i < 30522 for i in row[a]) for a in ("cpu", "npu")
        )
        assert isfinite(row["cosine"]) and 0.999 <= row["cosine"] <= 1.00001
        assert 0 <= row["mean_error"] <= row["max_error"] and isfinite(row["max_error"])
        checked = next(stream)
        assert checked["kind"] == "checked" and checked["case"] == k
        assert checked["hashes"] == {key: row["sha256"] for key in PLANS}
        examples[k] = row
    assert list(captures) == [f"{k.replace('/', '-')}-{j}" for k in CAPTURE for j in range(2)]
    assert len(examples) == 2077 and all(examples[k]["rows"] == v for k, v in INPUTS.items())
    groups = {}
    for name, category, count in (("manual", False, 10), ("natural", True, 2067)):
        rows = [r for r in examples.values() if ("target" in r) == category]
        assert len(rows) == count
        metrics = dict(
            count=count,
            top1=sum(r["top1"] for r in rows),
            different=[r["case"] for r in rows if not r["top1"]],
            min_cosine=min(r["cosine"] for r in rows),
            max_error=max(r["max_error"] for r in rows),
        )
        if category:
            metrics["hits"] = {
                arm: sum(r[arm][0] == r["target"] for r in rows) for arm in ("cpu", "npu")
            }
        groups[name] = metrics
    previous = json.loads((DATA / "bert-reference.json").read_text())
    assert previous["cases"] == 2067 and HASH.fullmatch(previous["sha256"])
    assert set(previous["policies"]) == {"linear", "inplace", "inplace@5120"}
    aggregate = corpus_signature(examples.values())
    assert set(previous["policies"].values()) == {aggregate}
    groups["natural"]["round2_sha256"] = aggregate
    return groups, captures


def read_common(folder, lib, stage, assets=None, *, config=options):
    run, stream = control_data(folder, stage, lib)
    if assets is not None:
        assert assets == run["assets"]
    assert len(run["assets"]) == 4 and all(HASH.fullmatch(v) for v in run["assets"].values())
    assert all(run[k] == v for k, v in config(stage).items())
    kernels, seen = [], set()
    row = next(stream)
    while row["kind"] in ("loads", "kernel"):
        load = None
        if row["kind"] == "loads":
            load = row
            row = next(stream)
            assert row["kind"] == "kernel"
        code = row["source"]
        if stage != "prepare" and code not in seen:
            assert load and load["distinct"] == 3 and load["source_sha256"] == code
            assert load["library_sha256"] == [row["binary"]] * 3
        else:
            assert load is None
        seen.add(code)
        kernels.append(row)
        row = next(stream)
    if stage.startswith("profile"):
        from itertools import chain

        return run, kernels, None, chain([row], stream)
    assert (
        row["kind"] == "weights"
        and row["bytes"] > 0
        and row["tensors"] > 0
        and HASH.fullmatch(row["sha256"])
    )
    return run, kernels, row, stream


def read_prepare(root, lib):
    folder = root / "bert"
    models = [r for r in read(root / "models.jsonl")[1:-1] if r["group"] == "BERT-Tiny"]
    run, kernels, weights, stream = read_common(folder, lib, "prepare")
    gelu = check_kernel_set(iter(kernels), models)
    metrics, captures = accuracy(stream)
    return dict(
        weights=weights,
        kernels=kernels,
        gelu=gelu,
        accuracy=metrics,
        captures=captures,
        assets=run["assets"],
    )


def read_batches(stream, opts, cases, tasks, block_count):
    """Replay the exact handle order, including warm-ups and three profiled invocations."""
    counts = None
    samples = defaultdict(lambda: defaultdict(dict))
    rng = random.Random(opts["seed"])
    for rep, case, order in sequence(rng, cases, opts):
        row = next(stream)
        assert row["kind"] == "batch" and (row["repeat"], row["case"]) == (rep, case)
        assert [(p, i) for p, i, _ in row["times_ns"]] == order
        for name, index, ns in row["times_ns"]:
            assert type(ns) is int and ns > 0
            key = case, name
            if tasks:
                blocks = block_count(cases[case]["rows"], name)
                missing = tasks.missing
                elapsed = tasks.get(
                    SimpleNamespace(family="gelu", blocks=blocks),
                    opts["batch"],
                    key if rep >= 0 else None,
                )
                if rep >= 0 and tasks.missing != missing:
                    tasks.incomplete[key].add(rep)
            else:
                elapsed = ns / 1000
            if rep >= 0:
                samples[key][rep][index] = elapsed
    assert next(stream, None) is None
    if tasks:
        counts = tasks.finish()
        assert counts[0] == len(cases) * (
            1
            + 3
            * len(opts.get("labels", TIMED))
            * (opts["warmup"] + opts["repeats"])
            * opts["batch"]
        )
    return samples, counts


def measure(root, lib, prep, stages):
    folder = root / "bert"
    profile = stages == DEVICE
    cases = prep["captures"] if profile else INPUTS
    results = {k: {label: {} for label in TIMED} for k in cases}
    counts = {}
    refs = {}
    for stage in stages:
        opts = options(stage)
        _, kernels, weights, stream = read_common(folder, lib, stage, prep["assets"])
        tasks = None
        if profile:
            assert kernels == list(prep["gelu"].values())
            tasks = Tasks(evidence(folder, stage + ".csv"), ops={"gelu": "main_kernel"})
            for case, entry in cases.items():
                row = next(stream)
                assert (
                    row["kind"] == "reference"
                    and row["tag"] == case
                    and row["input"] == entry["sha256"]
                )
                assert HASH.fullmatch(row["sha256"]) and refs.setdefault(case, row) == row
                tasks.get(SimpleNamespace(family="gelu", blocks=entry["rows"]), 1)
        else:
            assert kernels == prep["kernels"] and weights == prep["weights"]

        def block_count(rows, label):
            arm = prep["gelu"]["A" if label == "echo" else label]
            return rows * (512 // arm["selected"][-1])

        samples, n = read_batches(stream, opts, cases, tasks, block_count)
        if tasks:
            counts[stage] = n
        summarize_samples(results, samples, stage, tasks)
    return dict(cases=results, tasks=counts)


def estimates(data, pairs, *, profile, detail):
    stages = DEVICE if profile else HOST
    items = {}
    for case, rows in data["cases"].items():
        items[case] = dict(
            us={label: center(r, profile) for label, r in rows.items()},
            change={a + "_vs_" + b: effects(rows[a], rows[b], stages, detail) for a, b in pairs},
        )
    info = {
        "handle_order": {
            a + "_vs_" + b: handle_order(((r[a], r[b]) for r in data["cases"].values()), stages)
            for a, b in pairs
        },
        "comparisons": {
            a + "_vs_" + b: describe({k: v["change"][a + "_vs_" + b] for k, v in items.items()})
            for a, b in pairs
        },
    }
    if profile:
        info.update(
            tasks=data["tasks"], handles=handle_spread(data), quality=metadata_sensitivity(data)
        )
    if detail:
        info["cases"] = items
    return info


def report(root, lib, detail=False):
    prep = read_prepare(root, lib)
    result = {
        "accuracy": prep["accuracy"],
        "weights": prep["weights"],
        "gelu": {p: [r["selected"][-1], r["peak"]] for p, r in prep["gelu"].items()},
    }
    for key, stages in (("model", HOST), ("encoder", DEVICE)):
        data = measure(root, lib, prep, stages)
        result[key] = estimates(data, CONTRASTS, profile=stages == DEVICE, detail=detail)
    return result
