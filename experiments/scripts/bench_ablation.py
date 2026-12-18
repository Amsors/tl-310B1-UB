"""Switch three groups of compiled kernels independently on one resident model."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import random
from statistics import median
from time import perf_counter_ns

from common import Records, board

# A bit selects inplace for one group. All-zero is linear, all-one is inplace.
# All retiled arms stay outside the factorial.
ARMS = [format(i, "03b") for i in range(8)] + ["tight"]
WIDE = [f"inplace@{n}" for n in (40960, 196352, 9216, 4096, 1792)]
MATRIX = {"prefill_gemm", "prefill_scores", "prefill_context", "simple_gemv"}
FOCUS = {"bert": "prefill_softmax", "rn": "batch_norm"}
CAP = {"bert": 5120, "rn": 12288}


def group(arch, op):
    return 0 if op in MATRIX else 1 if op == FOCUS[arch] else 2


def sources(arch):
    return ["linear", "inplace", f"inplace@{CAP[arch]}"] + (WIDE if arch == "rn" else [])


def arms(arch):
    return ARMS + WIDE if arch == "rn" else ARMS


def reference(root, arch):
    """Identify existing programs and inputs before collecting any new timing."""
    chunks, outputs, expected = defaultdict(list), {}, []
    with (root / (arch + "-time.jsonl")).open() as f:
        for r in map(json.loads, f):
            if r["kind"] == "kernel" and r["policy"] in sources(arch)[:3]:
                expected.append(r)
            if r["kind"] == "accuracy" and r["policy"] == "linear":
                name = "images" if arch == "rn" else "full" if r["rows"] == 512 else "short"
                chunks[name].append(r["case"])
                outputs[r["case"]] = r
        assert r["kind"] == "end"
    if arch == "rn":
        with (root / "rn-wide-time.jsonl").open() as f:
            for r in map(json.loads, f):
                if r["kind"] == "kernel" and r["policy"] in WIDE:
                    expected.append(r)
                if r["kind"] == "accuracy":
                    assert outputs[r["case"]]["sha256"] == r["sha256"]
            assert r["kind"] == "end"
    if arch == "bert":
        # All nine unpadded 512-token passages and the first nine padded to 512.
        with (root / "bert-full.jsonl").open() as f:
            for r in map(json.loads, f):
                if r["kind"] != "accuracy" or r["policy"] != "linear" or r["rows"] != 512:
                    continue
                name = "exact" if r["tokens"] == 512 else "padded"
                if name == "padded" and len(chunks[name]) == 9:
                    continue
                chunks[name].append(r["case"])
                outputs[r["case"]] = r
            assert r["kind"] == "end"
        assert len(chunks["padded"]) == len(chunks["exact"]) == 9
    return dict(chunks), outputs, expected


def natural_inputs(assets, outputs):
    from transformers import BertTokenizerFast
    from ub_transfer.bert import BertTiny

    tokenizer = BertTokenizerFast.from_pretrained(
        assets / "bert_uncased_L-2_H-128_A-2", local_files_only=True
    )
    corpus = json.loads((assets / "dev-v1.1.json").read_text())["data"]
    for name, record in outputs.items():
        if "target" not in record:
            continue
        article, index = map(int, name.split("/"))
        context = corpus[article]["paragraphs"][index]["context"]
        ids = tokenizer.encode(context, truncation=True, max_length=512)
        pos = record["position"]
        assert len(ids) == record["tokens"] and ids[pos] == record["target"]
        ids[pos] = tokenizer.mask_token_id
        yield name, BertTiny.prepare(ids, pos, 512)


class Switchboard:
    """Build weights once. Install the kernel choices outside each timed region."""

    name = "linear"

    def __init__(self, arch, records, plans=None):
        from bench_transfer import Program

        self.arch = arch
        compiled = {}
        self.programs = [Program(records, p, compiled) for p in (plans or sources(arch))]
        self.slots = []

    def __call__(self, factory, *args, tiles=None):
        extended = tiles
        if factory.__name__ == "batch_norm" and tiles:
            assert tiles[0] == 8
            extended = (32, 16) + tiles
        kernels = [
            p(factory, *args, tiles=extended if p.name in WIDE else tiles) for p in self.programs
        ]
        slot = [kernels[0]]
        self.slots.append((slot, kernels, group(self.arch, factory.__name__)))

        def invoke(*tensors):
            return slot[0](*tensors)

        return invoke

    def select(self, arm):
        choice = 2 if arm == "tight" else sources(self.arch).index(arm) if arm in WIDE else None
        for slot, kernels, index in self.slots:
            slot[0] = kernels[choice if choice is not None else int(arm[index])]


def run(args):
    import torch_npu  # noqa: F401

    from bench_transfer import ASSETS, bert_cases, resnet_cases

    chunks, outputs, _ = reference(args.output.parent, args.arch)
    if args.arch == "bert":
        cases, build, _ = bert_cases(ASSETS)
    else:
        cases, build, _ = resnet_cases(ASSETS, 8)
    inputs = {c.name: c.inputs for c in cases}
    if args.arch == "bert":
        inputs.update(natural_inputs(ASSETS, outputs))
    assert inputs.keys() == outputs.keys()
    policies = arms(args.arch)
    records = Records(args.output)
    records.add(
        "run",
        experiment="ablation",
        arch=args.arch,
        chunks=chunks,
        policies=policies,
        repeats=args.repeats,
        warmups=args.warmups,
        seed=args.seed,
        **board(),
    )
    switches = Switchboard(args.arch, records)
    model = build(switches)

    def choose(arm):
        switches.select(arm)
        return model

    measure_switches(args, records, inputs, outputs, policies, choose)


def measure_switches(args, records, inputs, outputs, policies, choose):
    import torch

    baseline = {}
    for arm in policies:
        model = choose(arm)
        for case, data in inputs.items():
            result = model(*data).cpu()
            digest = sha256(result.numpy().tobytes()).hexdigest()
            assert digest == outputs[case]["sha256"], (arm, case)
            baseline.setdefault(case, result.view(torch.int32))
            records.add("check", case=case, policy=arm, sha256=digest)
    rng = random.Random(args.seed)
    for repeat in range(1 - args.warmups, args.repeats + 1):
        examples = list(inputs)
        rng.shuffle(examples)
        for case in examples:
            order = policies.copy()
            rng.shuffle(order)
            data = inputs[case]
            for arm in order:
                model = choose(arm)
                torch.npu.synchronize()
                start = perf_counter_ns()
                result = model(*data)
                torch.npu.synchronize()
                ms = (perf_counter_ns() - start) * 1e-6
                assert torch.equal(result.cpu().view(torch.int32), baseline[case]), (arm, case)
                records.add(
                    "warmup" if repeat <= 0 else "request",
                    repeat=repeat,
                    case=case,
                    policy=arm,
                    ms=ms,
                )
        print(args.arch, "switches", repeat, flush=True)
    records.add("end", **board())


def contrasts(times, cases, repeats, extended=False):
    """Average over all four backgrounds at each level, keeping one pair per round."""
    from audit_round2 import paired_ms

    def mean(arms):
        count = len(arms) * len(cases)
        return {
            i: sum(times[i, c, arm] for c in cases for arm in arms) / count
            for i in range(1, repeats + 1)
        }

    def compare(off, on):
        a, b = mean(off), mean(on)
        return dict(
            **paired_ms(b, a),
            reference_ms=median(a.values()),
            delta_ms=median(b[i] - a[i] for i in a),
        )

    result = {}
    for idx, label in enumerate(("matrix", "focus", "other")):
        off, on = [[a for a in ARMS[:-1] if a[idx] == bit] for bit in "01"]
        result[label] = compare(off, on)
    result["inplace"] = compare(["000"], ["111"])
    result["tight"] = compare(["111"], ["tight"])
    result["tight_vs_linear"] = compare(["000"], ["tight"])
    if extended:
        for key in WIDE:
            result[key] = compare(["000"], [key])
            result[key + "_vs_fixed"] = compare(["111"], [key])
    return result


def summarize(root, rows):
    """Match sources to the original timed programs and outputs to their original digests."""
    meta = rows[0]
    arch = meta["arch"]
    chunks, outputs, expected = reference(root, arch)
    policies = arms(arch)
    assert chunks == meta["chunks"] and meta["policies"] == policies
    counts, times = check_switches(rows, outputs, expected, policies, sources(arch))
    return dict(
        kernels=counts,
        cases={name: len(cases) for name, cases in chunks.items()},
        checks=len(outputs) * len(policies),
        requests=len(outputs) * len(policies) * meta["repeats"],
        effects={
            k: contrasts(times, cases, meta["repeats"], extended=arch == "rn")
            for k, cases in chunks.items()
        },
    )


def check_switches(rows, outputs, expected, policies, plans):
    meta = rows[0]
    arch = meta["arch"]
    assert meta["policies"] == policies
    counts = [0, 0, 0]
    times, checks = {}, set()

    def signature(row):
        return row["policy"], row["factory"], tuple(row["args"])

    kernels = {signature(r): r for r in expected}
    assert len(kernels) == len(expected) == len(plans) * (20 if arch == "bert" else 37)
    for r in rows[1:-1]:
        if r["kind"] == "kernel":
            before = kernels.pop(signature(r))
            # Only the first caller of an identical compiled object can differ.
            assert before.keys() == r.keys() and all(
                r[k] == v for k, v in before.items() if k != "compiled_as"
            )
            index = group(arch, r["factory"])
            assert (index == 0) == (r["peak"] == 0)
            if r["policy"] == "linear":
                counts[index] += 1
            continue
        arm, case = r["policy"], r["case"]
        assert arm in policies and case in outputs
        if r["kind"] == "check":
            assert (arm, case) not in checks and r["sha256"] == outputs[case]["sha256"]
            checks.add((arm, case))
        else:
            i = r["repeat"]
            assert r["kind"] == ("request" if i > 0 else "warmup")
            assert 1 - meta["warmups"] <= i <= meta["repeats"]
            assert (i, case, arm) not in times and isfinite(r["ms"]) and r["ms"] > 0
            times[i, case, arm] = r["ms"]
    assert not kernels and len(checks) == len(outputs) * len(policies)
    assert len(times) == len(checks) * (meta["repeats"] + meta["warmups"])
    return counts, times


def main(experiment, description):
    import torch

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("arch", choices=("bert", "rn"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=314159)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=21)
    args = parser.parse_args()
    if not __debug__ or args.repeats < 1 or args.warmups < 0:
        parser.error("Enable assertions and use a positive repeat count and nonnegative warmups")
    with torch.inference_mode():
        experiment(args)


if __name__ == "__main__":
    main(run, __doc__)
