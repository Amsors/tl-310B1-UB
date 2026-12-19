"""Replan the original masked language model. Reuse its real inputs for device profiles."""

import argparse
from hashlib import sha256
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import torch
import torch_npu  # noqa: F401
from tilelang.engine.ascend_ub import select_ub_tile
from tilelang.transform.pass_config import process_default_pass_config

from bench_instances import copy_libraries, resident_weights
from bench_transfer import ASSETS, bert_cases, evaluate, load_bert
from check_round4 import health
from common import Records
from eval_transfer import masked_paragraphs
from inspect_ub import inspect_kernel
from plan_round5 import flags, library
from round4_cases import read
from round5_bert import CAPTURE, DIRECT, INPUTS, PLANS, STAGES, options, sequence


def bits(tensor):
    return tensor.cpu().contiguous().numpy().tobytes()


def digest(tensor):
    return sha256(bits(tensor)).hexdigest()


def asset_hashes():
    assets = ASSETS / "bert_uncased_L-2_H-128_A-2"
    return {
        path.name: sha256(path.read_bytes()).hexdigest()
        for path in (
            ASSETS / "dev-v1.1.json",
            assets / "model.safetensors",
            assets / "config.json",
            assets / "vocab.txt",
        )
    }


class Switch:
    """Switch exact, compiled operators outside the timed region for one weight allocation."""

    def __init__(self, records, stage, tmp, *, native_only=False):
        self.records = records
        self.stage = stage
        self.tmp = tmp
        self.native_only = native_only
        self.slots = []
        self.compiled = {}
        self.capture = None

    def __call__(self, factory, *args, tiles=None):
        choices = [args + ((v,) if type(v) is int else v) for v in (tiles or [()])]
        cfg = process_default_pass_config("ascendc", factory.__jit_impl__.pass_configs)
        cfg["tl.ascend_auto_sync"] = True
        kernels = {}
        gelu = factory.__name__ == "bias_gelu" and args[0] == 512
        for key, (arm, budget) in PLANS.items():
            if self.native_only and key != "native":
                continue
            plan = select_ub_tile(
                factory, choices, budget=budget, pass_configs=flags(cfg, arm, budget)
            )
            identity = factory, plan.args, plan.source_sha256
            if identity not in self.compiled:
                print("Compile", key, factory.__name__, plan.args, flush=True)
                k = plan.compile()
                if self.stage == "prepare":
                    copies = [k]
                else:
                    copies = copy_libraries(k, self.tmp, len(self.compiled), self.records)
                self.compiled[identity] = copies
            kernels[key] = copies = self.compiled[identity]
            k = copies[0]
            src = k.get_kernel_source()
            stats = inspect_kernel(src)
            assert stats["source_sha256"] == plan.source_sha256
            assert plan.live <= stats["peak"] == plan.peak == stats["requested"] <= budget
            if gelu:
                expr = re.search(r"main_kernel<<<([^,]+),", src)[1]
                assert expr.replace(" ", "").strip("()") in (
                    ("rows",) if plan.args[-1] == 512 else ("rows*2", "2*rows")
                ), expr
            self.records.add(
                "kernel",
                factory=factory.__name__,
                args=args,
                policy=key,
                budget=budget,
                selected=plan.args,
                rejected=plan.rejected,
                source=plan.source_sha256,
                normalized=stats["normalized_sha256"],
                binary=sha256(Path(k.adapter.lib._name).read_bytes()).hexdigest(),
                peak=plan.peak,
                live=plan.live,
            )
        if not self.native_only:
            assert kernels["B"] is kernels["C"] is kernels["A"]
            if gelu:
                assert len({id(kernels[p]) for p in DIRECT}) == len(DIRECT)
            else:
                assert kernels["native"] is kernels["D"] is kernels["A"]
        slot = [kernels["native"][0]]
        self.slots.append((slot, kernels))

        def invoke(*tensors):
            if gelu and self.capture is not None:
                self.capture.append(tuple(bits(t) for t in tensors))
            return slot[0](*tensors)

        return invoke

    def select(self, key, index=0):
        for slot, kernels in self.slots:
            slot[0] = kernels["A" if key == "echo" else key][index]


def validate(folder, records, model, control, manual, label):
    original, tokens = load_bert(ASSETS)
    natural = masked_paragraphs(ASSETS, original, tokens)
    root = folder / "inputs"
    root.mkdir()
    count = 0
    from itertools import chain

    for case in chain(manual, natural):
        # Compare all logits and also preserve the device hash for reuse by both processes.
        hashes = {}
        for key in PLANS:
            control.select(key)
            if key == "native" and case.name in CAPTURE:
                control.capture = []
            logits = model(*case.inputs).cpu()
            if control.capture is not None:
                assert len(control.capture) == 2
                for i, pair in enumerate(control.capture):
                    data, bias = pair
                    tag = f"{case.name.replace('/', '-')}-{i}"
                    (root / tag).write_bytes(data + bias)
                    records.add(
                        "capture",
                        case=case.name,
                        layer=i,
                        tag=tag,
                        rows=case.details["rows"],
                        sha256=sha256(data + bias).hexdigest(),
                    )
                control.capture = None
            if key == "native":
                evaluate(records, key, case, logits, label, {}, verbose=False)
                reference = logits.view(torch.int32)
            assert torch.equal(reference, logits.view(torch.int32)), (key, case.name)
            hashes[key] = digest(logits)
        records.add("checked", case=case.name, hashes=hashes)
        count += 1
        if count % 100 == 0 or count == 10:
            print("Validated", count, flush=True)
    assert count == 2077


def natural_inputs(expected, names):
    """Recreate the same masked positions and shapes without repeating CPU inference."""
    from transformers import BertTokenizerFast
    from ub_transfer.bert import BertTiny
    import json

    corpus = json.loads((ASSETS / "dev-v1.1.json").read_text())["data"]
    tok = BertTokenizerFast.from_pretrained(
        ASSETS / "bert_uncased_L-2_H-128_A-2", local_files_only=True
    )
    for name in names:
        a, i = map(int, name.split("/"))
        ids = tok.encode(corpus[a]["paragraphs"][i]["context"], truncation=True, max_length=512)
        row = expected[name]
        pos = row["position"]
        assert len(ids) == row["tokens"] and ids[pos] == row["target"]
        ids[pos] = tok.mask_token_id
        yield name, BertTiny.prepare(ids, pos, row["rows"])


def timed_model(records, manual, expected, model, control, rng, opts):
    data = {c.name: c.inputs for c in manual}
    data.update(natural_inputs(expected, ["15/8"]))
    assert list(data) == list(INPUTS)

    def call(case):
        return model(*data[case])

    time_batches(records, call, control, data, {k: expected[k]["sha256"] for k in data}, rng, opts)


def time_batches(records, call, control, cases, hashes, rng, opts):
    for rep, case, calls in sequence(rng, cases, opts):
        values = []
        for key, index in calls:
            control.select(key, index)
            torch.npu.synchronize()
            start = perf_counter_ns()
            for _ in range(opts["batch"]):
                result = call(case)
            torch.npu.synchronize()
            elapsed = perf_counter_ns() - start
            assert digest(result) == hashes[case], (case, key, index)
            values.append((key, index, elapsed))
        records.add("batch", case=case, repeat=rep, times_ns=values)
        if case == next(iter(cases)):
            print("Round", rep, flush=True)


def profile(folder, records, control, prep, rng, opts):
    from ub_transfer.ops import bias_gelu

    op = control(bias_gelu, 512, "float16", tiles=(512, 256, 128, 64))
    data, hashes = {}, {}
    for capture in prep:
        if capture["kind"] != "capture":
            continue
        tag = capture["tag"]
        raw = (folder / "inputs" / tag).read_bytes()
        assert sha256(raw).hexdigest() == capture["sha256"]
        n = capture["rows"]
        assert len(raw) == 512 * (n * 2 + 4)
        x = torch.frombuffer(bytearray(raw[:-2048]), dtype=torch.float16).reshape(n, 512)
        bias = torch.frombuffer(bytearray(raw[-2048:]), dtype=torch.float32)
        data[tag] = x.npu(), bias.npu()
        hashes[tag] = digest(op(*data[tag]))
        records.add("reference", tag=tag, sha256=hashes[tag], input=capture["sha256"])
    assert len(data) == 2 * len(CAPTURE)
    time_batches(records, lambda name: op(*data[name]), control, data, hashes, rng, opts)


@torch.inference_mode()
def run(root, stage):
    folder = root / "bert"
    opts = options(stage)
    lib = library()
    assert read(root / "models.jsonl")[0]["library"] == lib
    records = Records(folder / (stage + ".jsonl"))
    assets = asset_hashes()
    records.add("run", stage=stage, library=lib, assets=assets, **opts, **health())
    rng = random.Random(opts["seed"])
    if stage != "prepare":
        prep = read(folder / "prepare.jsonl")
        assert prep[0]["assets"] == assets and prep[0]["library"] == lib
    with TemporaryDirectory(dir=folder) as tmp:
        control = Switch(records, stage, Path(tmp))
        if stage.startswith("profile"):
            profile(folder, records, control, prep, rng, opts)
        else:
            manual, build, label = bert_cases(ASSETS)
            model = build(control)
            assert len(control.slots) == 20
            weights = resident_weights(model)
            records.add("weights", **weights[0])
            if stage == "prepare":
                validate(folder, records, model, control, manual, label)
            else:
                expected = {r["case"]: r for r in prep if r["kind"] == "accuracy"}
                timed_model(records, manual, expected, model, control, rng, opts)
            assert resident_weights(model) == weights
    records.add("end", **health())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("stage", choices=STAGES)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Keep assertions enabled")
    run(args.folder, args.stage)
