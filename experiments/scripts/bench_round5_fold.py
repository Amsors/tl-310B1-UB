"""Native-budget supplement. Group rows with views, keeping the existing GELU operator."""

import argparse
from hashlib import sha256
from itertools import chain
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory

import torch
from tilelang import tvm
from tilelang.engine.ascend_ub import select_ub_tile
from tilelang.transform.pass_config import process_default_pass_config
from ub_transfer.ops import bias_gelu

from bench_instances import copy_libraries, resident_weights
from bench_transfer import ASSETS, bert_cases
from bert_round5 import (
    Switch,
    asset_hashes,
    bits,
    digest,
    natural_inputs,
    time_batches,
    timed_model,
)
from check_round4 import health
from common import Records
from inspect_ub import inspect_kernel
from plan_round5 import before_planning, flags, library, outcome
from round4_cases import read
from round5_bert import STAGES
from round5_cases import BUDGET
from round5_fold import CHOICES, FOLDS, FULL, TILES, WIDTH, arguments, settings
from trace_round5 import annotate_trace


def plans(records, stage, tmp):
    cfg = process_default_pass_config("ascendc", bias_gelu.__jit_impl__.pass_configs)
    cfg["tl.ascend_auto_sync"] = True

    def select(arm, choices):
        return select_ub_tile(bias_gelu, choices, budget=BUDGET, pass_configs=flags(cfg, arm))

    chosen = {}
    for key, arm in CHOICES.items():
        p = select(arm, [arguments(32, n) for n in TILES])
        records.add(
            "choice",
            label=key,
            selected=p.args,
            peak=p.peak,
            live=p.live,
            source=p.source_sha256,
            rejected=p.rejected,
        )
        chosen[key] = p
    assert len({chosen[k].source_sha256 for k in "ABC"}) == 1
    if stage == "prepare":
        prim = bias_gelu.__wrapped__(*chosen["D"].args)
        before = before_planning(prim, cfg)
        info, result = outcome(prim, cfg, before, "balanced", verify=False)
        ((_, body),) = before.functions_items()
        tvm.ir.assert_structural_equal(body.body, result.body)
        annotate_trace(info, result)
        assert info["source"] == chosen["D"].source_sha256
        records.add("trace", **info)

    kernels = {}
    for i, (key, shape) in enumerate(FOLDS.items(), 100):
        if key not in FULL and stage in ("main", "repeat"):
            continue
        p = chosen[key] if key in chosen else select("r3", [arguments(*shape)])
        assert p.args == arguments(*shape)
        kernel = p.compile()
        src = kernel.get_kernel_source()
        stats = inspect_kernel(src)
        assert stats["peak"] == stats["requested"] == p.peak == p.live
        assert stats["source_sha256"] == p.source_sha256
        expr = re.search(r"main_kernel<<<([^,]+),", src)[1].replace(" ", "").strip("()")
        n = shape[0] // shape[1]
        assert expr in (("rows",) if n == 1 else (f"rows*{n}", f"{n}*rows")), expr
        kernels[key] = [kernel] if stage == "prepare" else copy_libraries(kernel, tmp, i, records)
        records.add(
            "fold",
            label=key,
            args=p.args,
            source=p.source_sha256,
            peak=p.peak,
            factor=n,
            binary=sha256(Path(kernel.adapter.lib._name).read_bytes()).hexdigest(),
            buffers=stats["buffers"],
        )
    return kernels


class GroupedGelu:
    """Leave all other model slots untouched. Switch handles before entering a timed region."""

    def __init__(self, base, original, model, kernels, biases, records):
        self.base = base
        self.original = original
        self.model = model
        self.kernels = kernels
        self.biases = {}
        for index, tensor in enumerate(biases):
            assert tensor.shape == (WIDTH,) and tensor.dtype == torch.float32
            # Prepack once. The direct16 control can use a prefix of the same storage.
            expanded = tensor.cpu().repeat(32).npu()
            assert bits(expanded) == bits(tensor) * 32
            assert expanded.numel() * expanded.element_size() == 65536
            self.biases[tensor.data_ptr()] = {16: expanded[: 16 * WIDTH], 32: expanded}
            records.add(
                "bias", layer=index, original=digest(tensor), expanded=digest(expanded), bytes=65536
            )
        assert len(self.biases) == 2

    def grouped(self, x, bias):
        flat = x.view(-1, self.group * WIDTH)
        weight = self.biases[bias.data_ptr()][self.group]
        return self.kernel(flat, weight).view_as(x)

    def select(self, key, index=0):
        self.base.select("native", index)
        if key in ("native", "echo"):
            self.invoke = self.original
        else:
            self.group = FOLDS[key][0]
            self.kernel = self.kernels[key][index]
            self.invoke = self.grouped
        if self.model is not None:
            self.model.gelu = self.invoke


def activations(root, prep, biases=None):
    data = {}
    entries = {}
    if biases is None:
        biases = [None, None]
    for row in prep:
        if row["kind"] != "capture":
            continue
        name, index = row["tag"], row["layer"]
        raw = (root / "bert/inputs" / name).read_bytes()
        assert sha256(raw).hexdigest() == row["sha256"] and row["rows"] % 32 == 0
        x = torch.frombuffer(bytearray(raw[:-2048]), dtype=torch.float16)
        if biases[index] is None:
            biases[index] = torch.frombuffer(bytearray(raw[-2048:]), dtype=torch.float32).npu()
        assert bits(biases[index]) == raw[-2048:]
        data[name] = (x.view(row["rows"], WIDTH).npu(), biases[index])
        entries[name] = row["sha256"]
    assert len(data) == 12
    return biases, data, entries


def verify_activations(records, ctrl, data, entries, prepare):
    refs = {}
    ctrl.select("native")
    for name, args in data.items():
        result = ctrl.original(*args)
        refs[name] = digest(result)
        records.add("reference", tag=name, input=entries[name], sha256=refs[name])
        if prepare:
            assert torch.isfinite(result.cpu()).all()
            checks = {}
            for k in FOLDS:
                ctrl.select(k)
                result = ctrl.invoke(*args)
                assert result.shape == args[0].shape and result.dtype == args[0].dtype
                checks[k] = digest(result)
                assert checks[k] == refs[name], (name, k)
            records.add("activation", tag=name, hashes=checks)
    return refs


def validate(records, ctrl, model, manual, expected):
    other = (name for name, row in expected.items() if "target" in row)
    data = chain(((c.name, c.inputs) for c in manual), natural_inputs(expected, other))
    count = 0
    for name, args in data:
        hashes = {}
        for key in FULL:
            ctrl.select(key)
            y = model(*args)
            assert y.numel() == 30522 and y.dtype == torch.float32
            hashes[key] = digest(y)
            assert hashes[key] == expected[name]["sha256"], (name, key)
        count += 1
        records.add("checked", case=name, hashes=hashes)
        if count % 100 == 0 or count == 10:
            print("Verified", count, flush=True)
    assert count == 2077


@torch.inference_mode()
def run(root, stage):
    folder = root / "fold"
    opts = settings(stage)
    prep = read(root / "bert/prepare.jsonl")
    lib, assets = library(), asset_hashes()
    assert prep[0]["library"] == lib and prep[0]["assets"] == assets
    records = Records(folder / (stage + ".jsonl"))
    records.add("run", stage=stage, library=lib, assets=assets, **opts, **health())
    rng = random.Random(opts["seed"])
    with TemporaryDirectory(dir=folder) as tmp:
        native = Switch(records, stage, Path(tmp), native_only=True)
        profile = stage.startswith("profile")
        if profile:
            model = None
            original = native(bias_gelu, WIDTH, "float16", tiles=(512, 256, 128, 64))
            biases, data, entries = activations(root, prep)
        else:
            manual, build, _ = bert_cases(ASSETS)
            model = build(native)
            original = model.gelu
            assert len(native.slots) == 20
            weights = resident_weights(model)
            records.add("weights", **weights[0])
            biases = [layer.up_bias for layer in model.layers]
            if stage == "prepare":
                biases, data, entries = activations(root, prep, biases)
        kernels = plans(records, stage, Path(tmp))
        ctrl = GroupedGelu(native, original, model, kernels, biases, records)
        if profile or stage == "prepare":
            refs = verify_activations(records, ctrl, data, entries, stage == "prepare")
        if profile:
            time_batches(
                records, lambda name: ctrl.invoke(*data[name]), ctrl, data, refs, rng, opts
            )
        else:
            expected = {r["case"]: r for r in prep if r["kind"] == "accuracy"}
            if stage == "prepare":
                validate(records, ctrl, model, manual, expected)
            else:
                timed_model(records, manual, expected, model, ctrl, rng, opts)
            ctrl.select("native")
            assert resident_weights(model) == weights
        for tensor in biases:
            assert bits(ctrl.biases[tensor.data_ptr()][32]) == bits(tensor) * 32
    records.add("end", **health())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("stage", choices=STAGES)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Keep assertions enabled")
    run(args.folder, args.stage)
