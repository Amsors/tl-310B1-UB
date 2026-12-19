"""Replan published shapes, inspect original model IR and measure planning separately."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter_ns

import tilelang
from tilelang import tvm
from tilelang.transform.pass_config import process_default_pass_config

from bench_quant_loop import single_vector
from bench_ub import CASES
from common import Records
from plan_round5 import flags, layout, library, outcome
from round4_cases import read, survey
from round5_cases import BUDGET, LABELS, R4
from scan_round4_models import cases as model_cases
from scan_ub import capture_input, example

SEED = 5351
REPEATS = 11
ARMS = tuple(LABELS.values())


def replay_inputs(group, family, args):
    prim, opts = example(family, args)
    if group in ("replay", "extra", "boundary", "rows"):
        prim = single_vector(prim)
    return prim, opts, capture_input(prim, opts)[0]


def verify_same(a, b):
    for key in ("status", "peak", "live", "attempted", "layout", "source", "versions", "fused"):
        assert a.get(key) == b.get(key), (key, a, b)


def scan(folder, prefix=None):
    records = Records(folder / "scan.jsonl")
    ref = R4 / "scan.jsonl"
    old = read(ref)[1:-1]
    records.add(
        "run",
        library=library(),
        reference=sha256(ref.read_bytes()).hexdigest(),
        arms=ARMS,
        budget=BUDGET,
    )
    totals = Counter()
    prior = []
    auto_sync = {}
    if prefix is not None:
        header, *prior = map(json.loads, prefix.read_bytes().splitlines())
        assert header == json.loads(records.path.read_text()) and len(prior) <= len(old)
    for i, (group, family, args, _) in enumerate(survey()):
        previous = old[i]
        assert (group, family, args) == (
            previous["group"],
            previous["family"],
            tuple(previous["args"]),
        )
        original = previous["arms"]
        # Pass options are properties of the factory. Validate them also for
        # resumed input and re-evaluate a legacy row if sync was not enabled.
        if family not in auto_sync:
            _, cfg = example(family, args)
            auto_sync[family] = bool(cfg.get("tl.ascend_auto_sync", False))
        sync = auto_sync[family]
        if i < len(prior) and (sync or prior[i].get("auto_sync") is False):
            row = prior[i]
            assert row["kind"] == "layout" and row["index"] == i
            assert (row["group"], row["family"], tuple(row["args"])) == (group, family, args)
            assert tuple(row["plans"]) == ARMS
            assert row.setdefault("auto_sync", sync) is sync
            for arm, info in row["plans"].items():
                totals[arm] += info["status"] == "fits"
            records.add(**row)
            continue
        prim, opts, before = replay_inputs(group, family, args)
        assert bool(opts.get("tl.ascend_auto_sync", False)) == sync
        signature = tvm.ir.structural_hash(before)
        rows = {}
        for arm in ARMS:
            if family == "flash":
                try:
                    outcome(prim, opts, before, arm)
                except tvm.error.TVMError as exc:
                    assert "Overlapping fixed UB buffers" in str(exc)
                    rows[arm] = dict(status="error", error="Overlapping fixed UB buffers")
                    continue
                raise AssertionError("Fixed-address conflict disappeared")
            verify = family in ("lstm", "rms", "quant_norm")
            info, _ = outcome(prim, opts, before, arm, verify=verify)
            rows[arm] = info
            if arm in original:
                for key in ("status", "live", "peak", "attempted", "source"):
                    if key in original[arm]:
                        assert info[key] == original[arm][key], (i, key, info, original[arm])
            elif arm == "capacity":
                verify_same(info, rows["r3" if rows["r3"]["status"] == "fits" else "both"])
            else:
                if rows["both"]["status"] == "fits":
                    assert info["status"] == "fits"
                if info["status"] == "fits":
                    label = {"keep": "r3", "elementwise": "point"}.get(
                        info.get("decision"), info.get("decision", "r3")
                    )
                    if label in original:
                        ref_plan = original[label]
                        assert info["peak"] == ref_plan["peak"]
                        if "source" in ref_plan:
                            assert info["source"] == ref_plan["source"]
            totals[arm] += info["status"] == "fits"
        assert signature == tvm.ir.structural_hash(before)
        records.add(
            "layout", index=i, group=group, family=family, args=args, auto_sync=sync, plans=rows
        )
        if i % 10 == 0:
            print(i, group, family, totals, flush=True)
    assert len(old) == i + 1
    records.add("end", fits=totals)
    print("Complete", totals)


def model_program(group, name, args):
    from ub_transfer import bert, classifier, resnet

    if group == "Qwen":
        assert CASES[name].args == args
        factory = CASES[name].factory
    else:
        module = bert if group == "BERT-Tiny" else resnet
        factory = getattr(module if hasattr(module, name) else classifier, name)
    opts = process_default_pass_config("ascendc", factory.__jit_impl__.pass_configs)
    opts["tl.ascend_auto_sync"] = True
    return factory.__wrapped__(*args), opts


def count_ops(func):
    tir = tvm.tir
    ops = Counter()

    def count(node):
        if isinstance(node, tir.For):
            ops["loops"] += 1
            if isinstance(node.body, tir.Evaluate):
                value = node.body.value
                if isinstance(value, tir.Call) and getattr(value.op, "name", "") in (
                    "tl.ascend_mul",
                    "tl.ascend_muls",
                ):
                    ops["row_mul_loops"] += 1
        if isinstance(node, tir.Broadcast):
            ops["tir.Broadcast"] += 1
        if isinstance(node, tir.Call):
            name = getattr(node.op, "name", "")
            if "broadcast" in name.lower() or name in (
                "tl.ascend_muls",
                "tl.ascend_mul",
                "tl.ascend_div",
                "tl.ascend_exp",
            ):
                ops[name] += 1
        return node

    tir.stmt_functor.ir_transform(func.body, None, count, ["tir.For", "tir.Broadcast", "tir.Call"])
    return dict(ops)


def models(folder):
    ref = R4 / "models.jsonl"
    previous = read(ref)[1:-1]
    records = Records(folder / "models.jsonl")
    records.add(
        "run", library=library(), reference=sha256(ref.read_bytes()).hexdigest(), budget=BUDGET
    )
    for i, (group, name, args) in enumerate(model_cases()):
        prior = previous[i]
        assert (group, name, args) == (prior["group"], prior["factory"], tuple(prior["args"]))
        prim, cfg = model_program(group, name, args)
        before, _ = capture_input(prim, cfg)
        ((_, f),) = before.functions_items()
        plans = {}
        for arm in (*ARMS, "inplace", "coalesce"):
            info, body = outcome(prim, cfg, before, arm, verify=False)
            assert info["status"] == "fits"
            if arm == "r3":
                baseline = body
                assert prior["variants"]["r3"]["source"] == info["source"]
            elif arm != "inplace":
                tvm.ir.assert_structural_equal(baseline.body, body.body)
                if arm != "coalesce":
                    verify_same(info, plans["r3"])
            if name == "bias_gelu":
                info["addresses"] = layout(body)
            plans[arm] = info
        print(
            i,
            group,
            name,
            plans["r3"]["peak"],
            plans["inplace"]["peak"],
            plans["coalesce"]["peak"],
            flush=True,
        )
        records.add(
            "model",
            index=i,
            group=group,
            factory=name,
            args=args,
            initial=count_ops(prim),
            planning=count_ops(f),
            plans=plans,
        )
    assert i + 1 == len(previous)
    records.add("end")


def measure(folder):
    # Restrict the four-way comparison to the same successful input modules.
    all_rows = read(folder / "scan.jsonl")
    assert all_rows[0]["library"] == library()
    rows = [
        r
        for r in all_rows[1:-1]
        if r["group"] == "examples" and r["plans"]["r3"]["status"] == "fits"
    ]
    assert len(rows) == 227
    records = Records(folder / "pass.jsonl")
    records.add("run", library=library(), repeats=REPEATS, seed=SEED, arms=ARMS)
    rng = random.Random(SEED)
    rng.shuffle(rows)
    planner = tilelang.transform.AscendMemoryPlanning()
    for i, r in enumerate(rows):
        _, cfg, before = replay_inputs("examples", r["family"], tuple(r["args"]))
        original = tvm.ir.structural_hash(before)
        configs = {a: flags(cfg, a) for a in ARMS}
        times, values = [], {}
        for _ in range(REPEATS + 1):
            sample = {}
            for arm in rng.sample(ARMS, len(ARMS)):
                with tvm.transform.PassContext(opt_level=3, config=configs[arm]):
                    start = perf_counter_ns()
                    planned = planner(before)
                    sample[arm] = perf_counter_ns() - start
                ((_, func),) = planned.functions_items()
                a = func.attrs
                assert int(a["tl.ascend_ub_bytes"]) == r["plans"][arm]["peak"]
                assert int(a["tl.ascend_ub_live_bytes"]) == r["plans"][arm]["live"]
                detail = (
                    tvm.ir.structural_hash(func.body),
                    layout(func),
                    str(a.get("tl.ascend_ub_decision", "")),
                )
                if arm not in values:
                    assert (
                        sha256(json.dumps(detail[1]).encode()).hexdigest()
                        == r["plans"][arm]["layout"]
                    )
                    assert detail[2] == r["plans"][arm].get("decision", "")
                assert values.setdefault(arm, detail) == detail
                # Release this result outside the next arm's timed region.
                del planned, func, a
            times.append(sample)
        assert tvm.ir.structural_hash(before) == original
        records.add("measure", index=r["index"], times_ns=times)
        if i % 10 == 0:
            print(i, r["family"], flush=True)
    records.add("end")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    jobs = {"scan": scan, "models": models, "pass": measure}
    parser.add_argument("job", choices=jobs)
    parser.add_argument(
        "--prefix", type=Path, help="Recheck a partial static scan in a fresh output"
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Keep assertions enabled")
    if args.prefix is not None:
        if args.job != "scan":
            parser.error("Only the untimed static scan supports --prefix")
        scan(args.folder, args.prefix)
    else:
        jobs[args.job](args.folder)
