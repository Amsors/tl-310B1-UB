"""Lower the frozen M300 candidates before timing. A non-budget error stops the run."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import tilelang
from tilelang import tvm
from tilelang.engine.ascend_ub import m300_ub_policy

from bench_quant_loop import single_vector
from bench_ub import check_offsets, init_bytes
from bench_ub_split import ORIGINS, undo_names
from common import Records
from round4_cases import ARMS, supports_int8_store
from round4_lstm_columns import half_row_kernel
from round5_cases import AUTOMATIC, BUDGET, SUITES, cases, check_inputs
from round5_grid import ALL, grid_path, manifest, predictions, read_grid, read_split
from round5_split import ARMS as SPLIT_ARMS, protocol, split_cases
from scan_round4 import config, inspect_fusion
from scan_ub import capture_input, example


def library():
    return sha256(Path(tilelang._LIB_PATH).read_bytes()).hexdigest()


def flags(opts, arm, budget=BUDGET):
    if arm in ARMS:
        result = config(opts, arm)
    elif arm == "inplace":
        result = {**config(opts, "r3"), "tl.ascend_ub_strategy": "inplace"}
    else:
        # A standalone policy supplies auto-sync by default. During replay all
        # four arms must inherit the original factory's sync choice, including
        # an absent key (manual synchronization). In that case the guard skips
        # rewriting, just as it does in the manual controls.
        overrides = m300_ub_policy(arm, budget=budget)
        overrides.pop("tl.ascend_auto_sync")
        result = {**opts, **overrides}
    result["tl.ascend_ub_budget"] = budget
    return result


def program(v):
    prim, cfg = example(v.family, v.kernel_args)
    if v.half:
        prim = half_row_kernel(prim, v.kernel_args)
    if v.family == "quant_norm":
        assert supports_int8_store(v.args)
        prim = single_vector(prim)
    return prim, cfg


def before_planning(prim, cfg):
    module, failure = capture_input(prim, cfg)
    if failure and "UB layout exceeds budget:" not in failure:
        raise RuntimeError(failure)
    return module


def layout(func):
    attrs = func.attrs
    return sorted(
        (v.name, int(x), int(attrs["size_map"][v]))
        for v, x in attrs["address_map"].items()
        if v.type_annotation.storage_scope == "shared.ub"
    )


def outcome(prim, opts, before, arm, budget=BUDGET, *, emit=True, verify=True):
    cfg = flags(opts, arm, budget)
    with tvm.transform.PassContext(opt_level=3, config=cfg):
        try:
            after = tilelang.transform.AscendMemoryPlanning()(before)
        except tvm.error.TVMError as exc:
            m = re.search(
                r"UB layout exceeds budget: (\d+) bytes, lower bound (\d+), limit (\d+)", str(exc)
            )
            if not m or int(m[3]) != budget:
                raise
            span, bound = map(int, m.groups()[:2])
            assert span > budget and span >= bound > 0
            return dict(
                status="capacity" if bound > budget else "fragmented", attempted=span, live=bound
            ), None
        ((_, result),) = after.functions_items()
        a = result.attrs
        addresses = layout(result)
        peak = int(a["tl.ascend_ub_bytes"])
        live = int(a["tl.ascend_ub_live_bytes"])
        assert 0 <= live <= peak <= budget and peak == max(
            (x + n for _, x, n in addresses), default=0
        )
        assert all(x % 32 == 0 and x >= 0 and n > 0 and n % 32 == 0 for _, x, n in addresses)
        info = dict(
            status="fits",
            peak=peak,
            live=live,
            layout=sha256(json.dumps(addresses).encode()).hexdigest(),
            versions=len(a.get(ORIGINS, {})),
            fused=int(a.get("tl.ascend_ub_fused_muls", 0)),
        )
        if arm in (*AUTOMATIC, "coalesce") and "tl.ascend_ub_decision" in a:
            for key in ("base_bytes", "extra_plans", "merged", "decision", "reason"):
                value = a["tl.ascend_ub_" + key]
                info[key] = str(value) if key in ("decision", "reason") else int(value)
        if verify:
            if info["fused"]:
                info["ops"], _ = inspect_fusion(before, after)
            else:
                undo_names(before, after)
        if emit:
            artifact = tilelang.lower(prim, target="ascendc", platform="M300")
            ((_, lowered),) = artifact.device_mod.functions_items()
            assert layout(lowered) == addresses and int(lowered.attrs["tl.ascend_ub_bytes"]) == peak
            src = artifact.kernel_source
            if peak:
                assert init_bytes(src) == peak
                if verify:
                    check_offsets(src, {k: (i, n) for k, i, n in addresses})
            else:
                assert "ascend_ub.GetWithOffset" not in src
            assert src.count("tl::ascend::M300BroadcastMul<") == info["fused"]
            info["source"] = sha256(src.encode()).hexdigest()
        return info, result


def match(results, funcs, policies=AUTOMATIC):
    for arm in policies:
        current = results[arm]
        if current["status"] != "fits":
            assert results["both"]["status"] != "fits"
            continue
        assert "decision" in current
        label = {"keep": "r3", "elementwise": "point"}.get(current["decision"], current["decision"])
        if arm == "capacity":
            label = "r3" if results["r3"]["status"] == "fits" else "both"
        assert label in ARMS
        other = results[label]
        for field in ("peak", "live", "layout", "source", "fused", "versions"):
            assert current.get(field) == other.get(field), (arm, field, current, other)
        tvm.ir.assert_structural_equal(funcs[arm].body, funcs[label].body)
        current["match"] = label


def candidate_plans(v, arms=ALL, policies=AUTOMATIC):
    prim, opts = program(v)
    assert opts.get("tl.ascend_auto_sync")
    before = before_planning(prim, opts)
    original = tvm.ir.structural_hash(before)
    rows, funcs = {}, {}
    for arm in arms:
        rows[arm], funcs[arm] = outcome(prim, opts, before, arm)
    match(rows, funcs, policies)
    assert tvm.ir.structural_hash(before) == original
    return rows


def split_grid(folder):
    records = Records(grid_path(folder, "split"))
    records.add("run", library=library(), **protocol())
    count = 0
    for case, group in split_cases():
        print(case, flush=True)
        rows = candidate_plans(group[0], (*SPLIT_ARMS, "balanced"), ("balanced",))
        records.add("case", case=case, plans=rows)
        count += len(group)
    records.add("end", kernels=count)
    read_split(folder)


def grid(folder):
    assert check_inputs() == 48
    records = Records(folder / "grid.jsonl")
    records.add("run", library=library(), **manifest())
    count = 0
    for tag in SUITES:
        for key, group in cases(tag):
            data = {}
            for v in group:
                print(tag, key, v.name, flush=True)
                data[v.name] = candidate_plans(v)
            variants, picks = predictions(tag, group, data)
            count += len(variants)
            records.add(
                "case",
                suite=tag,
                case=key,
                plans=data,
                picks=picks,
                variants=[v.name for v in variants],
            )
            print(" ->", len(variants), picks, flush=True)
    records.add("end", kernels=count)
    read_grid(folder)
    print("Distinct programs by input", count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--split", action="store_true", help="Run the separate follow-up")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Keep assertions enabled")
    if args.split:
        split_grid(args.folder)
    else:
        grid(args.folder)
