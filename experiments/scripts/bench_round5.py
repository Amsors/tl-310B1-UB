"""Run one fresh process per paired M300 experiment stage."""

import argparse
from hashlib import sha256
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory

import tilelang
from tilelang.jit.adapter.libgen import resolve_compile_flags
import torch

from bench_instances import copy_libraries
from bench_round4 import time_case, validate
from bench_quant_loop import compare, inputs
from bench_split_tiles import FUSED, inputs_outputs
from bench_ub_split import as_bytes
from check_round4 import health
from common import Records
from plan_round5 import flags, library, program
from round4_timing import OPS
from round5_cases import STAGES, SUITES
from round5_grid import grid_path, read_grid, read_split
from round5_split import settings


def build(v, expected):
    prim, opts = program(v)
    cfg = flags(opts, v.arm)
    assert resolve_compile_flags("ascendc", cfg, None) == ["-O2"]
    k = tilelang.compile(prim, target="ascendc", platform="M300", out_idx=[], pass_configs=cfg)
    assert not k.adapter.result_idx and not k.adapter.workspace_idx and not k.adapter.auto_gm_idx
    source = k.get_kernel_source()
    assert sha256(source.encode()).hexdigest() == expected["source"]
    assert source.count("tl::ascend::M300BroadcastMul<") == expected["fused"]
    launch = re.search(r"(\w+_kernel)<<<(\d+),", source)
    assert launch and launch[1] == OPS[v.family] and int(launch[2]) == v.blocks
    return k


def validate_widths(records, case, variants, programs, trials, picks):
    """One CPU reference per seed. Poison fresh outputs for every kernel."""
    m, n = variants[0].args[:2]
    hashes = {v.name: sha256() for v in variants}
    worst = {}
    extra = {}
    changes = {}
    chosen = {v.name: v.width for v in variants}
    changed = scale_changed = 0
    for seed in range(trials):
        host = inputs(m, n, seed)
        ref = FUSED.golden_add_rms_norm_dynamic_quant(*host)
        widths = {}
        for v in variants:
            args = inputs_outputs(host, ref)
            programs[v.name](*args)
            data = [t.cpu() for t in args[3:]]
            bits = as_bytes(data)
            hashes[v.name].update(bits)
            if v.width in widths:
                assert bits == widths[v.width][0], (case, v, seed)
            else:
                assert not (data[0] == -128).any()
                metrics = compare(host, ref, data)
                for name, val in metrics.items():
                    if name != "sha256":
                        worst[name] = max(worst.get(name, 0), val)
                widths[v.width] = (bits, data)
        ctrl = next(iter(widths.values()))[1]
        for w, (_, data) in widths.items():
            assert torch.equal(data[1], ctrl[1])
            delta = (data[0].int() - ctrl[0].int()).abs()
            assert int(delta.max()) <= 1
            changed += int(delta.count_nonzero())
            scale_changed += int((data[2] != ctrl[2]).sum())
        ref_d = widths[chosen[picks["D"]]][1]
        for w, (_, data) in widths.items():
            row = changes.setdefault(str(w), [0, 0, 0])
            delta = (data[0].int() - ref_d[0].int()).abs()
            row[0] += int(delta.count_nonzero())
            row[1] += int((data[2] != ref_d[2]).sum())
            row[2] = max(row[2], int(delta.max()))
            assert row[2] <= 1
        if seed == 6:
            extra["first_seven"] = {k: v.hexdigest() for k, v in hashes.items()}
    records.add(
        "check",
        case=case,
        worst=worst,
        changed=changed,
        scale_changed=scale_changed,
        vs_D=changes,
        output={k: v.hexdigest() for k, v in hashes.items()},
        **extra,
    )


@torch.inference_mode()
def run(path, tag, stage):
    folder = path.parent.parent
    if tag == "split":
        lib, plans = read_split(folder)
    else:
        lib, groups = read_grid(folder)
        plans = groups[tag]
    assert library() == lib
    settings_ = settings(tag, stage)
    rng = random.Random(settings_["seed"])
    cases = list(plans)
    rng.shuffle(cases)
    grid = sha256(grid_path(folder, tag).read_bytes()).hexdigest()
    records = Records(path)
    records.add(
        "run",
        suite=tag,
        stage=stage,
        library=lib,
        grid=grid,
        cases=cases,
        flags=["-O2"],
        **settings_,
        **health(),
    )
    programs = {}
    for case in cases:
        programs[case] = {}
        binaries = set()
        for v in plans[case]["variants"]:
            expected = plans[case]["selected"][v.name]
            k = build(v, expected)
            binary = sha256(Path(k.adapter.lib._name).read_bytes()).hexdigest()
            assert binary not in binaries, (case, v, binary)
            binaries.add(binary)
            programs[case][v.name] = k
            records.add(
                "kernel",
                case=case,
                name=v.name,
                source=expected["source"],
                binary=binary,
                blocks=v.blocks,
                peak=expected["peak"],
            )
            print("Ready", case, v.name, flush=True)
    if stage == "prepare":
        for case in cases:
            variants = plans[case]["variants"]
            if tag == "width":
                validate_widths(
                    records,
                    case,
                    variants,
                    programs[case],
                    settings_["trials"],
                    plans[case]["picks"],
                )
            else:
                handles = {name: [k] for name, k in programs[case].items()}
                validate(records, case, variants, handles, settings_["trials"])
            print("Checked", case, flush=True)
    else:
        with TemporaryDirectory(dir=path.parent) as tmp:
            targets = [(case, v.name) for case in cases for v in plans[case]["variants"]]
            rng.shuffle(targets)
            for i, (case, name) in enumerate(targets):
                programs[case][name] = copy_libraries(programs[case][name], Path(tmp), i, records)
            for case in cases:
                time_case(records, case, plans[case]["variants"], programs[case], rng, settings_)
    records.add("end", **health())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("tag", choices=(*SUITES, "split"))
    parser.add_argument("stage", choices=STAGES)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Keep assertions enabled")
    run(args.path, args.tag, args.stage)
