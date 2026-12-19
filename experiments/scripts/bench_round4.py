"""Randomized paired M300 timings. Build, host runs and msprof share one cache."""

import argparse
from hashlib import sha256
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import tilelang
import torch

from bench_instances import copy_libraries
import bench_quant_loop as quant
from bench_split_tiles import FUSED, inputs_outputs
from bench_ub_split import as_bytes
from check_round4 import build, health, lstm_inputs, lstm_reference
from common import Records
from round4_cases import ARMS, BASE, BUDGET
from round4_timing import OPS, STAGES, SUITES, settings, suite
from quant_tile_cost import alignment_predictions, load_models


def buffers(v, seed):
    """Only memcpy and the kernels under study should appear on device."""
    m, n = v.args[:2]
    if v.family == "quant_norm":
        host = quant.inputs(m, n, seed)
        ref = FUSED.golden_add_rms_norm_dynamic_quant(*host)
        params = inputs_outputs(host, ref)

        def check(outputs):
            assert not (outputs[0] == -128).any()
            return quant.compare(host, ref, outputs)

        return params, (3, 4, 5), check

    if v.family == "rms":
        dt = torch.float16 if v.args[5] == "float16" else torch.float32
        x = torch.randn((m, n), generator=torch.Generator().manual_seed(seed), dtype=dt)
        ref = torch.rms_norm(x.float(), [n], eps=v.args[4]).to(dt)

        def check(outputs):
            tol = 2e-3 if dt == torch.float16 else 2e-5
            torch.testing.assert_close(outputs[0], ref, atol=tol, rtol=tol)
            return {"max_error": (outputs[0].float() - ref.float()).abs().max().item()}

        return [x.npu(), torch.full_like(x, torch.nan).npu()], (1,), check

    assert v.family == "lstm"
    host = lstm_inputs(n, v.args[-1], seed)
    g, x, y, c = host

    def blank(dt=x.dtype):
        return torch.full_like(c, torch.nan, dtype=dt)

    params = [
        g,
        x,
        y,
        blank(),
        blank(),
        c,
        blank(torch.float32),
        blank(),
        blank(torch.float32),
        blank(),
        blank(),
        blank(),
        blank(),
    ]

    def check(outputs):
        return lstm_reference(host, [out.view_as(c) for out in outputs])

    return [x.flatten().npu() for x in params], (3, 4, 6, 7, 8, 9, 10, 11), check


def validate(records, case, variants, programs, trials):
    # Equal width preserves reduction order, even across different row counts.
    hashes = {v.name: sha256() for v in variants}
    extra = {}
    worst = {}
    changed = scale_changed = 0
    for seed in range(trials):
        digests = {}
        by_width = {}
        for v in variants:
            device, indices, check = buffers(v, seed)
            for k in programs[v.name]:
                k(*device)
                result = [device[i].cpu() for i in indices]
                bits = as_bytes(result)
                digest = sha256(bits).hexdigest()
                assert by_width.setdefault(v.width, (digest, result))[0] == digest, (case, v, seed)
                assert digests.setdefault(v.name, digest) == digest
            metrics = check(result)
            hashes[v.name].update(bits)
            for key, value in metrics.items():
                if key != "sha256":
                    worst[key] = max(worst.get(key, 0), value)
        if len(by_width) > 1:
            control = by_width[variants[0].width][1]
            for _, result in by_width.values():
                assert torch.equal(result[1], control[1])
                delta = (result[0].int() - control[0].int()).abs()
                assert int(delta.max()) <= 1
                changed += int(delta.count_nonzero())
                scale_changed += int((result[2] != control[2]).sum())
        if seed == 6 and trials > 7:
            extra["first_seven"] = {k: v.hexdigest() for k, v in hashes.items()}
    records.add(
        "check",
        case=case,
        worst=worst,
        changed=changed,
        scale_changed=scale_changed,
        output={k: v.hexdigest() for k, v in hashes.items()},
        **extra,
    )
    return device, indices, digests


def time_case(records, case, variants, programs, rng, opts):
    device, indices, digests = validate(records, case, variants, programs, opts["trials"])
    order = [(v.name, index) for v in variants for index in range(3)]
    for rep in range(-opts["warmup"], opts["repeats"]):
        rng.shuffle(order)
        values = []
        for name, index in order:
            kernel = programs[name][index]
            torch.npu.synchronize()
            t0 = perf_counter_ns()
            for _ in range(opts["batch"]):
                kernel(*device)
            torch.npu.synchronize()
            values.append((name, index, perf_counter_ns() - t0))
            bits = as_bytes([device[i].cpu() for i in indices])
            assert sha256(bits).hexdigest() == digests[name], (case, name, rep)
        records.add("batch", case=case, repeat=rep, times_ns=values)
    print(case, "validated and timed", flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("suite", choices=SUITES)
    parser.add_argument("stage", choices=STAGES)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Keep assertions enabled")
    variants = suite(args.suite)
    cases = list(variants)
    opts = settings(args.suite, args.stage)
    if args.suite == "alignment":
        models = load_models(args.output.parent.parent / "selection.jsonl")
        opts["predictions"] = alignment_predictions(models)
    rng = random.Random(opts["seed"])
    rng.shuffle(cases)
    records = Records(args.output)
    records.add(
        "run",
        suite=args.suite,
        stage=args.stage,
        cases=cases,
        **opts,
        base=BASE,
        arms=ARMS,
        budget=BUDGET,
        library_sha256=sha256(Path(tilelang._LIB_PATH).read_bytes()).hexdigest(),
        **health(),
    )
    programs = {}
    for case in cases:
        programs[case] = {}
        for v in variants[case]:
            k = build(records, v.family, case, v.arm, v.kernel_args, half=v.half)
            launch = re.search(r"(\w+_kernel)<<<(\d+),", k.get_kernel_source())
            assert launch and launch[1] == OPS[v.family] and int(launch[2]) == v.blocks
            programs[case][v.name] = k
    if args.stage == "prepare" and opts["trials"] > 7:
        for case in cases:
            handles = {name: [k] for name, k in programs[case].items()}
            validate(records, case, variants[case], handles, opts["trials"])
    if args.stage != "prepare":
        with TemporaryDirectory(dir=args.output.parent) as tmp:
            targets = [(case, v.name) for case in cases for v in variants[case]]
            rng.shuffle(targets)
            for ordinal, (case, name) in enumerate(targets):
                kernel = programs[case][name]
                programs[case][name] = copy_libraries(kernel, Path(tmp), ordinal, records)
            for case in cases:
                time_case(records, case, variants[case], programs[case], rng, opts)
    records.add("end", **health())


if __name__ == "__main__":
    main()
