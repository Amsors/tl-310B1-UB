"""Compare all user-visible outputs of M300 vector kernels on real hardware."""

import argparse
from hashlib import sha256
from pathlib import Path
import subprocess

import tilelang
import torch

from bench_ub_split import as_bytes, compile_checked
from common import Records, board
from round4_cases import (
    ARMS,
    BASE,
    BUDGET,
    LSTM_SIZES,
    QUANT_CASES,
    QUANT_OFF,
    lstm_args,
    quant_args,
    rms_cases,
    supports_int8_store,
)
from scan_round4 import config, inspect
from scan_ub import capture_input, example, plan


def health() -> dict:
    info = board()
    for name in ("health", "ecc"):
        info[name] = subprocess.check_output(
            ["npu-smi", "info", "-t", name, "-i", "0", "-c", "0"], text=True
        ).strip()
    return info


def build(records, family, case, arm, args, off=False, *, half=False):
    from bench_quant_loop import single_vector

    prim, cfg = example(family, args)
    if half:
        from round4_lstm_columns import half_row_kernel

        assert family == "lstm"
        prim = half_row_kernel(prim, args)
    if family == "quant_norm":
        assert supports_int8_store(args), args
        prim = single_vector(prim)
    before, _ = capture_input(prim, cfg)
    flags = config(cfg, arm)
    stats = plan(before, flags, "loop")
    if half:
        stats["half_row"] = True
    assert stats["status"] == "fits", (case, arm, args, stats)
    inspect(before, flags, stats)
    kernel = compile_checked(prim, flags, "loop", stats, ["--cce-auto-sync=off"] if off else None)
    assert not kernel.adapter.result_idx and not kernel.adapter.workspace_idx
    assert not kernel.adapter.auto_gm_idx
    for axis in (0, 1):
        count = kernel.get_kernel_source().count(f"M300BroadcastMul<{axis},")
        assert count == stats.get("ops", [0] * 4)[2 + axis]
    del stats["buffers"]
    records.add("kernel", case=case, args=args, arm=arm, off=off, **stats)
    print(
        case,
        arm,
        off,
        stats["peak"],
        stats.get("ops"),
        round(stats["jit_ms"]),
        flush=True,
    )
    return kernel


def lstm_inputs(h, dtype, seed):
    dt = torch.float16 if dtype == "float16" else torch.float32
    rng = torch.Generator().manual_seed(seed)
    gates = torch.randn((4, 16, h), generator=rng)
    x, y = torch.randn((2, 4, h), generator=rng, dtype=dt)
    cell = torch.randn((16, h), generator=rng)
    if seed == 0:
        for data in (gates, x, y, cell):
            data.zero_()
    elif seed == 1:
        gates[:, :, 0::3] = 20
        gates[:, :, 1::3] = -20
    elif seed == 2:
        gates[:, :, ::2] = -x.float()[:, None, ::2] - y.float()[:, None, ::2]
        cell.zero_()
    return gates, x, y, cell


def lstm_run(kernel, inputs):
    g, x, y, c = [v.contiguous() for v in inputs]
    dtype = x.dtype

    def empty(dt=dtype):
        return torch.full_like(c, torch.nan, dtype=dt)

    host = [
        g,
        x,
        y,
        empty(),
        empty(),
        c,
        empty(torch.float32),
        empty(),
        empty(torch.float32),
        empty(),
        empty(),
        empty(),
        empty(),
    ]
    params = [t.reshape(-1).npu() for t in host]
    kernel(*params)
    assert params[-1].cpu().isnan().all()  # Hprime is unused without projection
    return tuple(params[i].cpu().view_as(c) for i in (3, 4, 6, 7, 8, 9, 10, 11))


def lstm_reference(inputs, result):
    gates, x, y, c = inputs
    i, f, g, o = (gates + x.float()[:, None, :] + y.float()[:, None, :]).unbind()
    ref_c = f.sigmoid() * c + i.sigmoid() * g.tanh()
    ref_h = ref_c.tanh() * o.sigmoid()
    hi, lo, cell, cn, hidden, yhi, ylo, mid = result
    assert torch.equal(hi, yhi) and torch.equal(lo, ylo)
    torch.testing.assert_close(cell, ref_c, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(hidden, ref_h, atol=2e-5, rtol=2e-5)
    assert torch.equal(cn, cell.to(x.dtype)) and torch.equal(hi, hidden.to(x.dtype))
    assert torch.equal(lo, (hidden - hi.float()).to(x.dtype))
    assert torch.equal(mid, (hidden - hi.float() - lo.float()).to(x.dtype))
    return {
        "cell": (cell - ref_c).abs().max().item(),
        "hidden": (hidden - ref_h).abs().max().item(),
        "reconstructed": (hi.float() + lo.float() + mid.float() - hidden).abs().max().item(),
    }


def check_lstm(records, seeds):
    for h in LSTM_SIZES:
        for dtype in ("float16", "float"):
            case = f"{dtype}-{h}"
            ref_h = h if h <= 4864 else h // 2
            ref = build(records, "lstm", case, "r3", lstm_args(ref_h, dtype))
            kernels = [build(records, "lstm", case, "point", lstm_args(h, dtype))]
            if h == 5120:
                kernels.append(build(records, "lstm", case, "point", lstm_args(h, dtype), True))
            digests = [sha256() for _ in range(1 + len(kernels))]
            worst = {}
            for seed in range(seeds):
                inputs = lstm_inputs(h, dtype, seed)

                def reference():
                    parts = [
                        lstm_run(ref, [v[..., col : col + ref_h] for v in inputs])
                        for col in range(0, h, ref_h)
                    ]
                    return tuple(torch.cat(v, -1) for v in zip(*parts))

                if seed % 2:
                    control = reference()
                outputs = [lstm_run(k, inputs) for k in kernels]
                if seed % 2 == 0:
                    control = reference()
                actual = [as_bytes(r) for r in [control, *outputs]]
                assert all(data == actual[0] for data in actual[1:]), (case, seed)
                for digest, data in zip(digests, actual):
                    digest.update(data)
                for key, value in lstm_reference(inputs, outputs[0]).items():
                    worst[key] = max(worst.get(key, 0.0), value)
            print(case, "matched", seeds, worst, flush=True)
            records.add(
                "check",
                case=case,
                seeds=seeds,
                worst=worst,
                outputs=8,
                digests=[d.hexdigest() for d in digests],
                parts=h // ref_h,
            )


def quant_programs(records, case, m, n, rows, width):
    prim, cfg = example("quant_norm", quant_args(m, n, rows, width))
    from bench_quant_loop import single_vector

    before, _ = capture_input(single_vector(prim), cfg)
    stats = {
        arm: plan(before, config(cfg, arm), "loop")
        for arm in ("r3", "broadcast", "axis0", "axis1", "both")
    }
    assert all(v["status"] in ("fits", "capacity") for v in stats.values())
    assert stats["both"]["status"] == stats["axis0"]["status"] == "fits"
    for arm, data in stats.items():
        if arm != "r3" and data["status"] == "capacity":
            continue
        block = rows // 2 if data["status"] == "capacity" else rows
        yield arm, build(records, "quant_norm", case, arm, quant_args(m, n, block, width))
    if (m, n) in QUANT_OFF:
        yield (
            "both_off",
            build(records, "quant_norm", case, "both", quant_args(m, n, rows, width), True),
        )


def check_quant(records, seeds):
    import bench_quant_loop as quant
    from bench_split_tiles import FUSED, inputs_outputs

    for m, n, rows, width in QUANT_CASES:
        case = f"{m}x{n}_{rows}x{width}"
        kernels = dict(quant_programs(records, case, m, n, rows, width))
        digests = {name: sha256() for name in kernels}
        worst = {}
        changes = 0
        for seed in range(seeds):
            host = quant.inputs(m, n, seed)
            ref = FUSED.golden_add_rms_norm_dynamic_quant(*host)
            order = list(kernels)
            if seed % 2:
                order.reverse()
            actual = {}
            for name in order:
                device = inputs_outputs(host, ref)
                kernels[name](*device)
                result = tuple(t.cpu() for t in device[-3:])
                assert not (result[0] == -128).any()
                actual[name] = as_bytes(result)
                digests[name].update(actual[name])
            for name in kernels:
                assert actual[name] == actual["r3"], (case, seed, name)
            metrics = quant.compare(host, ref, result)
            changes += metrics["changed"]
            for key, value in metrics.items():
                if key.startswith("max_"):
                    worst[key] = max(worst.get(key, 0.0), value)
        print(case, "matched", seeds, changes, worst, flush=True)
        records.add(
            "check",
            case=case,
            seeds=seeds,
            outputs=3,
            changes=changes,
            worst=worst,
            digests=[d.hexdigest() for d in digests.values()],
        )


def check_rms(records, seeds):
    for index, args in enumerate(rms_cases()):
        m, n, rows, _, eps, dtype, _ = args
        case = f"{dtype}-{m}x{n}-{rows}"
        kernels = [build(records, "rms", case, arm, args) for arm in ("r3", "both")]
        if index in (0, 11):
            kernels.append(build(records, "rms", case, "both", args, True))
        digests = [sha256() for _ in kernels]
        dt = torch.float32 if dtype == "float" else torch.float16
        tol = 2e-5 if dt == torch.float32 else 2e-3
        worst = 0.0
        for seed in range(seeds):
            rng = torch.Generator().manual_seed(seed)
            x = torch.randn((m, n), generator=rng, dtype=dt)
            if seed < 3:
                x.fill_([0.0, 1.0, -1.0][seed])
            elif seed == 3:
                x *= 1e-4
            elif seed == 4:
                x[:, ::128] = 256
            ref = torch.rms_norm(x.float(), [n], eps=eps).to(dt)
            device = x.npu()
            results = {}
            order = list(range(len(kernels)))
            if seed % 2:
                order.reverse()
            for arm in order:
                out = torch.full_like(x, torch.nan).npu()
                kernels[arm](device, out)
                y = out.cpu()
                results[arm] = as_bytes([y])
                digests[arm].update(results[arm])
            assert all(data == results[0] for data in results.values()), (case, seed)
            torch.testing.assert_close(y, ref, rtol=tol, atol=tol)
            worst = max(worst, (y.float() - ref.float()).abs().max().item())
        print(case, "matched", seeds, worst, flush=True)
        records.add(
            "check",
            case=case,
            seeds=seeds,
            outputs=1,
            worst=worst,
            digests=[d.hexdigest() for d in digests],
        )


CHECKS = {"lstm": check_lstm, "quant": check_quant, "rms": check_rms}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=CHECKS)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", type=int, default=101)
    opts = parser.parse_args()
    if not __debug__ or opts.seeds <= 0:
        parser.error("Require assertions and positive seed count")
    records = Records(opts.output)
    records.add(
        "run",
        budget=BUDGET,
        family=opts.family,
        base=BASE,
        arms=ARMS,
        seeds=opts.seeds,
        library_sha256=sha256(Path(tilelang._LIB_PATH).read_bytes()).hexdigest(),
        **health(),
    )
    CHECKS[opts.family](records, opts.seeds)
    records.add("end", **health())


if __name__ == "__main__":
    main()
