"""Independent board check of the existing RMSNorm example with FP16 and FP32 inputs."""

import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re

from audit_round3 import BUDGET, DATA, read
from common import Records, board
from scan_vector_broadcast import digest, layouts


def cases():
    return [(i, row) for i, row in enumerate(layouts()) if row["family"] == "rms"]


def run(output: Path) -> None:
    import tilelang
    import torch

    from bench_ub import init_bytes
    from bench_ub_split import DMA, SPLIT
    from scan_ub import example, options

    records = Records(output)
    records.add(
        "run",
        library_sha256=sha256(Path(tilelang._LIB_PATH).read_bytes()).hexdigest(),
        seeds=101,
        budget=BUDGET,
        **board(),
    )
    for index, case in cases():
        args = tuple(case["args"])
        m, n, _, _, eps, dtype, m300 = args
        assert m300
        prim, cfg = example("rms", args)
        opts = options({**cfg, SPLIT: True, DMA: True}, "loop", BUDGET)
        kernels, sources, binaries = [], [], []
        for enabled in (False, True):
            kernel = tilelang.compile(
                prim,
                out_idx=[],
                target="ascendc",
                platform="M300",
                pass_configs={**opts, "tl.ascend_ub_vector_broadcast": enabled},
            )
            src = kernel.get_kernel_source()
            assert src.count("M300VectorBroadcast<float, 2, 1, false>") == int(enabled)
            assert init_bytes(src) == case["split"]["peak"]
            sources.append(src)
            binaries.append(sha256(Path(kernel.adapter.lib._name).read_bytes()).hexdigest())
            kernels.append(kernel)
        assert sources[1].replace("M300VectorBroadcast", "Broadcast") == sources[0]
        dt = torch.float32 if dtype == "float" else torch.float16
        tol = 2e-5 if dtype == "float" else 2e-3
        hashes = [sha256(), sha256()]
        error = 0
        for seed in range(101):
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
            answers = {}
            for arm in (0, 1) if seed % 2 == 0 else (1, 0):
                out = torch.full_like(x, torch.nan).npu()
                kernels[arm](device, out)
                y = out.cpu()
                bits = y.numpy().tobytes()
                hashes[arm].update(bits)
                answers[arm] = bits
            assert answers[0] == answers[1], (args, seed)
            assert torch.isfinite(y).all()
            torch.testing.assert_close(y, ref, rtol=tol, atol=tol)
            error = max(error, (y.float() - ref.float()).abs().max().item())
        records.add(
            "rms",
            index=index,
            args=args,
            peak=init_bytes(sources[0]),
            source=[digest(s) for s in sources],
            binary=binaries,
            max_error=error,
            output=[h.hexdigest() for h in hashes],
            bitwise=True,
            seeds=101,
        )
        print(args, "matched 101 seeds", error, flush=True)
    records.add("end", **board())


def audit(path: Path, scan: Path) -> dict:
    rows = read(path)
    survey = read(scan)
    inventory = {r["index"]: r for r in survey[1:-1]}
    assert survey[0]["library_sha256"] == rows[0]["library_sha256"]
    assert rows[0]["budget"] == BUDGET and rows[0]["seeds"] == 101
    assert [r["index"] for r in rows[1:-1]] == [i for i, _ in cases()]
    assert len(rows[1:-1]) == 12
    worst = {}
    for (_, expected), row in zip(cases(), rows[1:-1]):
        assert row["kind"] == "rms" and row["args"] == expected["args"]
        assert row["peak"] == expected["split"]["peak"] == expected["original"]["peak"]
        assert row["bitwise"] is True and row["seeds"] == 101
        assert row["output"][0] == row["output"][1]
        assert row["binary"][0] != row["binary"][1]
        for key in ("source", "binary", "output"):
            assert len(row[key]) == 2 and all(re.fullmatch("[a-f0-9]{64}", h) for h in row[key])
        static = inventory[row["index"]]
        assert static["family"] == "rms" and static["axis1"] == static["broadcasts"] == 1
        assert row["source"] == [static["scalar"], static["vector"]]
        dtype = row["args"][5]
        assert isfinite(row["max_error"]) and row["max_error"] >= 0
        worst[dtype] = max(row["max_error"], worst.get(dtype, 0))
    return dict(pairs=sum(r["seeds"] for r in rows[1:-1]), max_error=worst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Run the board check into a fresh file")
    parser.add_argument("--scan", type=Path, default=DATA / "vector-scan.jsonl")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Keep assertions enabled")
    if args.output:
        run(args.output)
    print(json.dumps(audit(args.output or DATA / "vector-rms.jsonl", args.scan)))
