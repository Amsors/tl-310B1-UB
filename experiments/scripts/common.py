"""Small shared helpers for board experiment records."""

import json
import os
from datetime import datetime
from pathlib import Path
import subprocess
from time import perf_counter

EXPERIMENTS = Path(__file__).resolve().parents[1]
ROOT = EXPERIMENTS.parent
QWEN25 = Path.home() / ".cache/tilelang-qwen"
QWEN35 = Path.home() / ".cache/tilelang-qwen3_5"


def board():
    return {
        "at": datetime.now().astimezone().isoformat(),
        "loadavg": os.getloadavg(),
        "npu_smi": subprocess.getoutput("npu-smi info"),
    }


class Records:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(exist_ok=False)

    def add(self, kind, **fields):
        row = {"kind": kind, **fields}
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def measure(prepare, decode):
    """Time prefix and request-cache setup, then use the decoder's per-step timers."""
    start = perf_counter()
    cache = prepare()
    decode_start = perf_counter()
    ids, times = decode(cache)
    elapsed = perf_counter() - start
    prefill = (decode_start - start) * 1000
    return {
        "generated_ids": ids,
        "prefill_ms": prefill,
        "ttft_ms": prefill + times[0] * 1000,
        "step_ms": [t * 1000 for t in times],
        "total_ms": elapsed * 1000,
    }


def save_request(records, repetition, case, backend, budget, eos, row, **fields):
    records.add(
        "warmup" if repetition < 0 else "request",
        repeat=repetition + 1, case=case, backend=backend, planned_tokens=budget,
        actual_tokens=len(row["generated_ids"]),
        stop="eos" if row["generated_ids"][-1] in eos else "limit",
        **fields, **row,
    )
