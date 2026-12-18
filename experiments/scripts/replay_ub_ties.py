"""Hold TIR structure fixed and rematerialize its nodes before every planning pass."""

import argparse
from collections import Counter
from hashlib import sha256
import json

from tilelang import tvm

from common import Records
from scan_ub import capture_input, example, plan

CASES = (
    ("quant_norm", (16, 896, 16, 896, 16, 896, 1e-6, "float16")),
    ("quant_norm", (16, 960, 16, 960, 16, 960, 1e-6, "float16")),
    ("wy2", (1, 96, 64, 112, 48, 2, 64)),
    ("kpool", (1, 4, 128, True)),
    ("rms", (64, 1024, 16, 64, 1e-5, "float16", True)),
)
POLICIES = ("auto", "compact", "loop")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--trials", type=int, default=64)
    parser.add_argument("--expect-stable", action="store_true")
    args = parser.parse_args()
    if args.trials < 2:
        parser.error("Use at least two trials")
    records = Records(args.output)
    records.add(
        "run",
        experiment="ties",
        cases=CASES,
        policies=POLICIES,
        trials=args.trials,
        expect_stable=args.expect_stable,
    )
    for idx, (family, shape) in enumerate(CASES):
        prim, config = example(family, shape)
        before, _ = capture_input(prim, config)
        serialized = tvm.ir.save_json(before)
        records.add("input", index=idx, sha256=sha256(before.script().encode()).hexdigest())
        # Keep independent copies live to avoid allocator address recycling.
        modules = [tvm.ir.load_json(serialized) for _ in range(args.trials)]
        seen = {p: Counter() for p in POLICIES}
        for trial, module in enumerate(modules):
            tvm.ir.assert_structural_equal(before, module, map_free_vars=True)
            for policy in POLICIES:
                result = plan(module, config, policy)
                digest = None
                if result["status"] == "fits":
                    data = json.dumps(result["buffers"], sort_keys=True).encode()
                    digest = sha256(data).hexdigest()
                elif result["status"] != "rejected" or policy != "auto":
                    raise RuntimeError(f"Unexpected failure on {family} {shape}: {result}")
                seen[policy][digest] += 1
                records.add(
                    "trial",
                    index=idx,
                    policy=policy,
                    trial=trial,
                    layout=digest,
                    peak=result.get("peak"),
                    status=result["status"],
                )
        for policy, counts in seen.items():
            print(
                idx,
                family,
                policy,
                "accepted",
                args.trials - counts[None],
                "layouts",
                len(counts) - (None in counts),
                flush=True,
            )
            if args.expect_stable and len(counts) != 1:
                raise RuntimeError(f"Unstable {policy} plan for {family} {shape}")
        del modules
    records.add("end")


if __name__ == "__main__":
    main()
