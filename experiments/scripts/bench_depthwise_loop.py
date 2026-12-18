"""Verify scalar UB reads in the CANN-BENCH depthwise 1x1 example on M300."""

import argparse
from hashlib import sha256

import torch

from bench_quant_loop import build, single_vector
from common import Records, board
from scan_ub import capture_input, example, plan


SHAPES = [(64, 64, n) for n in (256, 272, 512, 784, 1024)] + [(128, 64, 272), (128, 128, 784)]
POLICIES = ("compact", "loop")


def inputs(nc, channels, width, seed):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn((nc, width), generator=generator).half()
    w, b = torch.randn((2, channels), generator=generator).half()
    if seed in (0, 1, 2):
        x.fill_(0 if seed == 0 else 1)
        w.copy_(torch.arange(channels))
        b.copy_(w + 32)
        if seed == 2:
            b.zero_()
    # All FP16 products are representable in FP32. Round once at the output.
    y = x.view(-1, channels, width).float() * w.float()[:, None] + b.float()[:, None]
    return (x, w, b), y.half().view(nc, width)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--seeds", type=int, default=101)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("Expected at least one seed")
    records = Records(args.output)
    records.add(
        "run", experiment="depthwise", shapes=SHAPES, policies=POLICIES, seeds=args.seeds, **board()
    )
    for shape in SHAPES:
        prim, config = example("depthwise", (*shape, "float16"))
        prim = single_vector(prim)
        before, _ = capture_input(prim, config)
        kernels = {}
        for policy in POLICIES:
            stats = plan(before, config, policy)
            kernel = build(prim, config, policy, stats, out_idx=[-1])
            source = kernel.get_kernel_source()
            kernels[policy] = kernel
            records.add("kernel", shape=shape, policy=policy, **stats)
            print(
                shape,
                policy,
                stats["peak"],
                "bytes",
                source.count(".GetValue("),
                "scalar reads",
                flush=True,
            )
        for seed in range(args.seeds):
            values, reference = inputs(*shape, seed)
            device = [t.npu() for t in values]
            hashes = set()
            for policy, kernel in kernels.items():
                actual = kernel(*device).cpu()
                diff = (actual.float() - reference.float()).abs()
                digest = sha256(actual.numpy().tobytes()).hexdigest()
                hashes.add(digest)
                records.add(
                    "check",
                    shape=shape,
                    seed=seed,
                    policy=policy,
                    sha256=digest,
                    changed=(diff != 0).sum().item(),
                    max_error=diff.max().item(),
                )
                torch.testing.assert_close(actual, reference, rtol=0, atol=0)
            assert len(hashes) == 1
        print(shape, args.seeds, "verified", flush=True)
    records.add("end", **board())


if __name__ == "__main__":
    main()
