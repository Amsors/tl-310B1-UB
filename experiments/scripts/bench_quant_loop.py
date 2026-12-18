"""Port the two vector sub-blocks of the fused add/RMSNorm/INT8 example to M300."""

import argparse
from hashlib import sha256
import re

import torch
import torch_npu  # noqa: F401
import tilelang
from tilelang import tvm

from common import Records, board
from scan_ub import EXAMPLES, capture_input, example, load_example, options, plan
from stress_ub import BUDGET

CASES = (
    (16, 896, 896),
    (16, 960, 960),
    (16, 1024, 512),
    (16, 1408, 704),
    (16, 1536, 768),
    (16, 1664, 832),
    (16, 1792, 896),
    (32, 768, 384),
    (32, 896, 448),
)


def single_vector(prim):
    """Map two disjoint vector sub-blocks to two independent M300 blocks."""
    tir = tvm.tir
    idx = tir.Var("block", "int32")
    seen = set()

    def post(stmt):
        if stmt.attr_key != "thread_extent":
            return stmt
        tag = stmt.node.thread_tag
        if tag == "blockIdx.x":
            extent = int(stmt.value) * 2
            var, expr = idx, idx // 2
        elif tag == "blockIdx.y":
            assert int(stmt.value) == 2
            extent = 1
            var, expr = tir.Var("vid", "int32"), idx % 2
            tag = "threadIdx.x"
        else:
            raise ValueError(f"Unexpected binding {tag}")
        assert tag not in seen
        seen.add(tag)
        thread = tir.IterVar(tvm.ir.Range(0, extent), var, tir.IterVar.ThreadIndex, tag)
        body = tir.stmt_functor.substitute(stmt.body, {stmt.node.var: expr})
        return tir.AttrStmt(thread, stmt.attr_key, extent, body)

    body = tir.stmt_functor.ir_transform(prim.body, None, post, ["tir.AttrStmt"])
    assert seen == {"blockIdx.x", "threadIdx.x"}
    return prim.with_body(body).with_attr("npu_cv_ratio", tir.StringImm("cv_1_1"))


def build(prim, config, policy, stats, *, out_idx=(3, 4, 5)):
    kernel = tilelang.compile(
        prim,
        target="ascendc",
        platform="M300",
        out_idx=list(out_idx),
        pass_configs=options(config, policy, BUDGET),
    )
    source = kernel.get_kernel_source()
    assert "KERNEL_TYPE_MIX_AIC_1_1" in source
    assert stats["peak"] <= BUDGET
    offsets = re.findall(r"auto (\w+) = ascend_ub\.GetWithOffset<\w+>\(\d+,\s*(\d+)\)", source)
    assert len(offsets) == source.count("ascend_ub.GetWithOffset")
    assert {k: int(v) for k, v in offsets} == {k: v[0] for k, v in stats["buffers"].items()}
    if policy != "auto":
        assert f"InitBuffer(ascend_ub, {stats['peak']})" in source
    stats["source_sha256"] = sha256(source.encode()).hexdigest()
    return kernel


def inputs(m, n, seed):
    rng = torch.Generator().manual_seed(seed)
    x, y = torch.randn(2, m, n, generator=rng).half()
    gamma = torch.randn(n, generator=rng).half()
    if seed == 2:
        return torch.ones_like(x), torch.ones_like(y), torch.ones_like(gamma)
    if seed % 2 == 0:
        y[0] = -x[0]
        x[1, -1] = 64
    return x, y, gamma


def rounding_distance(host, reference, actual, diff):
    """Check whether different INT8 results straddle a rounding midpoint."""
    if not diff.count_nonzero():
        return 0.0
    a, b, gamma = host
    x = a.float() + b.float()
    norm = x / (x.square().mean(-1, keepdim=True) + 1e-6).sqrt() * gamma.float()
    raw = norm / reference[2][:, None]
    midpoint = (actual.float() + reference[0].float()) / 2
    return (raw - midpoint).abs()[diff != 0].max().item()


def compare(host, ref, result):
    y, summed, scale = result
    diff = (y.int() - ref[0].int()).abs()
    metrics = dict(
        max_int_error=diff.max().item(),
        changed=(diff != 0).sum().item(),
        max_sum_error=(summed - ref[1]).abs().max().item(),
        max_scale_error=(scale - ref[2]).abs().max().item(),
        max_midpoint_distance=rounding_distance(host, ref, y, diff),
        sha256=sha256(b"".join(t.numpy().tobytes() for t in result)).hexdigest(),
    )
    torch.testing.assert_close(summed, ref[1], rtol=0, atol=0)
    torch.testing.assert_close(scale, ref[2], rtol=2e-5, atol=1e-8)
    assert metrics["max_int_error"] <= 1
    return metrics


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument(
        "--policies",
        nargs="+",
        default=["loop", "compact", "auto"],
        choices=("loop", "compact", "auto"),
    )
    args = parser.parse_args()
    if args.seeds < 1 or len(set(args.policies)) != len(args.policies):
        parser.error("Expected positive seeds and unique policies")
    records = Records(args.output)
    records.add("run", policies=args.policies, seeds=args.seeds, shapes=CASES, **board())
    golden = load_example(EXAMPLES["quant_norm"][0]).golden_add_rms_norm_dynamic_quant
    for m, n, block in CASES:
        shape = (m, n, m, n, m, block, 1e-6, "float16")
        prim, config = example("quant_norm", shape)
        prim = single_vector(prim)
        before, _ = capture_input(prim, config)
        kernels = {}
        for policy in args.policies:
            stats = plan(before, config, policy)
            print(m, n, policy, stats["status"], stats.get("peak"))
            if stats["status"] == "fits":
                kernels[policy] = build(prim, config, policy, stats)
            records.add("kernel", policy=policy, shape=shape, **stats)
        if "loop" in args.policies and "loop" not in kernels:
            raise ArithmeticError("Loop layout was unexpectedly rejected")
        for seed in range(args.seeds):
            host = inputs(m, n, seed)
            ref = golden(*host)
            device = [x.npu() for x in host]
            previous = None
            for policy, kernel in kernels.items():
                result = tuple(t.cpu() for t in kernel(*device))
                equal = previous is None or all(
                    torch.equal(a, b) for a, b in zip(previous, result, strict=True)
                )
                previous = result
                metrics = dict(identical=equal, **compare(host, ref, result))
                print(m, n, seed, policy, metrics)
                records.add("check", policy=policy, m=m, n=n, seed=seed, **metrics)
                assert equal
    records.add("end", **board())


if __name__ == "__main__":
    main()
