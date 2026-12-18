"""Static tiling contracts, generated M300 code and selected 310B1 edge cases."""

from pathlib import Path
import re
import sys

import pytest
import torch
import torch.nn.functional as F

import tilelang
import tilelang.language as T
from tilelang.engine.ascend_ub import select_ub_tile

BASE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(BASE / "models"), str(BASE / "experiments/scripts")]

from bench_depthwise_loop import inputs as depthwise_inputs  # noqa: E402
from bench_quant_loop import single_vector  # noqa: E402
from qwen2_5.decode_ops import vocab_select  # noqa: E402
from qwen2_5.prefill_attention import prefill_context, prefill_softmax  # noqa: E402
from qwen_common.prefill_gemm import prefill_gemm  # noqa: E402
from qwen_common.ub_tiling import plan_vocabulary, record_rows  # noqa: E402
from scan_ub import example, options  # noqa: E402
from ub_transfer.conv_ops import (  # noqa: E402
    batch_norm,
    global_mean,
    padded_rows,
    patches,
    stem_patches,
)
from ub_transfer.ops import bias_gelu, layer_norm  # noqa: E402

board = pytest.mark.skipif(not torch.npu.is_available(), reason="310B1 required")


def test_balanced_record_counts():
    for n in (*range(1, 301), 1187, 1940):
        want = sorted({(n + i - 1) // i for i in range(1, n + 1)}, reverse=True)
        assert list(record_rows(128 * n)) == want
    for size in (-128, 0, 1, 129):
        with pytest.raises(ValueError):
            list(record_rows(size))


@pytest.mark.parametrize("budget", [0, -32, 33, 196384, 4096.0])
def test_budget_range(budget):
    with pytest.raises(ValueError, match="UB budget"):
        select_ub_tile(layer_norm, [()], budget=budget)


@pytest.mark.parametrize(
    "factory,args,floor",
    [
        (prefill_softmax, (2, 512, 64), 5120),
        (patches, (7, 512, 3, 1), 9216),
        (stem_patches, (), 1792),
    ],
)
def test_fixed_operators_bound_the_transfer_budget(factory, args, floor):
    options = {"tl.ascend_ub_strategy": "inplace"}
    plan = select_ub_tile(factory, [args], budget=floor, pass_configs=options)
    assert plan.live == plan.peak == floor
    with pytest.raises(ValueError, match=rf"minimum live bound {floor}"):
        select_ub_tile(factory, [args], budget=floor - 32, pass_configs=options)


def test_planner_selects_the_first_fitting_tile_without_changing_defaults(monkeypatch):
    from tilelang.transform import pass_config

    monkeypatch.setattr(pass_config, "_UB_STRATEGY", "")
    config = {"tl.ascend_ub_strategy": "compact"}
    choices = [(512, "float16", tile) for tile in (512, 256, 128)]
    plan = select_ub_tile(bias_gelu, choices, budget=5120, pass_configs=config)
    assert plan.args == choices[1]
    assert plan.peak == plan.live == 3072
    assert plan.rejected == ((choices[0], 6144, 6144),)
    assert config == {"tl.ascend_ub_strategy": "compact"}
    assert plan_vocabulary(vocab_select, 151936, 12608).args == (151936, 1, 297)
    assert "tl.ascend_ub_strategy" not in pass_config.process_default_pass_config("ascendc", {})
    # A Cube-only candidate can satisfy even a single 32-byte unit.
    assert select_ub_tile(prefill_gemm, [(64, 576)], budget=32).peak == 0


def test_planner_rejects_interface_changes_and_propagates_other_errors():
    first = (512, "float16", 512)
    for changed in [(256, "float16", 256), (512, "float32", 128)]:
        with pytest.raises(ValueError, match="changes the kernel interface"):
            select_ub_tile(bias_gelu, [first, changed], budget=3072)
    with pytest.raises(ValueError, match="No candidate"):
        select_ub_tile(bias_gelu, [first], budget=2048)
    with pytest.raises(ValueError, match="No candidate"):
        select_ub_tile(bias_gelu, [], budget=2048)
    with pytest.raises(ValueError, match="multiple of 64"):
        select_ub_tile(bias_gelu, [(512, "float16", 96), first], budget=8192)
    with pytest.raises(tilelang.tvm.error.TVMError, match="Unknown tl.ascend_ub_strategy"):
        select_ub_tile(
            layer_norm, [()], budget=8192, pass_configs={"tl.ascend_ub_strategy": "typo"}
        )


def test_m300_generated_quantization_uses_full_clamps_and_orders_scalar_helpers():
    prim, config = example("quant_norm", (16, 1792, 16, 1792, 16, 896, 1e-6, "float16"))
    prim = single_vector(prim)
    with tilelang.tvm.transform.PassContext(opt_level=3, config=options(config, "compact", 196352)):
        with pytest.raises(tilelang.tvm.error.TVMError, match="UB layout exceeds budget"):
            tilelang.lower(prim, target="ascendc", platform="M300")
    with tilelang.tvm.transform.PassContext(opt_level=3, config=options(config, "loop", 196352)):
        compiled = tilelang.lower(prim, target="ascendc", platform="M300")
    source = compiled.kernel_source
    assert "InitBuffer(ascend_ub, 192928)" in source
    for call in ("Maxs", "Mins"):
        assert re.search(rf"AscendC::{call}<float>\(y_clamped.*?, 7168\);", source)
    lines = [line.strip() for line in source.splitlines()]
    helpers = [
        i
        for i, line in enumerate(lines)
        if line.startswith(("tl::ascend::Broadcast<", "tl::ascend::reduce_2d<"))
    ]
    assert len(helpers) == 5
    for i in helpers:
        assert lines[i - 1] == lines[i + 1] == "AscendC::PipeBarrier<PIPE_ALL>();"


@T.prim_func
def _view_probe(
    raw: T.Tensor((64,), "int32"),
    other: T.Tensor((64,), "float32"),
    saved: T.Tensor((64,), "float32"),
    result: T.Tensor((64,), "float32"),
):
    with T.Kernel(1, threads=1, is_npu=True):
        src = T.alloc_ub((64,), "int32")
        view = T.alloc_ub((64,), "float32")
        temp = T.alloc_ub((64,), "float32")
        with T.Scope("V"):
            T.copy(raw, src)
            T.barrier_all()
            T.reinterpretcast(view, src, "float")
            T.barrier_all()
            T.copy(other, temp)
            T.barrier_all()
            T.copy(temp, saved)
            T.barrier_all()
            T.copy(view, result)


@board
def test_depthwise_scalar_arguments_follow_vector_casts():
    # A 16-element final column band exercises both epilogues. These values
    # change between launches so that stale scalar reads cannot pass by chance.
    shape = (64, 64, 272)
    prim, config = example("depthwise", (*shape, "float16"))
    kernel = tilelang.compile(
        single_vector(prim),
        target="ascendc",
        platform="M300",
        out_idx=[-1],
        pass_configs=options(config, "loop", 65792),
    )
    for seed in (0, 1, 2, 47):
        inputs, expected = depthwise_inputs(*shape, seed)
        actual = kernel(*(x.npu() for x in inputs)).cpu()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@board
@pytest.mark.parametrize("strategy", ["", "compact", "inplace"])
def test_view_lives_until_last_use(strategy):
    kernel = tilelang.compile(
        _view_probe,
        out_idx=[-2, -1],
        target="ascendc",
        platform="M300",
        pass_configs={"tl.ascend_ub_strategy": strategy},
    )
    x = torch.arange(1, 65).float()
    saved, result = kernel(x.view(torch.int32).npu(), (-x).npu())
    assert torch.equal(saved.cpu(), -x)
    assert torch.equal(result.cpu(), x)


@board
@pytest.mark.parametrize("causal", [True, False])
def test_attention_across_a_tile_boundary(causal):
    weights = torch.full((2, 64, 64), 1 / 64, dtype=torch.float16)
    values = torch.zeros(2, 64, 64, dtype=torch.float16)
    values[:, 32:] = 1
    result = prefill_context(2, 2, 64, causal)(weights.npu(), values.npu()).cpu()
    expected = torch.full_like(result, 0.5)
    if causal:
        expected[:32] = 0
    assert torch.equal(result, expected)


def test_invalid_channel_and_position_groups():
    with pytest.raises(ValueError, match="aligned channel slice"):
        batch_norm.__wrapped__(512, "add_relu", 2, 64)
    with pytest.raises(ValueError, match="aligned channel slice"):
        batch_norm.__wrapped__(512, "relu", 1, 96)
    with pytest.raises(ValueError, match="patch group"):
        patches.__wrapped__(7, 512, 3, 1, 2)
    with pytest.raises(ValueError, match="Pool width"):
        global_mean.__wrapped__(192)


@board
@pytest.mark.parametrize(
    "n,channels,stride,positions", [(7, 64, 1, 9), (14, 256, 2, 3), (7, 512, 1, 1)]
)
def test_padding_and_patch_order(n, channels, stride, positions):
    image = torch.randn((n, n, channels), generator=torch.Generator().manual_seed(310)).half()
    data = F.pad(image.flatten(0, 1), (0, 0, 0, padded_rows(n) - n * n), value=99)
    expected = F.unfold(image.permute(2, 0, 1).unsqueeze(0).float(), 3, padding=1, stride=stride)
    count = (n // stride) ** 2
    expected = expected.view(channels, 9, count).permute(2, 1, 0).reshape(count, -1)
    result = patches(n, channels, 3, stride, positions)(data.npu()).cpu()
    assert torch.equal(result[:count], expected.half())
    assert not result[count:].count_nonzero()


@board
def test_pool_groups_exclude_padding_and_preserve_channel_order():
    data = torch.randn((64, 512), generator=torch.Generator().manual_seed(310)).half()
    data[49:] = torch.nan
    expected = torch.zeros(512)
    for row in data[:49]:
        expected.add_(row.float())
    expected = (expected * (1 / 49)).half()
    for width in (512, 256, 128):
        assert torch.equal(global_mean(width)(data.npu()).cpu(), expected)


@board
@pytest.mark.parametrize("budget,selected", [(12288, (2,)), (1792, (1, 64))])
def test_automatic_tiling_preserves_residual_values(budget, selected):
    plan = select_ub_tile(
        batch_norm,
        [(512, "add_relu", t) for t in (8, 4, 2, 1)]
        + [(512, "add_relu", 1, cols) for cols in (256, 128, 64)],
        budget=budget,
        pass_configs={"tl.ascend_ub_strategy": "inplace"},
    )
    assert plan.args[2:] == selected
    rng = torch.Generator().manual_seed(42)
    x, skip = torch.randn((2, 32, 512), generator=rng).half()
    weight, offset = torch.randn((2, 512), generator=rng)
    expected = (x.float() * weight + offset + skip.float()).relu().half()
    result = plan.compile()(x.npu(), weight.npu(), offset.npu(), skip.npu()).cpu()
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
