"""UB broadcast lifetime and compact-vector multiplication on M300."""

import os

import pytest

import tilelang
from tilelang import language as T, tvm
from test_ascend_ub_split import (
    ORIGINS,
    SHAPES,
    SPLIT,
    _check_undo,
    _example,
    _module,
    _mul,
    _op,
    _serial,
    _tile,
)

tir = tvm.tir
FUSE = "tl.ascend_ub_fuse_broadcast_mul"
KILL = "tl.ascend_ub_split_broadcast"
VECTOR = "tl.ascend_ub_vector_broadcast"
DEFS = "tl.ascend_ub_fused_broadcasts"
MULS = "tl.ascend_ub_fused_muls"
LOOP = "tl.ascend_ub_loop_reuse"
CONFIG = {
    "tl.ascend_memory_planning": True,
    "tl.ascend_auto_sync": True,
    "tl.ascend_ub_strategy": "compact",
    LOOP: True,
    VECTOR: True,
}


def _case(axis=0):
    x, dst, out = [_tile(name, 512) for name in ("x", "expanded", "out")]
    coeff = _tile("coeff", 8 if axis else 64)
    tmp = tir.decl_buffer((256,), "uint8", name="work", scope="shared.ub")
    bc = _op(
        "broadcast",
        f"Broadcast<float, 2, {axis}, false>",
        dst.access_ptr("w"),
        coeff.access_ptr("r"),
        tmp.access_ptr("w"),
        2,
        8,
        64,
        8 if axis else 1,
        1 if axis else 64,
    )
    return [x, dst, out, coeff, tmp], bc, _mul(out, x, dst, 512)


def _mod(bufs, seq, **kwargs):
    layout = {buf.data: [8, 64, 8, 64] for buf in bufs[:3]}
    return _module(bufs, seq, layout=layout, **kwargs)


def _plan(mod, mode="both", **kwargs):
    cfg = {**CONFIG, FUSE: mode, **kwargs}
    with tvm.transform.PassContext(config=cfg):
        return tilelang.transform.AscendMemoryPlanning()(mod)["main"]


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("trips", [1, 2, 3])
def test_adjacent_pairs_sharing_evaluate_nodes(axis, trips):
    bufs, bc, mul = _case(axis)
    mod = _mod(bufs, [_serial([bc, mul], trips), _serial([bc, mul], trips)])
    before = _plan(mod, "")
    tvm.ir.assert_structural_equal(_plan(mod, f"axis{1 - axis}"), before)
    after = _plan(mod, f"axis{axis}")
    assert int(after.attrs[DEFS]) == int(after.attrs[MULS]) == 2
    assert int(after.attrs["tl.ascend_ub_bytes"]) < int(before.attrs["tl.ascend_ub_bytes"])
    for key in (*SHAPES, "size_map", "address_map"):
        assert {v.name for v in after.attrs[key]} == {"x", "coeff", "out"}
    assert after.script().count("ascend_m300_broadcast_mul") == 2
    assert "expanded" not in after.script() and "work" not in after.script()
    assert "expanded" in mod.script() and DEFS not in mod["main"].attrs


@pytest.mark.parametrize("trips", [1, 2, 3])
def test_hoisted_scale_reused_for_in_place_consumers(trips):
    bufs, bc, mul = _case(1)
    _, dst, out, *_ = bufs
    barrier = tir.AttrStmt(tir.const(0), "resource_scope", 1, _op("pipe_barrier", "ALL"))
    mod = _mod(bufs, [bc, barrier, _serial([mul, _mul(out, out, dst, 512)], trips)])
    after = _plan(mod)
    assert int(after.attrs[DEFS]) == 1 and int(after.attrs[MULS]) == 2
    assert after.script().count("ascend_pipe_barrier") == 1
    assert after.script().count("ascend_m300_broadcast_mul") == 2


@pytest.mark.parametrize(
    "fault",
    [
        "padded",
        "padded_input",
        "wrong_axes",
        "missing_shape",
        "tag",
        "dst_offset",
        "src_mask",
        "partial",
        "mul_count",
        "bad_output",
        "malformed_scratch",
        "left",
        "hidden",
        "out_alias",
        "additional",
        "changed",
        "backedge",
        "conditional",
        "nested",
        "zero",
        "dynamic",
        "escaping",
        "unhandled",
        "manual",
        "platform",
        "strategy",
        "model",
        "fixed",
        "without_loop",
    ],
)
def test_no_partial_rewrite(fault):
    bufs, bc, mul = _case(1)
    x, dst, out, coeff, tmp = bufs
    seq, attrs, options = [bc, mul], {}, {}
    change = _op("fill", "Fill<float>", coeff.access_ptr("w"), tir.const(2.0), 8)
    if fault in ("padded", "padded_input"):
        attrs["padded"] = dst if fault == "padded" else x
    elif fault == "tag":
        seq[0] = _op("broadcast", "Broadcast<float, 2, 1, true>", *bc.value.args[1:])
    elif fault in ("dst_offset", "src_mask", "partial", "malformed_scratch"):
        args = list(bc.value.args)
        if fault == "dst_offset":
            args[1] = dst.access_ptr("w", offset=8)
        elif fault == "src_mask":
            args[2] = coeff.access_ptr("rw")
        elif fault == "partial":
            args[5] = 7
        else:
            args[3] = tmp.access_ptr("r")
        seq[0] = _op("broadcast", *args)
    elif fault == "mul_count":
        seq[1] = _mul(out, x, dst, 504)
    elif fault == "bad_output":
        seq[1] = _mul(out, x, dst, 512, mask="rw")
    elif fault == "left":
        seq[1] = _mul(out, dst, x, 512)
    elif fault == "hidden":
        ptr = x.access_ptr("r")
        hidden = tir.Call(ptr.dtype, ptr.op, [tir.BufferLoad(dst, [0]), *ptr.args[1:]])
        seq[1] = _op("mul", out.access_ptr("w"), hidden, dst.access_ptr("r"), 512)
    elif fault == "out_alias":
        seq[1] = _mul(dst, x, dst, 512)
    elif fault == "additional":
        seq += [bc, _op("abs", out.access_ptr("w"), dst.access_ptr("r"), 512)]
    elif fault == "changed":
        seq = [bc, change, mul]
    elif fault == "backedge":
        seq = [bc, _serial([mul, change])]
    elif fault == "conditional":
        seq = [bc, tir.IfThenElse(tir.Var("cond", "bool"), mul, None)]
    elif fault == "nested":
        seq = [_serial([_serial(seq), change])]
    elif fault in ("zero", "dynamic"):
        seq = [_serial(seq, 0 if fault == "zero" else tir.Var("n", "int32"))]
    elif fault == "escaping":
        seq += [_op("abs", out.access_ptr("w"), tmp.access_ptr("r"), 256)]
    elif fault == "unhandled":
        seq += [tir.Evaluate(tir.call_extern("handle", "unknown", x.access_ptr("r")))]
    elif fault == "manual":
        options["tl.ascend_auto_sync"] = False
    elif fault == "platform":
        attrs["platform"] = "A3"
    elif fault == "strategy":
        options["tl.ascend_ub_strategy"] = "reuse"
    elif fault == "model":
        attrs["model"] = "pto"
    elif fault == "fixed":
        attrs["fixed"] = x
    elif fault == "without_loop":
        seq = [_serial(seq)]
        options[LOOP] = False
    mod = _mod(bufs, seq, **attrs)
    if fault in ("missing_shape", "wrong_axes"):
        func = mod["main"]
        shapes = dict(func.attrs["logic_buffer_shapes"])
        if fault == "missing_shape":
            del shapes[coeff.data]
        else:
            shapes[dst.data] = [64, 8, 64, 8]
        mod = tvm.IRModule({"main": func.with_attr("logic_buffer_shapes", shapes)})
    tvm.ir.assert_structural_equal(_plan(mod, **options), _plan(mod, "", **options))


def test_unknown_mode_is_an_error():
    bufs, bc, mul = _case()
    with pytest.raises(tvm.error.TVMError, match="Unknown tl.ascend_ub_fuse_broadcast_mul"):
        _plan(_mod(bufs, [bc, mul]), "auto")


def _program(axis, rows, cols):
    length = rows if axis else cols

    @T.prim_func
    def main(
        a: T.Tensor((rows, cols), "float32"),
        coeff: T.Tensor((length,), "float32"),
        result: T.Tensor((rows, cols), "float32"),
    ):
        with T.Kernel(1, threads=1, is_npu=True):
            x = T.alloc_ub((rows, cols), "float32")
            packed = T.alloc_ub((length,), "float32")
            expanded = T.alloc_ub((rows, cols), "float32")
            T.copy(a, x)
            T.copy(coeff, packed)
            T.tile.broadcast(expanded, packed, axis=axis)
            T.tile.mul(x, x, expanded)
            T.copy(x, result)

    return main


@pytest.mark.parametrize("axis", [0, 1])
def test_codegen_and_barriers(axis):
    func = _program(axis, 8, 64)
    with tvm.transform.PassContext(opt_level=3, config=CONFIG):
        source = tilelang.lower(func, target="ascendc", platform="M300").kernel_source
        assert "M300VectorBroadcast<" in source and "M300BroadcastMul<" not in source
    with tvm.transform.PassContext(opt_level=3, config={**CONFIG, FUSE: "both"}):
        fast = tilelang.lower(func, target="ascendc", platform="M300")
    ((_, body),) = fast.device_mod.functions_items()
    assert int(body.attrs[DEFS]) == int(body.attrs[MULS]) == 1
    assert "expanded" not in fast.kernel_source and "tmp_ub" not in fast.kernel_source
    helper = f"M300BroadcastMul<{axis}, 8, 64>"
    lines = fast.kernel_source.splitlines()
    (i,) = (i for i, line in enumerate(lines) if helper in line)
    assert all("PipeBarrier<PIPE_ALL>" in lines[j] for j in (i - 1, i + 1))


@pytest.mark.skipif(os.getenv("TL_PLATFORM") != "M300", reason="M300 device test")
@pytest.mark.parametrize("axis,rows,cols", [(0, 3, 24), (0, 8, 1024), (1, 8, 8), (1, 16, 72)])
def test_npu_mul_matches_vector_broadcast_bitwise(axis, rows, cols):
    import torch

    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("No NPU")
    func = _program(axis, rows, cols)
    kernels = []
    for mode, flags in (("", None), ("both", None), ("both", ["--cce-auto-sync=off"])):
        kernel = tilelang.compile(
            func,
            out_idx=[],
            pass_configs={**CONFIG, FUSE: mode},
            target="ascendc",
            platform="M300",
            compile_flags=flags,
        )
        assert ("M300BroadcastMul" in kernel.get_kernel_source()) == bool(mode)
        kernels.append(kernel)
    # Compare with the original device Mul, including subnormal inputs,
    # signed zero, infinities and NaNs with different signs and payloads.
    special = torch.tensor(
        [
            0,
            0x80000000,
            1,
            0x80000001,
            0x007FFFFF,
            0x00800000,
            0x7F800000,
            0xFF800000,
            0x7FC11111,
            0xFFC22222,
            0x7F800001,
            0xFF800001,
            0x3F800000,
            0xBF800000,
            0x7F7FFFFF,
            0xFF7FFFFF,
        ]
    ).int()
    length = rows if axis else cols
    rng = torch.Generator().manual_seed(3104)
    for i in range(24):
        if i < len(special):
            packed = special.roll(i).repeat(length // 16 + 1)[:length]
            data = special.repeat(rows * cols // 16 + 1)[: rows * cols].reshape(rows, cols)
        else:
            data = torch.randint(-(2**31), 2**31, (rows, cols), dtype=torch.int32, generator=rng)
            packed = torch.randint(-(2**31), 2**31, (length,), dtype=torch.int32, generator=rng)
        inputs = data.view(torch.float32).npu(), packed.view(torch.float32).npu()
        answers = []
        for j, kernel in enumerate(kernels):
            out = torch.full((rows, cols), float(j)).npu()
            kernel(*inputs, out)
            answers.append(out.cpu().view(torch.int32))
        assert torch.equal(answers[0], answers[1]) and torch.equal(answers[0], answers[2]), i


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("loop", [True, False])
def test_complete_broadcast_kills_only_the_covered_value(axis, loop):
    bufs, bc, mul = _case(axis)
    a, b, temp = [_tile(name, 512) for name in ("a", "b", "temp")]
    pressure = _mul(temp, a, b, 512)
    x, dst, out, *_ = bufs
    if loop:
        # Both scratch inputs die at pressure. Their first writes keep them
        # local to the iteration, so only the old broadcast crosses the peak.
        seq = [_serial([_mul(a, x, x, 512), _mul(b, x, x, 512), pressure, bc, mul])]
    else:
        seq = [bc, mul, pressure, bc, _mul(out, out, dst, 512)]
    mod = _mod([*bufs, a, b, temp], seq)
    opts = {SPLIT: True, KILL: True}
    old = _plan(mod, "", **{SPLIT: True})
    new = _plan(mod, "", **opts)
    assert int(new.attrs["tl.ascend_ub_bytes"]) < int(old.attrs["tl.ascend_ub_bytes"])
    assert DEFS not in new.attrs
    if loop:
        assert ORIGINS not in new.attrs
        tvm.ir.assert_structural_equal(old.body, new.body)
    else:
        assert dict(new.attrs[ORIGINS]) == {"expanded_ubv1": "expanded"}
        _check_undo(old, new)
    limit = int(new.attrs["tl.ascend_ub_bytes"])
    with pytest.raises(tvm.error.TVMError, match="UB layout exceeds budget"):
        _plan(mod, "", **{SPLIT: True, "tl.ascend_ub_budget": limit})
    _plan(mod, "", **{**opts, "tl.ascend_ub_budget": limit})
    tvm.ir.assert_structural_equal(_plan(mod, "", **{KILL: True}), old)


@pytest.mark.parametrize("fault", ["partial", "mask", "tag", "offset", "bad_use", "padded"])
def test_broadcast_overwrite_falls_back_as_a_whole(fault):
    bufs, bc, mul = _case()
    x, dst, out, *_ = bufs
    a, b, temp = [_tile(name, 512) for name in ("a", "b", "temp")]
    args = list(bc.value.args)
    if fault == "partial":
        args[6] = 32
    elif fault == "mask":
        args[1] = dst.access_ptr("rw")
    elif fault == "tag":
        args[0] = "Broadcast<float, 2, 0, true>"
    elif fault == "offset":
        args[1] = dst.access_ptr("w", offset=8)
    last = _mul(out, x, dst, 504) if fault == "bad_use" else mul
    seq = [bc, mul, _mul(temp, a, b, 512), _op("broadcast", *args), last]
    mod = _mod([*bufs, a, b, temp], seq, padded=dst if fault == "padded" else None)
    tvm.ir.assert_structural_equal(
        _plan(mod, "", **{SPLIT: True, KILL: True}), _plan(mod, "", **{SPLIT: True})
    )


POINT = "tl.ascend_ub_split_elementwise"


@pytest.mark.parametrize("op", ["sub", "fill", "maxs", "mins", "reciprocal"])
@pytest.mark.parametrize("partial", [False, True])
def test_counted_elementwise_definitions(op, partial):
    bufs, seq = _example()
    a, b, s, *_ = bufs
    n = 32 if partial else 64
    args = [s.access_ptr("w"), a.access_ptr("r")]
    if op == "fill":
        args = ["Fill<float>", s.access_ptr("w"), tir.const(1.0)]
    elif op == "sub":
        args.append(b.access_ptr("r"))
    elif op in ("maxs", "mins"):
        args.append(tir.const(1.0))
    seq[4] = _op(op, *args, n)
    mod = _module(bufs, seq)
    previous = _plan(mod, "", **{SPLIT: True})
    actual = _plan(mod, "", **{SPLIT: True, POINT: True})
    assert ORIGINS not in previous.attrs
    if partial:
        tvm.ir.assert_structural_equal(previous, actual)
    else:
        assert dict(actual.attrs[ORIGINS]) == {"s_ubv1": "s"}
        _check_undo(previous, actual)
        assert int(actual.attrs["tl.ascend_ub_bytes"]) < int(previous.attrs["tl.ascend_ub_bytes"])
