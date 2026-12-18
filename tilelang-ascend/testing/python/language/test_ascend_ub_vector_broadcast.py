"""Selection and fallback for the M300 FP32 Broadcast template."""

import os

import pytest

import tilelang
from tilelang import language as T, tvm
from tilelang.engine.lower import device_codegen

OPTION = "tl.ascend_ub_vector_broadcast"


def _program(axis: int, rows: int = 8, cols: int = 64, dtype: str = "float32"):
    # Use the broadcast dtype-coverage kernel with a packed vector on either axis.
    width = rows if axis else cols

    @T.prim_func
    def main(source: T.Tensor((width,), dtype), result: T.Tensor((rows, cols), dtype)):
        with T.Kernel(1, is_npu=True) as (_, vid):
            src = T.alloc_ub((width,), dtype)
            dst = T.alloc_ub((rows, cols), dtype)
            if vid == 0:
                T.copy(source, src)
                T.tile.broadcast(dst, src, axis=axis)
                T.copy(dst, result)

    return main


def _lower(func, enabled=True, platform="M300", sync=True):
    cfg = {
        "tl.ascend_auto_sync": sync,
        "tl.ascend_ub_strategy": "compact",
        "tl.ascend_memory_planning": True,
    }
    if enabled is not None:
        cfg[OPTION] = enabled
    with tvm.transform.PassContext(opt_level=3, config=cfg):
        return tilelang.lower(func, target="ascendc", platform=platform)


@pytest.mark.parametrize("axis", [0, 1])
def test_exact_source_and_sync(axis):
    f = _program(axis)
    base = _lower(f, None)
    fast = _lower(f)
    assert _lower(f, False).kernel_source == base.kernel_source
    tvm.ir.assert_structural_equal(base.device_mod, fast.device_mod)
    name = f"M300VectorBroadcast<float, 2, {axis}, false>"
    source = fast.kernel_source
    assert source.count(name) == 1
    assert source.replace("M300VectorBroadcast", "Broadcast") == base.kernel_source
    lines = source.splitlines()
    i = next(i for i, line in enumerate(lines) if name in line)
    assert all("PipeBarrier<PIPE_ALL>" in lines[j] for j in (i - 1, i + 1))


@pytest.mark.parametrize(
    "program,options",
    [
        ({"dtype": "float16"}, {}),
        ({"axis": 1, "rows": 4}, {}),
        ({"cols": 19}, {}),
        ({}, {"platform": "A3"}),
        ({}, {"sync": False}),
    ],
)
def test_ineligible_broadcast_retains_original(program, options):
    func = _program(**{"axis": 0, **program})
    source = _lower(func, **options).kernel_source
    assert "M300VectorBroadcast" not in source
    assert source == _lower(func, False, **options).kernel_source


def _assert_scalar(gv, func):
    with tvm.transform.PassContext(config={OPTION: True, "tl.ascend_auto_sync": True}):
        module = tvm.IRModule({gv: func})
        source = device_codegen(module, func.attrs["target"], "M300").get_source()
    assert "M300VectorBroadcast" not in source and "tl::ascend::Broadcast<" in source


@pytest.mark.parametrize("fault", ["overlap", "misaligned", "padded", "no_shape", "transposed"])
def test_codegen_checks_the_physical_layout(fault):
    mod = _lower(_program(0)).device_mod
    ((gv, func),) = mod.functions_items()
    addr = dict(func.attrs["address_map"])
    names = {v.name: v for v in addr}
    src, dst = names["src"], names["dst"]
    if fault in ("overlap", "misaligned"):
        addr[src] = addr[dst] + 32 if fault == "overlap" else 65540
        func = func.with_attr("address_map", addr)
    else:
        shapes = dict(func.attrs["logic_buffer_shapes"])
        if fault == "no_shape":
            del shapes[src]
        elif fault == "transposed":
            shapes[dst] = [64, 8, 64, 8]
        else:
            shapes[src] = [1, 64, 1, 63]
        func = func.with_attr("logic_buffer_shapes", shapes)
    _assert_scalar(gv, func)


@pytest.mark.parametrize("arg,field,value", [(1, 2, 8), (1, 3, 504), (2, 3, 56), (2, 4, 3)])
def test_codegen_requires_whole_access_pointers(arg, field, value):
    tir = tvm.tir
    ((gv, func),) = _lower(_program(0)).device_mod.functions_items()

    def mutate(call):
        if not isinstance(call, tir.Call) or "ascend_broadcast" not in call.op.name:
            return call
        operands = list(call.args)
        ptr = operands[arg]
        fields = list(ptr.args)
        fields[field] = tir.const(value, fields[field].dtype)
        operands[arg] = tir.Call(ptr.dtype, ptr.op, fields)
        return tir.Call(call.dtype, call.op, operands)

    altered = tir.stmt_functor.ir_transform(func.body, None, mutate, ["tir.Call"])
    _assert_scalar(gv, func.with_body(altered))


@pytest.mark.skipif(os.getenv("TL_PLATFORM") != "M300", reason="M300 device test")
@pytest.mark.parametrize(
    "axis,rows,cols",
    [(0, 3, 24), (0, 8, 8), (0, 16, 72), (0, 8, 1024), (1, 8, 8), (1, 16, 72), (1, 32, 256)],
)
def test_npu_broadcast_preserves_payloads(axis, rows, cols):
    import torch

    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("No NPU")
    func = _program(axis, rows, cols)
    kernels = []
    for enabled, flags in ((False, None), (True, None), (True, ["--cce-auto-sync=off"])):
        cfg = {
            "tl.ascend_auto_sync": True,
            "tl.ascend_ub_strategy": "compact",
            "tl.ascend_memory_planning": True,
            OPTION: enabled,
        }
        kernel = tilelang.compile(
            func,
            out_idx=[],
            pass_configs=cfg,
            target="ascendc",
            platform="M300",
            compile_flags=flags,
        )
        assert ("M300VectorBroadcast" in kernel.get_kernel_source()) == enabled
        kernels.append(kernel)

    # Never perform floating-point arithmetic on the payloads, even on the host.
    # Include both zero signs, subnormals, infinities and quiet/signaling NaNs.
    words = [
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
    length = rows if axis else cols
    rng = torch.Generator().manual_seed(3103)
    for i in range(10):
        if i < 2:
            src = torch.tensor((words * (length // 16 + 2))[i * 8 : i * 8 + length]).int()
        else:
            src = torch.randint(-(2**31), 2**31, (length,), dtype=torch.int32, generator=rng)
        gold = (src[:, None] if axis else src[None, :]).expand(rows, cols)
        x = src.view(torch.float32).npu()
        for kernel in kernels:
            y = gold.bitwise_not().contiguous().view(torch.float32).npu()
            kernel(x, y)
            assert torch.equal(y.cpu().view(torch.int32), gold)
