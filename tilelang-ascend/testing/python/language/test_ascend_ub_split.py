"""UB definition splitting on pre-planning TIR. No NPU required."""

import pytest

import tilelang
import tilelang.language as T
from tilelang import tvm

tir = tvm.tir
SPLIT = "tl.ascend_ub_live_range_split"
ORIGINS = "tl.ascend_ub_split_origins"
SHAPES = ("initial_buffer_shapes", "buffer_shapess", "logic_buffer_shapes")


def _tile(name: str, n: int = 64) -> tir.Buffer:
    return tir.decl_buffer((n,), "float32", name=name, scope="shared.ub")


def _op(name: str, *args) -> tir.Evaluate:
    return tir.Evaluate(tir.call_intrin("handle", tvm.ir.Op.get("tl.ascend_" + name), *args))


def _mul(dst, lhs, rhs, count=64, offset=0, mask="w") -> tir.Evaluate:
    return _op(
        "mul", dst.access_ptr(mask, offset=offset), lhs.access_ptr("r"), rhs.access_ptr("r"), count
    )


def _example() -> tuple:
    a, b, s, u, v, w, out = bufs = [_tile(name) for name in "absuvwo"]
    define = _mul(s, a, b)
    # Deliberately share the Evaluate object across distinct occurrences.
    return bufs, [define, _mul(u, s, b), _mul(v, a, b), _mul(w, u, v), define, _mul(out, s, w)]


def _module(
    bufs, seq, *, platform="M300", model="ascendc", fixed=None, padded=None, gm=None, layout=None
) -> tvm.IRModule:
    body = seq[0] if len(seq) == 1 else tir.SeqStmt(seq)
    for buf in reversed(bufs):
        body = tir.Allocate(buf.data, buf.dtype, buf.shape, tir.const(True, "bool"), body)
    buffers = {} if gm is None else {tir.Var("handle", "handle"): gm}
    func = tir.PrimFunc(list(buffers), body, buffer_map=buffers).with_attr("npu_platform", platform)
    func = func.with_attr("target", tvm.target.Target("llvm -model=" + model))
    for key in SHAPES:
        shapes = {}
        for buf in bufs:
            n = int(buf.shape[0])
            shape = [1, n, 1, n] if key == "logic_buffer_shapes" else [n]
            if key == "logic_buffer_shapes" and layout is not None:
                shape = layout.get(buf.data, shape)
            if padded is buf and key == "logic_buffer_shapes":
                shape[-1] -= 1
            shapes[buf.data] = shape
        func = func.with_attr(key, shapes)
    if fixed is not None:
        func = func.with_attr("address_map", {fixed.data: 0})
    return tvm.IRModule({"main": func})


def _plan(
    mod, *, split=True, sync=True, strategy="compact", limit=0, loop=False, dma=False
) -> tir.PrimFunc:
    config = {
        SPLIT: split,
        "tl.ascend_auto_sync": sync,
        "tl.ascend_ub_strategy": strategy,
        "tl.ascend_ub_budget": limit,
        "tl.ascend_ub_loop_reuse": loop,
        "tl.ascend_ub_split_dma": dma,
    }
    with tvm.transform.PassContext(config=config):
        return tilelang.transform.AscendMemoryPlanning()(mod)["main"]


def _check_undo(before: tir.PrimFunc, after: tir.PrimFunc) -> None:
    attrs = after.attrs
    names = {v.name: v for v in attrs["address_map"]}
    origins = {names[k]: names[v] for k, v in attrs[ORIGINS].items()}
    for new, old in origins.items():
        assert int(attrs["size_map"][new]) == int(attrs["size_map"][old])
        for key in SHAPES:
            tvm.ir.assert_structural_equal(attrs[key][new], attrs[key][old])

    def remove(stmt):
        return stmt.body if stmt.buffer_var in origins else stmt

    clean = tir.stmt_functor.ir_transform(after.body, None, remove, ["tir.Allocate"])
    tvm.ir.assert_structural_equal(before.body, tir.stmt_functor.substitute(clean, origins))


def test_independent_definitions_can_rescue_an_overflow() -> None:
    mod = _module(*_example())
    original = _plan(mod, split=False)
    assert int(original.attrs["tl.ascend_ub_bytes"]) == 1536
    with pytest.raises(tvm.error.TVMError, match="lower bound 1536, limit 1280"):
        _plan(mod, split=False, limit=1280)
    after = _plan(mod, limit=1280)
    assert int(after.attrs["tl.ascend_ub_bytes"]) == 1280
    assert dict(after.attrs[ORIGINS]) == {"s_ubv1": "s"}
    _check_undo(original, after)
    assert "address_map" not in mod["main"].attrs
    assert "s_ubv1" not in mod.script()
    with pytest.raises(tvm.error.TVMError, match="lower bound 1280, limit 1248"):
        _plan(mod, limit=1248)


def test_scalar_overwrite_then_read_modify_write() -> None:
    bufs, seq = _example()
    a, _, s, *_ = bufs
    seq[4:5] = [
        _op("muls", s.access_ptr("w"), a.access_ptr("r"), tir.const(-1.0, "float32"), 64),
        _op("exp", s.access_ptr("w"), s.access_ptr("r"), 64),
        _op("adds", s.access_ptr("w"), s.access_ptr("r"), tir.const(1.0, "float32"), 64),
    ]
    mod = _module(bufs, seq)
    after = _plan(mod)
    body = after.body
    while isinstance(body, tir.Allocate):
        body = body.body
    assert body[0].value.args[0].args[1].same_as(s.data)
    for index, operands in ((4, [0]), (5, [0, 1]), (6, [0, 1]), (7, [1])):
        for arg in operands:
            assert body[index].value.args[arg].args[1].name == "s_ubv1"
    _check_undo(mod["main"], after)


def test_name_collision_and_ir_roundtrip() -> None:
    bufs, seq = _example()
    bufs[-1] = _tile("s_ubv1")
    seq[-1] = _mul(bufs[-1], bufs[2], bufs[5])
    source = tvm.ir.save_json(_module(bufs, seq))
    for _ in range(2):
        mod = tvm.ir.load_json(source)
        result = _plan(mod)
        assert dict(result.attrs[ORIGINS]) == {"s_ubv1_": "s"}
        _check_undo(mod["main"], result)


def test_equal_span_keeps_the_original_ir() -> None:
    bufs, seq = _example()
    mod = _module(bufs[:3], [seq[0], seq[0]])
    result = _plan(mod)
    assert ORIGINS not in result.attrs
    tvm.ir.assert_structural_equal(result, _plan(mod, split=False))


@pytest.mark.parametrize(
    "platform,model,sync,strategy",
    [
        ("A3", "ascendc", True, "compact"),
        ("M300", "pto", True, "compact"),
        ("M300", "ascendc", False, "compact"),
        ("M300", "ascendc", True, "reuse"),
        ("M300", "ascendc", True, "inplace"),
        ("M300", "ascendc", True, "search"),
        ("M300", "ascendc", True, ""),
    ],
)
def test_policy_guards(platform, model, sync, strategy) -> None:
    mod = _module(*_example(), platform=platform, model=model)
    assert ORIGINS not in _plan(mod, sync=sync, strategy=strategy).attrs


@pytest.mark.parametrize(
    "hazard",
    [
        "partial",
        "slice",
        "rw",
        "masked",
        "unknown",
        "escape",
        "view",
        "fixed",
        "padded",
        "branch",
        "scalar_read",
        "inplace",
        "first_read",
    ],
)
def test_unsafe_or_ambiguous_boundaries(hazard: str) -> None:
    bufs, seq = _example()
    a, b, s, u, *_ = bufs
    options = {}
    if hazard == "partial":
        seq[4] = _mul(s, a, b, 32)
    elif hazard == "slice":
        seq[4] = _mul(s, a, b, 32, offset=32)
    elif hazard == "rw":
        seq[4] = _mul(s, a, b, mask="rw")
    elif hazard == "masked":
        seq[4] = _op("mul", *seq[4].value.args, 1, 1, 1, 8, 8, 8)
    elif hazard == "unknown":
        seq.insert(2, tir.Evaluate(tir.call_extern("handle", "unknown", s.access_ptr("r"))))
    elif hazard == "escape":
        seq[1] = tir.LetStmt(tir.Var("p", "handle"), s.data, seq[1])
    elif hazard == "view":
        view = _tile("view")
        bufs.append(view)
        seq.insert(2, tir.Evaluate(T.reinterpretcast(view, s, "float")))
    elif hazard == "fixed":
        options["fixed"] = s
    elif hazard == "padded":
        options["padded"] = s
    elif hazard == "branch":
        seq[4] = tir.IfThenElse(tir.const(True, "bool"), seq[4], None)
    elif hazard == "scalar_read":
        seq.insert(2, _op("muls", u.access_ptr("w"), u.access_ptr("r"), s[0], 64))
    elif hazard == "inplace":
        seq[4] = _mul(s, s, b)
    elif hazard == "first_read":
        seq.insert(0, _mul(a, s, b))
    mod = _module(bufs, seq, **options)
    result = _plan(mod)
    assert ORIGINS not in result.attrs
    tvm.ir.assert_structural_equal(result, _plan(mod, split=False))


def _serial(seq, trips=3) -> tir.For:
    body = seq[0] if len(seq) == 1 else tir.SeqStmt(seq)
    return tir.For(tir.Var("i", "int32"), 0, trips, tir.ForKind.SERIAL, body)


@pytest.mark.parametrize("trips", [1, 2, 3, 100000])
def test_version_count_does_not_depend_on_trip_count(trips: int) -> None:
    bufs, seq = _example()
    # Every iteration starts with a full definition. The exit consumes the
    # last value, never the first one or a copy allocated on each iteration.
    mod = _module(bufs, [_serial(seq[:-1], trips), seq[-1]])
    result = _plan(mod, loop=True)
    assert dict(result.attrs[ORIGINS]) == {"s_ubv1": "s"}
    assert len(result.attrs["address_map"]) == 8
    assert int(result.attrs["tl.ascend_ub_bytes"]) == 1280
    body = result.body
    while isinstance(body, tir.Allocate):
        body = body.body
    assert int(body[0].extent) == trips
    assert body[1].value.args[1].args[1].name == "s_ubv1"
    _check_undo(mod["main"], result)
    assert ORIGINS not in _plan(mod).attrs


@pytest.mark.parametrize("case", ["zero", "dynamic", "nested", "carried", "conditional"])
def test_nonuniform_or_loop_carried_definition(case: str) -> None:
    bufs, seq = _example()
    a, b, s, u, v, w, _ = bufs
    if case == "carried":
        # pre = s*b, s = w*pre. For a=1,b=2,s=1, w=8 this yields
        # 16,256,4096. Binding the first read to the entry value yields 16.
        pre = _tile("pre")
        bufs.append(pre)
        seq[4] = _mul(s, w, pre)
        loop = _serial([_mul(pre, s, b), *seq])
    elif case == "zero":
        loop = _serial(seq, 0)
    elif case == "dynamic":
        loop = _serial(seq, tir.Var("n", "int32"))
    elif case == "nested":
        loop = _serial([_serial(seq)])
    else:
        loop = _serial([*seq[:4], tir.IfThenElse(tir.const(True, "bool"), seq[4], None), seq[5]])
    mod = _module(bufs, [_mul(s, a, a), loop, _mul(u, s, v)])
    result = _plan(mod, loop=True)
    assert ORIGINS not in result.attrs
    tvm.ir.assert_structural_equal(result, _plan(mod, loop=True, split=False))


def _sync_calls(planned) -> list:
    with tvm.transform.PassContext(config={"tl.ascend_auto_sync": True}):
        synced = tilelang.transform.AscendSyncInsert(planned.attrs["target"], "M300")(
            tvm.IRModule({"main": planned})
        )["main"]
    body = synced.body
    while isinstance(body, tir.Allocate):
        body = body.body
    assert isinstance(body, tir.For)
    return [s.value for s in body.body if isinstance(s, tir.Evaluate)]


def _check_event(crossing: list, direction: str) -> None:
    events = [
        (c.op.name, int(c.args[1]))
        for c in crossing
        if c.op.name in ("tl.ascend_auto_set_flag", "tl.ascend_auto_wait_flag")
        and c.args[0].value == direction
    ]
    assert [kind for kind, _ in events] == ["tl.ascend_auto_set_flag", "tl.ascend_auto_wait_flag"]
    assert events[0][1] == events[1][1]


def test_synchronization_protects_dma_source_across_aliasing_back_edge() -> None:
    bufs, seq = _example()
    out = bufs[-1]
    gm = tir.decl_buffer((64,), "float32", name="output")
    dma = tir.Evaluate(
        tir.call_extern(
            "handle",
            "tl::ascend::copy_ub_to_gm<float, 64>",
            out.access_ptr("r"),
            gm.access_ptr("w"),
            64,
            1,
            64,
            64,
        )
    )
    mod = _module(bufs, [_serial([*seq, dma])])
    planned = _plan(mod, loop=True)
    assert ORIGINS in planned.attrs
    addr = planned.attrs["address_map"]
    assert int(addr[out.data]) == int(addr[bufs[3].data])
    calls = _sync_calls(planned)
    end = next(i for i, c in enumerate(calls) if tvm.ir.structural_equal(c, dma.value))
    overwrite = next(i for i, c in enumerate(calls) if tvm.ir.structural_equal(c, seq[1].value))
    crossing = (calls * 2)[end + 1 : len(calls) + overwrite]
    _check_event(crossing, "MTE3_V")


def _loads(hazard="") -> tvm.IRModule:
    gm = tir.decl_buffer((512,), "float16", name="input")
    half = tir.decl_buffer((64,), "float16", name="tile", scope="shared.ub")
    a, u, v, w, x, y = bufs = [_tile(c) for c in "auvwxy"]
    m, n = (8, 8) if hazard == "short_row" else (4, 16)
    layout = [m, n, m, n]

    def load(which):
        # Both accesses appear full to the old address planner. The second
        # copy has an independent GM offset and (in negative cases) a tail.
        issue = hazard if which else ""
        args = [
            f"tl::ascend::copy_gm_to_ub<half, {n}, {m}>",
            gm.access_ptr("r", offset=which * 128, extent=64),
            half.access_ptr("w"),
            32,
            m,
            n,
            tir.const(0, "float16"),
            m,
            n,
        ]
        if issue == "tail_m":
            args[4] = m - 1
        elif issue == "tail_n":
            args[5] = n - 1
        elif issue == "pitch":
            args[0] = "tl::ascend::copy_gm_to_ub<half, 32, 4>"
        elif issue == "dynamic":
            args[4] = tir.Var("rows", "int32")
        elif issue == "stride":
            args[3] = n - 1
        elif issue == "offset":
            args[2] = half.access_ptr("w", offset=16, extent=64)
        elif issue == "rw":
            args[2] = half.access_ptr("rw")
        elif issue == "partial_src":
            args[1] = gm.access_ptr("r", extent=32)
        elif issue == "src_mask":
            args[1] = gm.access_ptr("rw", extent=64)
        elif issue == "index_reads_ub":
            args[1] = gm.access_ptr("r", extent=64, offset=tir.Cast("int32", half[0]))
        elif issue == "shape":
            layout[:] = [2, 32, 2, 32]
        elif issue == "padded":
            layout[-1] -= 1
        elif issue == "rank1":
            args[0] = "tl::ascend::copy_gm_to_ub<half, 64>"
            args[4:] = [1, 64, args[6], 64]
        return tir.Evaluate(tir.call_extern("handle", *args))

    def cast(dst, count=64, mode="CAST_NONE"):
        return _op("cast", dst.access_ptr("w"), half.access_ptr("r"), tir.StringImm(mode), count)

    seq = [
        load(0),
        cast(a),
        _mul(u, a, a),
        _mul(v, a, u),
        _mul(w, u, v),
        load(1),
        cast(x),
        _mul(y, w, x),
    ]
    if hazard == "partial_cast":
        seq[-2] = cast(x, 32)
    elif hazard == "mode":
        seq[-2] = cast(x, mode="CAST_RINT")
    elif hazard == "first_read":
        bufs.append(_tile("incoming"))
        seq.insert(0, cast(bufs[-1]))
    elif hazard == "overwrite":
        seq.insert(
            1, _op("cast", half.access_ptr("w"), x.access_ptr("r"), tir.StringImm("CAST_RINT"), 64)
        )
    return _module(
        [half, *bufs],
        [_serial(seq)],
        gm=None if hazard == "unknown_gm" else gm,
        layout={half.data: layout},
    )


def test_dma_split_reuses_fp16_tile_and_preserves_body() -> None:
    mod = _loads()
    base = _plan(mod, loop=True)
    assert int(base.attrs["tl.ascend_ub_bytes"]) == 896
    after = _plan(mod, loop=True, dma=True)
    assert int(after.attrs["tl.ascend_ub_bytes"]) == 768
    assert dict(after.attrs[ORIGINS]) == {"tile_ubv1": "tile"}
    _check_undo(mod["main"], after)
    for opts in (dict(split=False, loop=True), dict(loop=False), dict(loop=True, sync=False)):
        tvm.ir.assert_structural_equal(_plan(mod, dma=True, **opts), _plan(mod, **opts))


@pytest.mark.parametrize(
    "hazard",
    [
        "tail_m",
        "tail_n",
        "pitch",
        "dynamic",
        "stride",
        "offset",
        "rw",
        "partial_src",
        "src_mask",
        "index_reads_ub",
        "shape",
        "padded",
        "rank1",
        "short_row",
        "partial_cast",
        "mode",
        "first_read",
        "overwrite",
        "unknown_gm",
    ],
)
def test_dma_split_falls_back_on_unproved_access(hazard: str) -> None:
    mod = _loads(hazard)
    tvm.ir.assert_structural_equal(_plan(mod, loop=True, dma=True), _plan(mod, loop=True))


def test_dma_split_orders_address_reuse_in_both_directions() -> None:
    planned = _plan(_loads(), loop=True, dma=True)
    addresses = {v.name: int(a) for v, a in planned.attrs["address_map"].items()}
    assert addresses["v"] == addresses["tile_ubv1"]
    assert addresses["x"] == addresses["tile"]
    calls = _sync_calls(planned)
    first, second = [i for i, call in enumerate(calls) if call.op.name == "tir.call_extern"]
    a, x = [i for i, call in enumerate(calls) if call.op.name == "tl.ascend_cast"]
    _, _, w, y = [i for i, call in enumerate(calls) if call.op.name == "tl.ascend_mul"]
    assert first < a < w < second < x < y
    for load, cast in ((first, a), (second, x)):
        _check_event(calls[load + 1 : cast], "MTE2_V")
    # w = u * v consumes the last bytes overwritten by the second DMA.
    # y = w * x reads the address overwritten at the start of the next trip.
    _check_event(calls[w + 1 : second], "V_MTE2")
    _check_event(calls[y + 1 :] + calls[:first], "V_MTE2")
