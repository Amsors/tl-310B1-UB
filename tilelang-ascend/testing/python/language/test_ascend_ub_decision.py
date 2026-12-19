"""Profitability, rollback and exact last-use coalescing on pre-planning TIR."""

import pytest

import tilelang
from tilelang import tvm
from tilelang.engine.ascend_ub import m300_ub_policy
from test_ascend_ub_split import _module, _mul, _op, _serial, _tile

tir = tvm.tir
POLICY = "tl.ascend_ub_rewrite_policy"
USE = "tl.ascend_ub_decision"
SPAN = "tl.ascend_ub_bytes"
MERGED = "tl.ascend_ub_merged"
REASON = "tl.ascend_ub_reason"
EXTRA = "tl.ascend_ub_extra_plans"
ALL = _op("pipe_barrier", "ALL")


def run(mod, policy="balanced", **flags):
    cfg = m300_ub_policy()
    if policy:
        cfg[POLICY] = policy
    else:
        del cfg[POLICY]
    with tvm.transform.PassContext(config={**cfg, **flags}):
        return tilelang.transform.AscendMemoryPlanning()(mod)["main"]


def equal_program(left, right):
    tvm.ir.assert_structural_equal(left.body, right.body)
    for name in ("address_map", "size_map"):

        def read(func, name=name):
            return sorted((var.name, int(x)) for var, x in func.attrs[name].items())

        assert read(left) == read(right)
    assert int(left.attrs[SPAN]) == int(right.attrs[SPAN])


def broadcasts(rows=16, width=64, trips=3, count=2, broken=False, **kw):
    n = rows * width
    x, dst, out = [_tile(name, n) for name in ("x", "dst", "out")]
    coeff = _tile("coeff", width)
    tmp = tir.decl_buffer((256,), "uint8", name="work", scope="shared.ub")
    bc = _op(
        "broadcast",
        "Broadcast<float, 2, 0, false>",
        dst.access_ptr("w"),
        coeff.access_ptr("r"),
        tmp.access_ptr("w"),
        2,
        rows,
        width,
        1,
        width,
    )
    product = _mul(out, x, dst, n)
    # Reuse the same Evaluate occurrence in multiple loops.
    seq = [_serial([bc, product], trips) for _ in range(count)]
    if broken:
        seq[-1] = _serial([bc, _mul(out, dst, x, n)], trips)
    layout = {b.data: [rows, width, rows, width] for b in (x, dst, out)}
    return _module([x, dst, out, coeff, tmp], seq, layout=layout, **kw)


@pytest.mark.parametrize("r,w", [(16, 64), (16, 96), (32, 128), (64, 128), (16, 256)])
def test_screened_fusion_matches_manual_axis(r, w):
    mod = broadcasts(r, w)
    base = run(mod, None)
    cap = run(mod, "capacity")
    opt = run(mod)
    manual = run(
        mod,
        None,
        **{"tl.ascend_ub_split_broadcast": True, "tl.ascend_ub_fuse_broadcast_mul": "axis0"},
    )
    equal_program(cap, base)
    equal_program(opt, manual)
    assert int(cap.attrs[EXTRA]) == 0
    assert opt.attrs[USE] == "axis0" and opt.attrs[REASON] == "screen"
    assert int(opt.attrs["tl.ascend_ub_fused_muls"]) == 2
    assert int(opt.attrs[SPAN]) < int(base.attrs[SPAN])
    assert int(opt.attrs["tl.ascend_ub_base_bytes"]) == int(base.attrs[SPAN])


@pytest.mark.parametrize(
    "kw",
    [
        dict(rows=8),
        dict(rows=72),
        dict(width=32),
        dict(width=80),
        dict(width=288),
        dict(trips=1),
        dict(count=1),
        dict(broken=True),
    ],
)
def test_screen_rejection_preserves_full_base(kw):
    mod = broadcasts(**kw)
    result = run(mod)
    equal_program(result, run(mod, None))
    assert result.attrs[USE] == "keep"
    assert result.attrs[REASON] == ("rollback" if kw.get("broken") else "fit")
    if not kw.get("broken"):
        assert int(result.attrs[EXTRA]) == 0


def test_reconsider_a_wide_tile_only_when_required():
    mod = broadcasts(8, 320)
    base = run(mod, None)
    manual = run(
        mod,
        None,
        **{
            "tl.ascend_ub_split_broadcast": True,
            "tl.ascend_ub_split_elementwise": True,
            "tl.ascend_ub_fuse_broadcast_mul": "both",
        },
    )
    budget = int(manual.attrs[SPAN])
    assert budget < int(base.attrs[SPAN])
    for policy in ("capacity", "balanced"):
        result = run(mod, policy, **{"tl.ascend_ub_budget": budget})
        assert result.attrs[REASON] == "pressure"
        equal_program(result, manual)
        with pytest.raises(tvm.error.TVMError, match="UB layout exceeds budget"):
            run(mod, policy, **{"tl.ascend_ub_budget": budget - 32})


def chain(fault="", **kw):
    a, b, s, c, d, e, f = bufs = [_tile(name) for name in "abscdef"]

    def unary(dst, src):
        return _op("exp", dst.access_ptr("w"), src.access_ptr("r"), 64)

    def scale(dst, src):
        return _op("muls", dst.access_ptr("w"), src.access_ptr("r"), tir.const(0.25, "float32"), 64)

    # a must survive to the end. The right source of the second Mul dies.
    seq = [
        _mul(s, a, b) if fault == "other_peak" else scale(s, b),
        ALL,
        scale(c, s),
        ALL,
        _mul(d, a, c),
        ALL,
        unary(e, d),
        ALL,
        _mul(f, a, e),
    ]
    if fault == "late":
        seq.append(scale(s, c))
    if fault == "mask":
        seq[4] = _mul(d, a, c, mask="rw")
    if fault == "first":
        seq.insert(0, unary(d, b))
    if fault == "partial":
        seq[4] = _mul(d, a, c, count=32)
    if fault == "fence":
        seq[3] = _op("pipe_barrier", "V")
    if fault == "scalar":
        seq[2] = _op("muls", c.access_ptr("w"), s.access_ptr("r"), b.access_ptr("r"), 64)
    if fault == "opaque":
        seq.append(tir.Evaluate(tir.call_extern("handle", "escape", e.access_ptr("r"))))
    if fault == "loop":
        seq = [_serial(seq)]
    if fault == "pad":
        kw["padded"] = c
    if fault == "fixed":
        kw["fixed"] = b
    return _module(bufs, seq, **kw)


def test_alias_chain_preserves_operand_order_and_body():
    mod = chain()
    result = run(mod, "coalesce")
    tvm.ir.assert_structural_equal(result.body, mod["main"].body)
    offsets = {v.name: int(i) for v, i in result.attrs["address_map"].items()}
    assert int(result.attrs[MERGED]) == 4
    assert len({offsets[v] for v in "scdef"}) == 1
    assert offsets["a"] != offsets["s"]


@pytest.mark.parametrize(
    "fault", ["late", "mask", "first", "partial", "fence", "scalar", "opaque", "loop", "pad"]
)
def test_incomplete_edges_are_not_coalesced(fault):
    result = run(chain(fault), "coalesce")
    offsets = {v.name: int(i) for v, i in result.attrs["address_map"].items()}
    left, right = ("s", "c") if fault == "scalar" else ("c", "d")
    assert offsets[left] != offsets[right]
    if fault in ("opaque", "loop"):
        assert not int(result.attrs[MERGED])


@pytest.mark.parametrize("kw", [dict(platform="A3"), dict(model="pto"), dict(fault="fixed")])
def test_platform_and_address_guards(kw):
    mod = chain(**kw)
    result = run(mod, "coalesce")
    assert USE not in result.attrs
    equal_program(run(mod, None), result)


def test_manual_mode_and_unknown_policy():
    mod = broadcasts()
    cfg = m300_ub_policy("capacity")
    cfg.clear()
    assert m300_ub_policy()[POLICY] == "balanced"
    assert USE not in run(mod, None).attrs
    with pytest.raises(ValueError):
        m300_ub_policy("guess")
    for budget in (0, True, 96.0, 128930, 196384):
        with pytest.raises(ValueError):
            m300_ub_policy(budget=budget)
    with pytest.raises(tvm.error.TVMError, match="Unknown tl.ascend_ub_rewrite_policy"):
        run(mod, "guess")
    for key in ("split_broadcast", "split_elementwise", "fuse_broadcast_mul"):
        with pytest.raises(tvm.error.TVMError, match="no manual"):
            run(mod, **{"tl.ascend_ub_" + key: "axis1" if key.startswith("fuse") else True})


def test_legal_merges_with_no_peak_reduction_are_not_committed():
    # The very first multiply needs three simultaneous rows, making
    # every possible subsequent merge irrelevant to the maximum.
    mod = chain("other_peak")
    result = run(mod, "coalesce")
    equal_program(result, run(mod, None))
    assert int(result.attrs[MERGED]) == 0
    assert int(result.attrs[EXTRA]) == 1


@pytest.mark.parametrize("field", ["tl.ascend_auto_sync", "tl.ascend_ub_strategy"])
def test_unsafe_configuration_does_not_activate_controller(field):
    flags = {field: "reuse" if field.endswith("strategy") else False}
    mod = broadcasts()
    result = run(mod, **flags)
    assert USE not in result.attrs
    equal_program(result, run(mod, None, **flags))
