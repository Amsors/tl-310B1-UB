"""Pass-only UB layout tests. No device code or NPU is required."""

import pytest

import tilelang
import tilelang.language as T
from tilelang import tvm
from tilelang.transform.pass_config import process_default_pass_config

tir = tvm.tir


def _tiles(*sizes):
    return [
        tir.decl_buffer((n,), "uint8", name=f"tile{i}", scope="shared.ub")
        for i, n in enumerate(sizes)
    ]


def _access(*tiles):
    return tir.Evaluate(tir.call_extern("handle", "touch", *(b.access_ptr("rw") for b in tiles)))


def _barrier(pipe="ALL"):
    return tir.Evaluate(T.pipe_barrier(pipe))


def _plan(
    tiles, statements, strategy="compact", *, sync=False, fixed=None, platform="M300",
    path_steps=0, budget=0, loop_reuse=False
):
    body = tir.SeqStmt(statements) if len(statements) != 1 else statements[0]
    for buf in reversed(tiles):
        body = tir.Allocate(buf.data, buf.dtype, buf.shape, tir.const(True, "bool"), body)
    func = tir.PrimFunc([], body).with_attr("npu_platform", platform)
    if fixed:
        func = func.with_attr("address_map", {tiles[i].data: off for i, off in fixed.items()})
    config = {"tl.ascend_ub_strategy": strategy, "tl.ascend_auto_sync": sync}
    if path_steps:
        config["tl.ascend_ub_path_steps"] = path_steps
    if budget:
        config["tl.ascend_ub_budget"] = budget
    if loop_reuse:
        config["tl.ascend_ub_loop_reuse"] = True
    with tvm.transform.PassContext(config=config):
        mod = tilelang.transform.AscendMemoryPlanning()(tvm.IRModule({"main": func}))
    attrs = mod["main"].attrs
    if path_steps:
        assert 0 <= int(attrs["tl.ascend_ub_path_iterations"]) <= path_steps
    offsets = [int(attrs["address_map"][buf.data]) for buf in tiles]
    return offsets, int(attrs["tl.ascend_ub_bytes"]), int(attrs["tl.ascend_ub_live_bytes"])


@pytest.mark.parametrize("strategy", ["reuse", "compact"])
def test_sync_boundaries(strategy):
    a, b = _tiles(71, 96)
    tiles = [a, b]
    first, last = _access(a), _access(b)
    assert _plan(tiles, [first, last], strategy) == ([0, 96], 192, 192)
    assert _plan(tiles, [first, _barrier("V"), last], strategy)[1] == 192
    assert _plan(tiles, [first, _barrier(), last], strategy) == ([0, 0], 96, 96)
    assert _plan(tiles, [first, last], strategy, sync=True) == ([0, 0], 96, 96)
    assert _plan(tiles, [first, _access(a, b), last], strategy, sync=True)[1] == 192


def test_conditional_or_loop_barrier_cannot_release_a_tile():
    a, b = _tiles(64, 64)
    optional = tir.IfThenElse(tir.const(True, "bool"), _barrier(), None)
    loop = tir.For(tir.Var("i", "int32"), 0, 0, tir.ForKind.SERIAL, _barrier())
    for region in (optional, loop):
        assert _plan([a, b], [_access(a), region, _access(b)])[1] == 128
    body = tir.SeqStmt([_access(a), _barrier(), _access(b)])
    loop = tir.For(tir.Var("j", "int32"), 0, 3, tir.ForKind.SERIAL, body)
    assert _plan([a, b], [_access(a), loop], sync=True)[1] == 128


def test_legacy_auto_ties_follow_declarations_even_after_serialization():
    # One first use, more ties than the insertion-sort threshold. Hash-table
    # order and an unstable second sort both used to change these offsets.
    tiles = _tiles(*([32] * 24))
    body = _access(*reversed(tiles))
    for buf in reversed(tiles):
        body = tir.Allocate(buf.data, buf.dtype, buf.shape, tir.const(True, "bool"), body)
    func = tir.PrimFunc([], body).with_attr("npu_platform", "M300")
    source = tvm.ir.save_json(tvm.IRModule({"main": func}))
    config = {"tl.ascend_ub_strategy": "", "tl.ascend_memory_planning": True}
    with tvm.transform.PassContext(config=config):
        for _ in range(4):
            module = tvm.ir.load_json(source)
            result = tilelang.transform.AscendMemoryPlanning()(module)
            addresses = result["main"].attrs["address_map"]
            assert {v.name: int(off) for v, off in addresses.items()} == {
                f"tile{i}": i * 32 for i in range(len(tiles))
            }


@pytest.mark.parametrize("size,expected", [
    (8192, [0, 98304, 163840]),
    (110592, [65536, 0, 65536]),
    (131072, None),
])
def test_auto_retries_smaller_tied_buffer_first_only_after_overflow(size, expected):
    # The first allocation dies at statement 0. Releasing it at the top of
    # the arena lets the third allocation span the hole and remaining tail.
    a, b, c = tiles = _tiles(98304, 65536, size)
    body = tir.SeqStmt([_access(a, b), _access(b, c)])
    for buf in reversed(tiles):
        body = tir.Allocate(buf.data, buf.dtype, buf.shape, tir.const(True, "bool"), body)
    func = tir.PrimFunc([], body).with_attr("npu_platform", "M300")
    config = {"tl.ascend_ub_strategy": "", "tl.ascend_memory_planning": True}
    with tvm.transform.PassContext(config=config):
        module = tvm.IRModule({"main": func})
        allocate = tilelang.transform.AscendMemoryPlanning()
        if expected is None:
            with pytest.raises(tvm.error.TVMError, match="Memory allocation failed"):
                allocate(module)
        else:
            addresses = allocate(module)["main"].attrs["address_map"]
            assert [int(addresses[buf.data]) for buf in tiles] == expected


def test_pointer_alias_keeps_a_tile_alive_across_barrier():
    a, b = _tiles(64, 64)
    alias = tir.Var("view", "handle")
    use = tir.Evaluate(tir.call_extern("handle", "read_alias", alias))
    body = tir.LetStmt(alias, a.access_ptr("r"), tir.SeqStmt([_barrier(), _access(b), use]))
    assert _plan([a, b], [_access(a), body], sync=True)[1] == 128


def test_reuse_requires_an_unconditional_dense_first_write_on_each_iteration():
    a, b, x, y = tiles = [
        tir.decl_buffer((64,), "float32", name=name, scope="shared.ub")
        for name in ("a", "b", "x", "y")
    ]

    def mul(dst, lhs=a, count=64):
        return tir.Evaluate(tir.call_intrin(
            "handle", tvm.ir.Op.get("tl.ascend_mul"),
            dst.access_ptr("w"), lhs.access_ptr("r"), b.access_ptr("r"), count,
        ))

    def run(body, *, trip=4, sync=True, enabled=True, platform="M300", prefix=(), suffix=()):
        loop = tir.For(tir.Var("i", "int32"), 0, trip, tir.ForKind.SERIAL, tir.SeqStmt(body))
        return _plan(tiles, [*prefix, loop, *suffix], sync=sync, loop_reuse=enabled,
                     platform=platform)

    seq = [mul(x), _access(x), mul(y), _access(y)]
    offsets, peak, bound = run(seq)
    assert offsets[2] == offsets[3] and peak == bound == 768
    for kwargs in (dict(trip=0), dict(trip=tir.Var("n", "int32")), dict(enabled=False),
                   dict(sync=False), dict(platform="A3"), dict(suffix=[_access(x)])):
        assert run(seq, **kwargs)[1] == 1024
    for body in (
        [_access(y), *seq],
        [*seq[:2], mul(y, y), _access(y)],
        [mul(x, count=32), *seq[1:]],
        [*seq[:2], tir.IfThenElse(tir.const(True, "bool"), mul(y), None), _access(y)],
    ):
        assert run(body)[1] == 1024


def test_ub_free_function_has_explicit_zero_span():
    a = tir.decl_buffer((32,), "float32", name="l1", scope="shared.l1")
    assert _plan([a], [_access(a), _barrier()]) == ([0], 0, 0)


@pytest.mark.parametrize("op", ["tl.ascend_tail_compare", "tl.ascend_tail_compare_scalar"])
def test_tail_compare_reserves_largest_padded_row_count(op):
    mask, other = _tiles(8, 8)

    def compare(rows):
        args = [mask.access_ptr("w"), other.access_ptr("r"), 0, 0, 0, 0, rows, 0, 0]
        return tir.Evaluate(tir.call_intrin("handle", tvm.ir.Op.get(op), *args))

    assert _plan([mask, other], [compare(8), compare(4)])[1:] == (288, 288)


@pytest.mark.parametrize("with_tmp", [False, True])
def test_tail_broadcast_reserves_physical_source_rows(with_tmp):
    dst, src = _tiles(128, 8)
    args = [dst.access_ptr("w"), 0, src.access_ptr("r")]
    if with_tmp:
        args.append(dst.access_ptr("rw"))
    args.extend([0, 8, 16, 8, 1, 0, 0, 0, 0])
    op = tir.Evaluate(tir.call_intrin("handle", tvm.ir.Op.get("tl.ascend_tail_broadcast"), *args))
    assert _plan([dst, src], [op, _access(dst)])[1:] == (384, 384)


def test_fixed_addresses_are_reserved_before_first_use():
    a, b, c = _tiles(128, 64, 64)
    statements = [_access(a), _access(a, b), _access(c)]
    offsets, peak, bound = _plan([a, b, c], statements, sync=True, fixed={1: 64})
    assert offsets == [128, 64, 0]
    assert (peak, bound) == (256, 192)
    for fixed in ({1: 7}, {1: -32}, {1: 196352}, {0: 0, 1: 64}):
        with pytest.raises(tvm.error.TVMError, match="fixed UB"):
            _plan([a, b, c], statements, fixed=fixed)


def test_compact_recovers_a_fragmented_layout():
    unit = 32768
    a, b, c, d = _tiles(unit, unit, unit, 3 * unit)
    touches = [_access(t) for t in (a, b, c, b, d, a, c, d)]
    with pytest.raises(tvm.error.TVMError, match="UB layout exceeds budget: 196608"):
        _plan([a, b, c, d], touches, "reuse", sync=True)
    offsets, peak, bound = _plan([a, b, c, d], touches, sync=True)
    assert offsets == [3 * unit, 0, 4 * unit, 0]
    assert peak == bound == 5 * unit


def test_oversized_live_set_is_rejected():
    a, b = _tiles(98304, 98304)
    with pytest.raises(tvm.error.TVMError, match="lower bound 196608"):
        _plan([a, b], [_access(a), _access(b)])


def test_optional_ub_budget_participates_in_placement():
    # Without the cap none of the three ordinary greedy orders overflows.
    a, b, c, d = tiles = _tiles(160, 160, 96, 128)
    seq = [_access(t) for t in (d, a, a, c, d, b, b, c)]
    assert _plan(tiles, seq, sync=True)[1:] == (384, 288)
    assert _plan(tiles, seq, sync=True, budget=288)[1:] == (288, 288)
    with pytest.raises(tvm.error.TVMError, match="lower bound 288, limit 256"):
        _plan(tiles, seq, "search", sync=True, budget=256)
    with pytest.raises(tvm.error.TVMError, match="Invalid fixed UB address"):
        _plan(tiles, seq, sync=True, budget=288, fixed={0: 160})


def test_invalid_ub_budget_is_never_ignored():
    a, b = tiles = _tiles(32, 64)
    for strategy, budget in (("", 96), ("search", -32), ("compact", 97), ("inplace", 196384)):
        with pytest.raises(tvm.error.TVMError, match="tl.ascend_ub_budget"):
            _plan(tiles, [_access(a), _access(b)], strategy, budget=budget)


@pytest.mark.parametrize("strategy", ["reuse", "compact", "search", "inplace"])
@pytest.mark.parametrize("sync", [True, False])
def test_reinterpret_views_keep_their_backing_storage_live(strategy, sync):
    src, view, view2, temp, later = tiles = _tiles(256, 256, 256, 256, 256)
    seq = [
        _access(src),
        tir.Evaluate(T.reinterpretcast(view, src, "uint8_t")),
        tir.Evaluate(T.reinterpretcast(view2, view, "uint8_t")),
        _access(temp), _access(view2), _access(later),
    ]
    if not sync:
        seq = [s for op in seq for s in (op, _barrier())]
    offsets, peak, live = _plan(tiles, seq, strategy, sync=sync)
    assert offsets[0] == offsets[1] == offsets[2] != offsets[3]
    assert peak == live == 512
    with pytest.raises(tvm.error.TVMError, match="lower bound 512"):
        _plan(tiles, seq, strategy, sync=sync, budget=480)


@pytest.mark.parametrize("sizes", [(128, 256), (16, 17)])
def test_reinterpret_checks_view_bounds_and_ownership(sizes):
    src, dst = tiles = _tiles(*sizes)
    cast = tir.Evaluate(T.reinterpretcast(dst, src, "uint8_t"))
    with pytest.raises(tvm.error.TVMError, match="view exceeds"):
        _plan(tiles, [cast, _access(dst)])
    with pytest.raises(tvm.error.TVMError, match="fresh view"):
        _plan(tiles, [_access(dst), cast])


def test_reinterpret_repeated_bindings_must_alias_the_same_allocation():
    src, dst, temp = tiles = _tiles(256, 256, 256)
    cast = tir.Evaluate(T.reinterpretcast(dst, src, "uint8_t"))
    other = tir.Evaluate(T.reinterpretcast(dst, temp, "uint8_t"))
    seq = [cast, _access(temp), cast, _access(dst)]
    offsets, peak, live = _plan(tiles, seq, sync=True)
    assert offsets[0] == offsets[1] != offsets[2] and peak == live == 512
    with pytest.raises(tvm.error.TVMError, match="fresh view"):
        _plan(tiles, [cast, other])
    with pytest.raises(tvm.error.TVMError, match="fresh view"):
        _plan(tiles, seq, fixed={1: 0})


def test_interference_order_beats_both_start_and_size_order():
    # In 32-byte units, start order needs 10 and size order needs 9.
    # C conflicts with all other tiles. Placing it first leaves a single gap.
    a, b, c, d = tiles = _tiles(128, 96, 96, 64)
    statements = [_access(t) for t in (a, c, a, d, b, b, d, c)]
    assert _plan(tiles, statements, "reuse", sync=True)[1] == 320
    assert _plan(tiles, statements, sync=True)[1:] == (256, 256)


def test_overflow_retry_defers_one_tile():
    # All three greedy orders need 12 units. Deferring D lets C start at
    # offset zero and D fit directly above A.
    unit = 20480
    a, b, c, d = tiles = _tiles(5 * unit, 5 * unit, 3 * unit, 4 * unit)
    statements = [_access(t) for t in (d, a, a, c, d, b, b, c)]
    assert _plan(tiles, statements, sync=True)[1:] == (9 * unit, 9 * unit)


@pytest.mark.parametrize("extra", [0, 24])
def test_search_can_place_a_tight_layout_rejected_by_compact(extra):
    unit = 10304
    # A disjoint suffix takes us past 32 tiles without changing the live peak.
    # The larger case still benefits from a small repair budget.
    tiles = _tiles(*(unit * n for n in (6, 5, 1, 2, 1, 7, 5, 7, 5)), *([32] * extra))
    order = (8, 2, 1, 0, 2, 4, 0, 1, 5, 6, 8, 4, 7, 7, 5, 6, 3, 3)
    statements = [_access(tiles[i]) for i in order]
    statements.extend(_access(tile) for tile in tiles[9:])
    with pytest.raises(tvm.error.TVMError, match="UB layout exceeds budget"):
        _plan(tiles, statements, "compact", sync=True)
    assert _plan(tiles, statements, "search", sync=True)[1:] == (19 * unit, 19 * unit)


def test_search_recovers_a_tight_eleven_tile_layout():
    # Regression for seed 1618033, sample 2423. Unordered backtracking
    # exhausted the state budget before placing the 11 buffers.
    unit = 4352
    tiles = _tiles(*(unit * n for n in (7, 1, 15, 1, 12, 2, 8, 8, 12, 12, 14)))
    order = (4, 2, 9, 4, 2, 5, 7, 6, 10, 9, 0, 3, 6, 1, 8, 7, 5, 10, 8, 1, 3, 0)
    statements = [_access(tiles[i]) for i in order]
    assert _plan(tiles, statements, "search", sync=True)[1:] == (45 * unit, 45 * unit)


def test_search_restarts_in_last_use_order():
    # Sample 363 of the 13-24 tile stress run, seed 141421. Repair from
    # interference order stalls, but last-use order reaches the lower bound.
    weights = (16, 15, 2, 11, 10, 4, 9, 8, 9, 14, 9, 2, 1, 14, 12, 14, 7, 14, 7, 13, 14, 7)
    first = (2, 7, 1, 8, 4, 1, 2, 16, 15, 6, 5, 21, 12, 13, 0, 17, 18, 17, 7, 19, 6, 11)
    second = (9, 13, 15, 10, 3, 11, 14, 3, 5, 8, 21, 20, 10, 16, 19, 0, 12, 4, 9, 18, 20, 14)
    tiles = _tiles(*(1632 * n for n in weights))
    statements = [_access(tiles[i]) for i in first + second]
    assert _plan(tiles, statements, "search", sync=True)[1:] == (195840, 195840)


def test_optional_path_search_recovers_a_tight_layout():
    # Seed 173205, sample 2671. The ordinary two repair orders both fail.
    weights = (10, 6, 13, 5, 1, 2, 7, 7, 7, 3, 3, 10, 11, 8, 5, 14, 14, 3)
    first = (12, 11, 15, 2, 5, 1, 7, 11, 12, 8, 15, 4, 17, 3, 8, 14, 10, 1)
    second = (4, 13, 0, 6, 0, 9, 3, 5, 16, 13, 6, 9, 10, 2, 17, 14, 16, 7)
    tiles = _tiles(*(3104 * n for n in weights))
    statements = [_access(tiles[i]) for i in first + second]
    for cap in (0, 117):
        with pytest.raises(tvm.error.TVMError, match="UB layout exceeds budget"):
            _plan(tiles, statements, "search", sync=True, path_steps=cap)
    layout = _plan(tiles, statements, "search", sync=True, path_steps=118)
    assert layout[1:] == (195552, 195552)
    assert layout == _plan(tiles, statements, "search", sync=True, path_steps=4096)

    # Appending a disjoint suffix preserves the hard subproblem. The optional
    # fallback must not silently ignore a pinned address or truncate a bit mask.
    for extra, fixed in ((1, {18: 196320}), (47, None)):
        tiles = _tiles(*(3104 * n for n in weights), *([32] * extra))
        statements = [_access(tiles[i]) for i in first + second]
        statements.extend(_access(tile) for tile in tiles[len(weights) :])
        with pytest.raises(tvm.error.TVMError, match="UB layout exceeds budget"):
            _plan(tiles, statements, "search", sync=True, fixed=fixed, path_steps=4096)


def test_path_search_requires_valid_budget_and_strategy():
    a, b = tiles = _tiles(32, 64)
    statements = [_access(a), _access(b)]
    for strategy, steps in (("compact", 10), ("search", -1), ("search", 262145)):
        with pytest.raises(tvm.error.TVMError, match="tl.ascend_ub_path_steps"):
            _plan(tiles, statements, strategy, path_steps=steps)
    assert _plan(tiles, statements, "search", path_steps=262144)[1:] == (96, 96)


def test_inplace_chain_extends_the_first_tile_to_the_last_user():
    a, b, c, d, e = tiles = [
        tir.decl_buffer((64,), "float32", name=name, scope="shared.ub") for name in "abcde"
    ]

    def add(dst, src):
        args = [dst.access_ptr("w"), src.access_ptr("r"), b.access_ptr("r"), 64]
        return tir.Evaluate(tir.call_intrin("handle", tvm.ir.Op.get("tl.ascend_add"), *args))

    statements = [_access(a, b), add(c, a), add(d, c), _access(e), _access(d, e)]
    offsets, peak, bound = _plan(tiles, statements, "inplace", sync=True)
    assert peak == bound == 512
    assert offsets[0] == offsets[2] == offsets[3] != offsets[4]
    offsets, _, _ = _plan(tiles, [*statements, _access(a)], "inplace", sync=True)
    assert offsets[0] != offsets[2] == offsets[3]


@pytest.mark.parametrize("op", ["tl.ascend_add", "tl.ascend_div"])
def test_inplace_requires_a_full_last_read_and_first_write(op):
    a, b, out = tiles = [
        tir.decl_buffer((64,), "float32", name=name, scope="shared.ub")
        for name in ("a", "b", "out")
    ]

    def operation(count=64, rhs=b):
        return tir.Evaluate(
            tir.call_intrin(
                "handle",
                tvm.ir.Op.get(op),
                out.access_ptr("w"),
                a.access_ptr("r"),
                rhs.access_ptr("r"),
                count,
            )
        )

    def coalesced(statements, **options):
        offsets, _, _ = _plan(tiles, statements, "inplace", **options)
        return offsets[0] == offsets[2]

    prefix = [_access(a, b), _barrier()]
    valid = [*prefix, operation(), _access(out)]
    assert coalesced(valid)
    assert coalesced([_access(a, b), operation(), _access(out)], sync=True)
    assert not coalesced(valid, platform="A3")
    assert not coalesced(valid, fixed={0: 0})
    assert not coalesced([_access(a, b), operation(), _access(out)])
    assert not coalesced([*prefix, operation(32), _access(out)])
    assert not coalesced([*prefix, operation(rhs=a), _access(out)])
    assert not coalesced([*prefix, _access(out), operation()])
    assert not coalesced([*valid, _access(a)])
    assert not coalesced([*prefix, tir.IfThenElse(tir.const(True, "bool"), operation(), None)])


def test_strategy_config(monkeypatch):
    from tilelang.transform import pass_config

    monkeypatch.setattr(pass_config, "_UB_STRATEGY", "compact")
    key = "tl.ascend_ub_strategy"
    assert process_default_pass_config("auto", None)[key] == "compact"
    assert process_default_pass_config("ascendc", {key: ""})[key] == ""
    assert key not in process_default_pass_config("pto", None)
    a, b = _tiles(32, 32)
    with pytest.raises(tvm.error.TVMError, match="Unknown tl.ascend_ub_strategy"):
        _plan([a, b], [_access(a), _access(b)], "unknown")
