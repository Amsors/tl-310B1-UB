"""Compare symbolic data flow in the original program and the planned UB slots."""

import random

import pytest
from tilelang import tvm
from test_ascend_ub_broadcast_fusion import DEFS, KILL, MULS, SPLIT, _case, _plan
from test_ascend_ub_split import _module, _mul, _op, _serial, _tile

tir = tvm.tir
POINT = "tl.ascend_ub_split_elementwise"


def _interpret(func, physical):
    """Expand small loops. Give every produced value a unique symbolic identity.

    In the source a Var owns one independent value. After planning a write
    replaces all covered 32-byte slots, including aliases with other names.
    Broadcasts build expressions. The fused primitive builds the same
    expression at use time, which exposes an invalid cross-iteration rewrite.
    """
    log, memory = [], {}
    if physical:
        sizes = func.attrs["size_map"]
        slots = {}
        for var, addr in func.attrs["address_map"].items():
            a, n = int(addr), int(sizes[var])
            assert a >= 0 and n > 0 and a % 32 == n % 32 == 0
            assert a + n <= int(func.attrs["tl.ascend_ub_bytes"])
            slots[var.name] = range(a, a + n, 32)

    def location(ptr):
        name = ptr.args[1].name
        assert int(ptr.args[2]) == 0
        return slots[name] if physical else (name,)

    def get(ptr):
        values = {memory[key] for key in location(ptr)}
        assert len(values) == 1, ("partial clobber", ptr, values)
        (value,) = values
        return value

    def put(ptr, value):
        for key in location(ptr):
            memory[key] = value

    def record(ptr, op, *values):
        log.append((op, *values))
        put(ptr, ("value", len(log)))

    def execute(stmt):
        if isinstance(stmt, tir.Allocate):
            execute(stmt.body)
        elif isinstance(stmt, tir.SeqStmt):
            for child in stmt.seq:
                execute(child)
        elif isinstance(stmt, tir.For):
            for _ in range(int(stmt.extent)):
                execute(stmt.body)
        else:
            assert isinstance(stmt, tir.Evaluate)
            if isinstance(stmt.value, tir.IntImm):
                assert int(stmt.value) == 0
                return
            call = stmt.value
            op, a = call.op.name.removeprefix("tl.ascend_"), call.args
            if op == "fill":
                record(a[1], op, float(a[2]))
            elif op == "broadcast":
                axis = int(a[0].value.split(", ")[2])
                put(a[1], ("expand", axis, get(a[2])))
                put(a[3], ("scratch",))
            elif op == "mul":
                record(a[0], op, get(a[1]), get(a[2]))
            elif op == "m300_broadcast_mul":
                record(a[0], "mul", get(a[1]), ("expand", int(a[3]), get(a[2])))
            else:
                assert op == "abs"
                record(a[0], op, get(a[1]))

    execute(func.body)
    return log


def _program(axis, pattern, seed):
    rng = random.Random(3104 + seed * 16 + 2 * pattern + axis)
    buffers, broadcast, mul = _case(axis)
    x, expanded, out, coeff, work = buffers
    matrices = [x, expanded, out]

    def fill(buf):
        return _op(
            "fill",
            "Fill<float>",
            buf.access_ptr("w"),
            tir.const(rng.uniform(-1, 1), "float32"),
            int(buf.shape[0]),
        )

    def loop(*stmts):
        return _serial(list(stmts), rng.randint(2, 5))

    initial = [fill(x), fill(out), fill(coeff)]
    rng.shuffle(initial)
    inplace = _mul(out, out, expanded, 512)
    product = rng.choice([mul, inplace])
    if pattern == 0:
        body = [loop(fill(coeff), broadcast, product), loop(broadcast, product)]
    elif pattern == 1:
        body = [broadcast, loop(mul, inplace), loop(inplace, inplace)]
    elif pattern == 2:
        # Source overwritten behind the consumer on the loop backedge.
        body = [broadcast, loop(product, fill(coeff))]
    elif pattern == 3:
        # The expanded value itself is loop carried.
        body = [broadcast, loop(product, fill(coeff), broadcast), inplace]
    elif pattern == 4:
        body = [broadcast, _mul(out, expanded, x, 512)]
    elif pattern == 5:
        body = [
            loop(broadcast, product, _op("abs", x.access_ptr("w"), expanded.access_ptr("r"), 512))
        ]
    elif pattern == 6:
        body = [broadcast, mul, fill(x), fill(coeff), broadcast, mul]
    else:
        # The second consumer is intentionally ineligible. Removing the
        # first expansion must retain their common byte workspace.
        other = _tile("other", 512)
        buffers.append(other)
        matrices.append(other)
        args = list(broadcast.value.args)
        args[1] = other.access_ptr("w")
        second = _op("broadcast", *args)
        body = [loop(broadcast, product, second, _mul(x, other, out, 512))]
    rng.shuffle(buffers)
    layout = {b.data: [8, 64, 8, 64] for b in matrices}
    return _module(buffers, initial + body, layout=layout), work


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("pattern", range(8))
def test_expanded_loop_reads_match_physical_slots(axis, pattern):
    flags = {SPLIT: True, KILL: True, POINT: True}
    for seed in range(8):
        mod, work = _program(axis, pattern, seed)
        expected = _interpret(mod["main"], False)
        split = _plan(mod, "", **flags)
        fused = _plan(mod, "both", **flags)
        assert _interpret(split, True) == expected, (axis, pattern, seed)
        assert _interpret(fused, True) == expected, (axis, pattern, seed)
        assert int(fused.attrs["tl.ascend_ub_bytes"]) <= int(split.attrs["tl.ascend_ub_bytes"])
        if pattern in (0, 1, 6, 7):
            assert int(fused.attrs[DEFS]) > 0 and int(fused.attrs[MULS]) > 0
            assert (work.data in fused.attrs["address_map"]) == (pattern == 7)
        else:
            assert MULS not in fused.attrs


def test_slot_interpreter_detects_partial_overwrite():
    buffers, broadcast, mul = _case(0)
    x, _, _, coeff, _ = buffers
    seq = [
        _op("fill", "Fill<float>", x.access_ptr("w"), tir.const(2.0), 512),
        _op("fill", "Fill<float>", coeff.access_ptr("w"), tir.const(3.0), 64),
        broadcast,
        mul,
    ]
    mod = _module(buffers, seq, layout={b.data: [8, 64, 8, 64] for b in buffers[:3]})
    after = _plan(mod)
    assert _interpret(after, True) == _interpret(mod["main"], False)
    wrong = dict(after.attrs["address_map"])
    wrong[coeff.data] = wrong[x.data]
    with pytest.raises(AssertionError, match="partial clobber"):
        _interpret(after.with_attr("address_map", wrong), True)
