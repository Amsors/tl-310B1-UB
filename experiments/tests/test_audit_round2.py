"""Offline checks on evidence pairing, identical JIT copies and incomplete measurements."""

import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audit_round2 import (  # noqa: E402
    check_buffers,
    check_replication,
    check_variant,
    reduction_pairs,
    selection,
    timing,
)
from inspect_ub import SourceAudit, compare_kernels, inspect_kernel  # noqa: E402


def source(offset):
    return inspect_kernel(
        f"pipe.InitBuffer(ascend_ub, {offset + 32});\n"
        f"auto tile = ascend_ub.GetWithOffset<float>(8, {offset});\n"
    )


def test_compare_jit_entries_counts_identical_copies_once_per_cache_entry():
    before = {"A": source(32), "B": source(32)}
    after = {"C": source(0), "D": source(0)}
    assert compare_kernels(before, after) == dict(
        matched=2, unmatched_before=0, unmatched_after=0, smaller=2, equal=0, larger=0
    )
    assert compare_kernels(before, {"C": source(0)})["unmatched_before"] == 1


def test_compare_jit_entries_does_not_guess_between_layouts():
    with pytest.raises(ValueError, match="Ambiguous pairing"):
        compare_kernels({"A": source(32), "B": source(0)}, {"C": source(0)})


def test_verify_offline_rejects_bad_offsets():
    invalid = {"peak": 64, "buffers": {"A": [3, 32], "B": [32, 32]}}
    with pytest.raises(AssertionError):
        check_buffers(invalid)


def test_export_dense_sources_and_reject_inconsistent_offsets_and_digests(tmp_path):
    src = (
        "pipe.InitBuffer(ascend_ub, 64);\n" "auto tile = ascend_ub.GetWithOffset<int8_t>(33, 0);\n"
    )
    row = inspect_kernel(src)
    assert row["peak"] == 64
    cache = tmp_path / "jit-quant" / "entry"
    cache.mkdir(parents=True)
    (cache / "kernel.cu").write_text(src)
    output = tmp_path / "generated"
    SourceAudit(output, tmp_path).check(row)
    offline = SourceAudit(output)
    offline.check(row)
    tile = dict(kind="tile", source_sha256=row["source_sha256"], peak=64)
    offline.check(tile)
    with pytest.raises(ValueError, match="tile peak"):
        offline.check(dict(tile, peak=32))
    with pytest.raises(ValueError, match="buffers"):
        offline.check(dict(row, buffers={"tile": [32, 32]}))
    with pytest.raises(ValueError, match="No matching"):
        SourceAudit(output, cache).check(row)
    (output / (row["source_sha256"] + ".cu")).write_text(src + "\n")
    with pytest.raises(ValueError, match="digest mismatch"):
        SourceAudit(output).check(row)


def test_validation_and_timing_must_use_the_same_kernel_for_a_fixed_variant():
    fixed = dict(
        source(0),
        factory="gelu",
        selected=[512, 256],
        policy="compact",
        compiled_as="compact",
        budget=5120,
        live=32,
    )
    shared = {}
    check_variant(fixed, "bert", {}, shared)
    with pytest.raises(AssertionError):
        check_variant(dict(fixed, source_sha256="c" * 64), "bert", {}, shared)
    with pytest.raises(AssertionError):
        check_variant(dict(fixed, compiled_as="inplace"), "bert", {}, shared)
    with pytest.raises(AssertionError):
        check_variant(dict(fixed, normalized_sha256="a" * 64, budget=3072), "bert", {}, shared)
    check_variant(dict(fixed, budget=3072), "bert", {}, shared)


def test_reduction_pair_checks_both_outputs_and_the_fixed_width_control():
    fixed = dict(
        changed=0,
        max_sum_error=0,
        max_int_error=0,
        max_scale_error=0,
        max_midpoint_distance=0,
        sha256="a" * 64,
    )
    wide = dict(fixed, changed=1, max_int_error=1, sha256="b" * 64)
    row = dict(
        seed=0,
        fixed=fixed,
        wide=wide,
        changed=1,
        max_int_error=1,
        changed_scales=0,
        max_scale_error=0,
    )
    result = reduction_pairs([row], 16, 1792, 1, False)
    assert result["elements"] == 16 * 1792 and result["changed"] == 1
    with pytest.raises(AssertionError):
        reduction_pairs([row], 16, 1792, 1, True)
    with pytest.raises(AssertionError):
        reduction_pairs([dict(row, changed=2)], 16, 1792, 1, False)
    with pytest.raises(AssertionError):
        reduction_pairs([row, row], 16, 1792, 2, False)


def example_times():
    for i in range(3):
        for case, a, b in [("a", 30, 15), ("b", 10, 25)]:
            for policy, ms in [("x", a), ("y", b)]:
                yield dict(
                    kind="warmup" if i == 0 else "request",
                    case=case,
                    policy=policy,
                    repeat=i,
                    ms=ms if i else 100,
                )


def test_timings_paired_per_repeat_and_by_sum():
    result = timing(list(example_times()), ["x", "y"], ["a", "b"], 2, 1)
    assert result["a"]["y"]["delta_pct"] == -50
    assert result["b"]["y"]["delta_pct"] == 150
    assert result["_suite"]["y"] == dict(median_ms=40, delta_pct=0, interval_pct=[0, 0])


@pytest.mark.parametrize("index", [0, -1])
def test_timings_reject_duplicate_or_missing_sample(index):
    rows = list(example_times())
    with pytest.raises(AssertionError):
        timing(rows + [rows[index]], ["x", "y"], ["a", "b"], 2, 1)
    rows.pop(index)
    with pytest.raises(AssertionError):
        timing(rows, ["x", "y"], ["a", "b"], 2, 1)


@pytest.mark.parametrize(
    "bad", [{"attempts": [1]}, {"ns": [1]}, {"sources": ["b" * 64]}, {"ns": [-2], "ms": -2e-6}]
)
def test_selection_rejects_inconsistent_program_replay(bad):
    digest = "a" * 64
    task = dict(op="global_mean", budget=256, source_sha256=digest, rejected=[[[128], 512, 512]])
    groups = {"kernel": [task]}
    meta = dict(kind="run", warmups=0, repeats=1, groups=groups)
    common = dict(kind="request", case="kernel", repeat=1, sources=[digest])
    known = dict(common, policy="known", attempts=[1], ns=[1000000], ms=1.0)
    ordered = dict(common, policy="ordered", attempts=[2], ns=[3000000], ms=3.0)
    screened = dict(common, policy="screened", attempts=[1], ns=[2000000], ms=2.0)
    rows = [meta, known, ordered, screened, dict(kind="end")]
    result = selection(rows, groups)
    assert result["plans"]["kernel"] == dict(kernels=1, rejected=1, skipped=1, added_ms=2.0)
    assert result["timings"]["kernel"]["screened"]["delta_pct"] == pytest.approx(-100 / 3)
    ordered.update(bad)
    with pytest.raises(AssertionError):
        selection(rows, groups)


def test_screening_counts_one_tile_with_the_actual_channel_and_spatial_slices():
    from bench_selection import operand_bytes

    assert operand_bytes("batch_norm", [512, "relu", 8]) == 16384
    assert operand_bytes("batch_norm", [512, "relu", 1, 64]) == 256
    assert operand_bytes("patches", [7, 512, 3, 1]) == 9216
    assert operand_bytes("patches", [7, 512, 3, 1, 1]) == 1024
    assert operand_bytes("global_mean", []) == 2048
    assert operand_bytes("vocab_select", [151936, 1, 396]) == 12672
    assert operand_bytes("zero_delta_cache", [18, 16, 128, 8]) == 8192
    assert operand_bytes("delta_recurrence_block", [16, 128, 8, True, 8]) == 4096
    assert operand_bytes("delta_recurrence", [16, 128, 8]) == 4096
    assert operand_bytes("bias_gelu", [512, "float16", 256]) == 1024
    with pytest.raises(ValueError):
        operand_bytes("unknown", [])


def test_replication_changes_only_the_order_and_clock(tmp_path):
    reference, repeat = tmp_path / "first", tmp_path / "second"

    def record(path, order_seed, order, seed=310, digest="abc", ids=(1, 2)):
        rows = [
            dict(kind="run", experiment="quant_tiles", seed=seed, order_seed=order_seed),
            dict(kind="kernel", source_sha256=digest),
            *[
                dict(kind="request", policy=p, repeat=1, ms=order_seed, generated_ids=ids)
                for p in order
            ],
            dict(kind="end"),
        ]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    record(reference, 310, "ab")
    record(repeat, 271828, "ba")
    check_replication(reference, repeat)
    for changes in (
        dict(seed=2),
        dict(digest="def"),
        dict(ids=(3,)),
        dict(order="ab"),
        dict(order="bb"),
        dict(order_seed=310),
    ):
        record(repeat, **dict({"order": "ba", "order_seed": 271828}, **changes))
        with pytest.raises(AssertionError):
            check_replication(reference, repeat)


def test_ablation_balances_four_backgrounds_and_excludes_the_tight_arm():
    from bench_ablation import ARMS, contrasts

    times = {}
    for repeat in range(1, 4):
        for case, offset in (("one", 5), ("two", 15)):
            for arm in ARMS:
                if arm == "tight":
                    extra = 17
                else:
                    x, y, z = map(int, arm)
                    extra = 2 * x - y + 4 * z + 6 * x * y
                times[repeat, case, arm] = offset + extra
    measured = contrasts(times, ["one", "two"], 3)
    assert measured["inplace"]["reference_ms"] == 10
    assert measured["inplace"]["delta_ms"] == 11
    assert measured["matrix"]["delta_ms"] == 5
    assert measured["focus"]["delta_ms"] == 2
    assert measured["other"]["delta_ms"] == 4
    assert measured["tight"]["delta_ms"] == 6


def test_operator_switches_change_only_the_intended_group(monkeypatch):
    from types import SimpleNamespace

    from bench_ablation import ARMS, WIDE, Switchboard, sources

    def program(records, name, shared):
        def compile_kernel(factory, *args, tiles=None):
            if factory.__name__ == "batch_norm":
                assert tiles == ((32, 16, 8, 4) if name in WIDE else (8, 4))
            return lambda data: (name, data)

        compile_kernel.name = name
        return compile_kernel

    monkeypatch.setitem(sys.modules, "bench_transfer", SimpleNamespace(Program=program))
    switches = Switchboard("rn", None)
    inputs = object()
    ops = [
        switches(SimpleNamespace(__name__=name), tiles=(8, 4))
        for name in ("prefill_gemm", "batch_norm", "patches")
    ]
    for arm in ARMS:
        switches.select(arm)
        indices = [2] * 3 if arm == "tight" else list(map(int, arm))
        assert [op(inputs) for op in ops] == [(sources("rn")[i], inputs) for i in indices]
    for arm in WIDE:
        switches.select(arm)
        assert [op(inputs) for op in ops] == [(arm, inputs)] * 3


def test_instance_effects_balance_all_weights_and_loads_without_echo():
    from bench_instances import ARMS, effects

    assert len(ARMS) == 19 and ARMS["echo"] == ARMS["p0w0d0"]
    times = {}
    for case, base in (("one", 5), ("two", 15)):
        for key, (p, w, d) in ARMS.items():
            times[1, case, key] = base + p * 4 + w * 2 + d + 7 * (key == "echo")
    result = effects(times, ["one", "two"], 1, ["linear", "inplace", "retiled"])
    assert result["echo"]["median_ms"] == 17
    baseline, inplace, retiled = result["policies"].values()
    assert baseline["vs_linear"]["median_ms"] == 12
    assert inplace["w1_vs_w0"]["median_ms"] == 17
    assert inplace["d1_vs_d0"]["median_ms"] == 16
    assert inplace["d2_vs_d0"]["median_ms"] == 17
    assert retiled["vs_previous"]["delta_pct"] == pytest.approx(25)
    assert retiled["vs_linear"]["delta_pct"] == pytest.approx(100 * 8 / 12)


def test_instance_controls_reject_different_library_bytes_or_shared_weights():
    from bench_instances import check_copies

    info = dict(sha256="a" * 64, bytes=48, tensors=2)
    weights = dict(kind="weights", copies=[info, info], disjoint=True)
    loads = dict(kind="loads", source_sha256="b" * 64, library_sha256=["c" * 64] * 3, distinct=3)
    expected = [dict(source_sha256="b" * 64)]
    assert check_copies([weights, loads], expected) == (info, 1)
    for w, lib in (
        (dict(weights, disjoint=False), loads),
        (dict(weights, copies=[info, dict(info, bytes=44)]), loads),
        (weights, dict(loads, distinct=2)),
        (weights, dict(loads, source_sha256="a" * 64)),
        (weights, dict(loads, library_sha256=["c" * 64, "c" * 64, "d" * 64])),
    ):
        with pytest.raises(AssertionError):
            check_copies([w, lib], expected)
