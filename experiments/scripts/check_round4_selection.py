"""Verify the chosen tiles for 101 inputs and tie them to the profiled binaries."""

import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from audit_round4 import HASH, check_board, check_kernel, header
from audit_round4_timing import summary
from common import Records
from quant_tile_cost import audit_selection
from round4_cases import ARMS, BASE, BUDGET, DATA, read
from round4_timing import suite

SEEDS = 101


def selected(choices):
    for case, options in suite("validation").items():
        pick = choices[case]
        names = {
            pick[k] for k in ("prior", "fixed_width", "tuned_r3", "tuned_axis0", "constant_width")
        }
        # Also test the matched-width control when only the row count differs.
        widths = {v.width for v in options if v.name in names}
        controls = [v for v in options if v.width in widths]
        assert controls[0].name == pick["prior"] and names <= {v.name for v in controls}
        yield case, controls


def run(folder, choices, validation):
    import tilelang
    import torch

    from bench_quant_loop import compare, inputs
    from bench_split_tiles import FUSED, inputs_outputs
    from bench_ub_split import as_bytes
    from check_round4 import build, health

    library = sha256(Path(tilelang._LIB_PATH).read_bytes()).hexdigest()
    assert library == validation["library"]
    records = Records(folder / "selected.jsonl")
    records.add(
        "run", budget=BUDGET, base=BASE, arms=ARMS, seeds=SEEDS, library_sha256=library, **health()
    )
    for case, variants in selected(choices):
        m, n = variants[0].args[:2]
        programs = {v.name: build(records, v.family, case, v.arm, v.args) for v in variants}
        hashes = {v.name: sha256() for v in variants}
        stats = {v.name: dict(changed=0, scales=0, vs_cpu=0, worst={}) for v in variants}
        for seed in range(SEEDS):
            host = inputs(m, n, seed)
            ref = FUSED.golden_add_rms_norm_dynamic_quant(*host)
            by_width = {}
            for v in variants:
                params = inputs_outputs(host, ref)
                programs[v.name](*params)
                result = [p.cpu() for p in params[-3:]]
                assert not (result[0] == -128).any()
                bits = as_bytes(result)
                assert by_width.setdefault(v.width, bits) == bits
                if v == variants[0]:
                    control = result
                hashes[v.name].update(bits)
                entry = stats[v.name]
                if seed == 6:
                    entry["first_seven"] = hashes[v.name].hexdigest()
                    assert entry["first_seven"] == validation["checks"][case]["output"][v.name]
                diff = (result[0].int() - control[0].int()).abs()
                assert diff.max().item() <= 1 and torch.equal(result[1], control[1])
                entry["changed"] += int(diff.count_nonzero())
                entry["scales"] += int((result[2] != control[2]).sum())
                metrics = compare(host, ref, result)
                assert metrics["max_midpoint_distance"] <= 0.001
                entry["vs_cpu"] += metrics["changed"]
                for key, value in metrics.items():
                    if key.startswith("max_"):
                        entry["worst"][key] = max(entry["worst"].get(key, 0), value)
        for name, entry in stats.items():
            entry["output"] = hashes[name].hexdigest()
            print(case, name, entry["changed"], entry["scales"], entry["worst"])
        records.add("check", case=case, stats=stats)
    records.add("end", **health())


def audit_selected(folder, choices, validation):
    records = read(folder / "selected.jsonl")
    header(records[0])
    check_board(records)
    assert records[0]["library_sha256"] == validation["library"] and records[0]["seeds"] == SEEDS
    stream = iter(records[1:-1])
    result = {}
    for case, variants in selected(choices):
        m, n = variants[0].args[:2]
        for v in variants:
            row = next(stream)
            assert row["case"] == case
            check_kernel(row, v.family, v.args, v.arm, False, {})
            key = (row["source_sha256"], row["binary_sha256"], row["peak"])
            assert key == validation["binaries"][case, v.name]
        check = next(stream)
        assert check["kind"] == "check" and check["case"] == case
        assert list(check["stats"]) == [v.name for v in variants]
        by_width = {}
        for v in variants:
            stats = check["stats"][v.name]
            assert HASH.fullmatch(stats["output"]) and by_width.setdefault(v.width, stats) == stats
            assert stats["first_seven"] == validation["checks"][case]["output"][v.name]
            assert 0 <= stats["changed"] <= SEEDS * m * n
            assert 0 <= stats["scales"] <= SEEDS * m and 0 <= stats["vs_cpu"] <= SEEDS * m * n
            if v.width == variants[0].width:
                assert stats["changed"] == stats["scales"] == 0
            worst = stats["worst"]
            assert all(isfinite(x) and x >= 0 for x in worst.values())
            assert worst["max_int_error"] <= 1 and worst["max_midpoint_distance"] <= 0.001
            assert worst["max_sum_error"] == 0 and worst["max_scale_error"] < 2e-5
        result[case] = {
            v.name: [check["stats"][v.name][k] for k in ("changed", "scales", "vs_cpu")]
            for v in variants
        }
    assert next(stream, None) is None
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=DATA)
    parser.add_argument("--run", action="store_true", help="Run on the board before auditing")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Keep assertions enabled")
    groups = {tag: summary(args.folder, tag) for tag in ("calibration", "validation")}
    choices = audit_selection(args.folder, groups)["choices"]
    if args.run:
        import torch

        with torch.inference_mode():
            run(args.folder, choices, groups["validation"])
    print(json.dumps(audit_selected(args.folder, choices, groups["validation"]), indent=2))


if __name__ == "__main__":
    main()
