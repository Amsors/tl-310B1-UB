"""Generate a self-contained UB address comparison for the transfer and Qwen models."""

import argparse
import json
from pathlib import Path

from audit_round2 import check_replication, inspect, paired_ms, transfer
from inspect_ub import SourceAudit


def qwen_operator(row, sources):
    """Match the four retiled kernels by their roles, all others by normalized source."""
    fields = row["buffers"]
    if "records" in fields:
        return "词表选词", f'{fields["records"][1] // 32} 条记录'
    if fields.keys() == {"zero", "half_ub"}:
        return "递归缓存清零", f'{fields["zero"][1] // (128 * 4)} 行'
    if "product" in fields:
        source = (sources / (row["source_sha256"] + ".cu")).read_text()
        assert "mixed_handle" in source and "state_handle" in source
        op = "8 步递归" if "void delta_block_kernel(" in source else "单步递归"
        return op, f'{fields["data"][1] // (128 * 4)} 行'
    # A short digest disambiguates specializations of the same operation.
    # Only the display name uses this prefix. Pairing checks the full hash.
    names = [
        ("x", "残差 RMSNorm"),
        ("pair", "词表局部最大值"),
        ("bias_ub", "QKV 与旋转位置编码"),
        ("mask_ub", "注意力 Softmax"),
        ("rotated", "QKV 与旋转位置编码"),
        ("weighted_value", "单步注意力"),
        ("up", "SwiGLU"),
        ("index", "词嵌入"),
        ("gate_tmp", "递归输入"),
        ("scale", "递归输出"),
        ("gate", "注意力门控"),
        ("zero", "填充区清零"),
    ]
    title = next((name for field, name in names if field in fields), "其他算子")
    return f'{title} · {row["normalized_sha256"][:7]}', ""


def read_qwen(root, sources, family):
    runs = [("linear", "linear"), ("inplace", "plain")]
    if family == "25":
        runs.append(("inplace@12608", "auto"))
    else:
        runs.extend(
            [("inplace@34816", "auto"), ("inplace@18432", "low"), ("inplace@14400", "tight")]
        )
    audit = SourceAudit(sources)
    shared, plans, kernels, stable = {}, {}, {}, {}
    errors = []
    for policy, tag in runs:
        prefix = f"{family}-{tag}"
        report = root / (prefix + "-report.json")
        summary = inspect(report, shared, audit)
        cli = inspect(root / (prefix + ".log"), shared)
        errors.append(cli["max_error"])
        assert len(cli["tokens"]) == 8
        peak_name = None
        for row in json.loads(report.read_text())["kernels"].values():
            if not row["peak"]:
                continue
            name, tile = qwen_operator(row, sources)
            if not tile:
                digest = row["normalized_sha256"]
                assert stable.setdefault(name, digest) == digest
            group = kernels.setdefault(name, {})
            if policy in group:
                assert group[policy]["source_sha256"] == row["source_sha256"]
                group[policy]["copies"] += 1
                continue
            group[policy] = dict(**row, live=None, tile=[tile] if tile else [], copies=1)
            if row["peak"] == summary["max_span"] and peak_name is None:
                peak_name = name
        assert peak_name
        plans[policy] = dict(
            max_span=summary["max_span"],
            peak_label=peak_name,
            with_ub=summary["using_ub"],
            kernels=summary["count"],
        )
    for group in kernels.values():
        assert group.keys() == plans.keys()
        assert len({r["copies"] for r in group.values()}) == 1
        assert all(r["buffers"].keys() == group["linear"]["buffers"].keys() for r in group.values())
    note = (
        f"固定提示，{len(plans)} 组配置各自从空 JIT 目录运行。每组生成的 8 个词元都与 CPU 一致，"
        f"logits 最大绝对误差为 {max(errors):.6f}。这里只比较单次请求涉及的 UB 布局。"
    )
    return dict(plans=plans, kernels=kernels, note=note)


def comparison_key(meta):
    if meta["model"] == "resnet" and meta.get("max_bn_rows", 8) > 8:
        return "resnet-wide"
    return meta["model"]


def read_instances(root, arch, sources):
    """Keep the matched per-load contrasts separate from the main timing controls."""
    from bench_instances import PLANS

    shared, runs = {}, []
    for suffix in ("", "-repeat"):
        path = root / f"instance-{arch}{suffix}.jsonl"
        with path.open() as handle:
            meta = json.loads(next(handle))
        assert meta["arch"] == arch and meta["experiment"] == "instances"
        result = inspect(path, shared, sources)["effects"]
        fixed, tiled = PLANS[arch][1:]
        runs.append(
            dict(
                echo=result["echo"],
                layout=result["policies"][fixed]["by_load"],
                tile=result["policies"][tiled]["by_load"],
            )
        )
    return dict(arch=arch, repeats=meta["repeats"], runs=runs)


def read_comparison(path, shared):
    rows = list(map(json.loads, path.read_text().splitlines()))
    assert rows[-1]["kind"] == "end"
    model = comparison_key(rows[0])
    summary = transfer(rows, shared)
    kernels = {}
    for r in rows:
        if r["kind"] != "kernel":
            continue
        name = r["factory"] + "(" + ", ".join(map(str, r["args"])) + ")"
        kernels.setdefault(name, {})[r["policy"]] = dict(
            peak=r["peak"],
            live=r["live"],
            requested=r["requested"],
            buffers=r["buffers"],
            tile=r["selected"][len(r["args"]) :],
        )
    entry = dict(plans=summary["plans"], kernels=kernels)
    if rows[0].get("repeats"):
        repeats = rows[0]["repeats"]
        totals = {p: dict.fromkeys(range(1, repeats + 1), 0) for p in summary["plans"]}
        for r in rows:
            if r["kind"] == "request":
                totals[r["policy"]][r["repeat"]] += r["ms"]
        entry.update(
            timings=summary["timings"]["_suite"],
            pairs={
                p: {q: paired_ms(values, base) for q, values in totals.items()}
                for p, base in totals.items()
            },
            repeats=repeats,
            cases=summary["accuracy"]["cases"],
        )
    return model, entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--validation", type=Path, nargs="+", default=[])
    parser.add_argument(
        "--replication", type=Path, help="Second execution order of the same timing files"
    )
    parser.add_argument(
        "--instances",
        action="store_true",
        help="Include paired instance controls next to the timing files",
    )
    parser.add_argument(
        "--require-validation",
        action="store_true",
        help="Require a complete validation pass for every timed policy",
    )
    parser.add_argument("--qwen", type=Path, help="Directory of Qwen JIT reports and CLI logs")
    parser.add_argument(
        "--sources", type=Path, help="Generated sources, defaults to QWEN/generated"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Assertions must be enabled")
    shared = {}
    data = dict(read_comparison(path, shared) for path in args.files)
    if len(data) != len(args.files):
        parser.error("Use one comparison per model and tile range")
    if args.instances:
        controls = {}
        for path, key in zip(args.files, data):
            arch = "bert" if key == "bert" else "rn"
            name = "rn-wide" if key == "resnet-wide" else arch
            if path.name != f"{name}-time.jsonl":
                parser.error(f"Instance controls require the original {name}-time.jsonl file")
            location = (path.parent, arch)
            if location not in controls:
                audit = SourceAudit(args.sources or path.parent / "generated")
                controls[location] = read_instances(*location, audit)
            data[key]["instances"] = controls[location]
    if args.replication:
        for path in args.files:
            other = args.replication / path.name
            check_replication(path, other)
            key, run = read_comparison(other, shared)
            assert run["plans"] == data[key]["plans"] and run["kernels"] == data[key]["kernels"]
            data[key]["replication"] = run["pairs"]
    if args.qwen:
        sources = args.sources or args.qwen / "generated"
        for family in ("25", "35"):
            data["qwen" + family] = read_qwen(args.qwen, sources, family)
    for path in args.validation:
        with path.open() as handle:
            meta = json.loads(next(handle))
        entry = data[comparison_key(meta)]
        if "limit" not in meta:
            parser.error("Validation records must come from eval_transfer.py")
        run = inspect(path, shared)
        assert all(
            entry["plans"][p][field] == run["plans"][p][field]
            for p in meta["policies"]
            for field in ("max_span", "kernels", "with_ub")
        )
        if args.require_validation and meta["limit"] is not None:
            parser.error("Full validation cannot use a sample limit")
        accuracy = run["accuracy"]
        details = dict(
            cases=accuracy["cases"],
            agreement=accuracy["top1_agreement"],
            cpu=accuracy["cpu_top1"],
            npu=accuracy["npu_top1"],
            task="SQuAD 1.1 段落遮词预测" if meta["model"] == "bert" else "Imagenette 1000 类预测",
        )
        # A large sweep can be split across processes. inspect() also
        # checks the identity of each input, CPU label and device digest.
        if "validation" in entry:
            previous = entry["validation"]
            assert all(previous[k] == value for k, value in details.items())
            verified = set(previous["policies"]) | set(meta["policies"])
            policies = [p for p in entry["plans"] if p in verified]
        else:
            policies = meta["policies"]
        entry["validation"] = dict(policies=policies, **details)
    if args.require_validation:
        for name, entry in data.items():
            if name.startswith("qwen"):
                continue
            missing = entry["plans"].keys() - set(entry.get("validation", {}).get("policies", []))
            if missing:
                parser.error(f"Missing {name} validation for {sorted(missing)}")
    template = Path(__file__).with_name("layout.html").read_text()
    encoded = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    args.output.write_text(template.replace("__LAYOUT_DATA__", encoded))


if __name__ == "__main__":
    main()
