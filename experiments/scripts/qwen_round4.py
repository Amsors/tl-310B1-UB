"""Run the quantized post-attention MLP input through two real local Qwen models.

Only the add/RMSNorm/dynamic INT8 kernel is on M300. The residual connection,
dequantization and the rest of each eager forward are CPU FP32. No inference
speed or model quality estimate is made from this experiment.
"""

import argparse
from hashlib import sha256
from math import isfinite
from pathlib import Path

from audit_round4 import HASH, check_board, check_kernel, header
from common import Records
from quant_tile_cost import load_models, ordered_tiles
from round4_cases import ARMS, BASE, BUDGET, DATA, read

SPECS = {"qwen25": 896, "qwen35": 1024}
TOKENS = 128
KEEP = 8
PASS_ORDER = ("r3", "axis0")
TEXT = (
    "课程练习要求设计一个存储优化，记录每个变量的定义点、使用点和活跃区间，"
    "并在循环中检查哪些旧值必须保留到下一次迭代。"
    "假设算子的输入和输出形状不变，新程序必须保留所有对外可见的结果。"
    "小组打算尝试删除一种重复生成的中间张量，并验证它对物理地址重用的影响。"
    "编译器要为片上缓冲区分配地址。对于一个循环，第一次写入如果没有覆盖整个缓冲区，"
    "下一次迭代仍可能读取上次留下的值，因此只看首条和末条指令会有风险。"
    "现在有两个独立的行向量。一个在列方向扩展，另一个在行方向扩展。"
    "运算只需要每个位置上两个系数的乘积，计算结束后两个扩展矩阵都没有别的用途。"
    "请先解释怎样验证重写前后每条乘法读到相同的系数，"
    "再举一个不满足验证条件的例子。最后说明为什么节约存储空间有时会增加执行时间。"
)


def mixers(model):
    return ["linear" if model == "qwen35" and i % 4 != 3 else "full" for i in range(24)]


def selected_tiles(folder, model):
    n = SPECS[model]
    widths = [w for w in range(64, n + 1, 32) if n % w == 0]
    fitted = load_models(folder / "selection.jsonl")
    chosen = ordered_tiles(fitted, TOKENS, n, "axis0", widths)[0]
    assert chosen.args[4] == TOKENS and chosen.width in (64, 128)
    reference = ordered_tiles(fitted, TOKENS, n, "r3", [chosen.width])[0]
    assert reference.args == chosen.args
    return reference, chosen


def file_digest(path):
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(folder, tag, weights):
    import torch
    import tilelang
    import transformers
    from transformers import AutoTokenizer

    from bench_quant_loop import compare
    from bench_split_tiles import FUSED, inputs_outputs
    from bench_ub_split import as_bytes
    from check_round4 import build, health

    torch.set_num_threads(1)
    torch.manual_seed(310)
    tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True)
    ids = tokenizer(TEXT, add_special_tokens=False, return_tensors="pt")["input_ids"]
    ids = ids[:, -TOKENS:].contiguous()
    assert ids.shape == (1, TOKENS)
    opts = dict(local_files_only=True, attn_implementation="eager")
    if tag == "qwen25":
        model = transformers.AutoModelForCausalLM.from_pretrained(
            weights, torch_dtype=torch.float32, **opts
        ).eval()
        core = model.model
    else:
        model = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(
            weights, dtype=torch.float32, **opts
        ).eval()
        core = model.model.language_model
    n = SPECS[tag]
    assert len(core.layers) == 24 and core.config.rms_norm_eps == 1e-6
    assert core.config.hidden_size == n and next(core.parameters()).dtype == torch.float32
    (checkpoint,) = weights.glob("*.safetensors")
    records = Records(folder / f"{tag}.jsonl")
    records.add(
        "run",
        model=tag,
        config=file_digest(weights / "config.json"),
        weights=file_digest(checkpoint),
        transformers=transformers.__version__,
        text=sha256(TEXT.encode()).hexdigest(),
        tokens=TOKENS,
        keep=KEEP,
        ids=sha256(as_bytes([ids])).hexdigest(),
        budget=BUDGET,
        base=BASE,
        arms=ARMS,
        library_sha256=file_digest(Path(tilelang._LIB_PATH)),
        **health(),
    )
    programs = {
        v.arm: build(records, v.family, tag, v.arm, v.args) for v in selected_tiles(folder, tag)
    }
    reference = None
    shared = {}
    traces = []
    active = None

    def digest(*tensors):
        return sha256(as_bytes(tensors)).hexdigest()

    def residual(_module, args):
        assert not shared
        shared["residual"] = args[0]

    def attention(_module, _args, output):
        shared["mixer"] = output[0] if isinstance(output, tuple) else output

    def after_norm(module, args, output):
        a, b = shared.pop("residual"), shared.pop("mixer")
        assert a.shape == b.shape == (1, TOKENS, n)
        summed = args[0]
        assert torch.equal(summed, a + b)
        gamma = module.weight.float()
        if tag == "qwen35":
            gamma = gamma + 1.0
        expected = summed * torch.rsqrt(summed.square().mean(-1, keepdim=True) + 1e-6) * gamma
        assert torch.equal(expected, output)
        host = tuple(x.half().contiguous() for x in (a[0], b[0], gamma))
        assert all(torch.isfinite(x).all() for x in host)
        ref = FUSED.golden_add_rms_norm_dynamic_quant(*host)
        params = inputs_outputs(host, ref)
        programs[active](*params)
        result = [x.cpu() for x in params[-3:]]
        assert not (result[0] == -128).any()
        metrics = compare(host, ref, result)
        assert metrics["max_midpoint_distance"] <= 0.001
        dequant = (result[0].float() * result[2][:, None]).unsqueeze(0)
        assert torch.isfinite(dequant).all()
        shared["mlp"] = dequant
        traces.append(
            dict(
                inputs=digest(*host),
                outputs=metrics,
                feed=digest(dequant),
                original=digest(output),
                max_norm_delta=(output - dequant).abs().max().item(),
            )
        )
        return dequant

    def check_mlp(_module, args):
        assert torch.equal(shared.pop("mlp"), args[0]) and not shared

    def forward():
        logits = model(input_ids=ids, use_cache=False, logits_to_keep=KEEP).logits
        assert logits.shape == (1, KEEP, core.config.vocab_size) and torch.isfinite(logits).all()
        return logits

    with torch.inference_mode():
        # Keep the unmodified CPU path separate from the two quantized paths.
        baseline = forward()
        print(tag, "unmodified CPU forward complete", flush=True)
        hooks = []
        for kind, layer in zip(mixers(tag), core.layers):
            mixer = layer.linear_attn if kind == "linear" else layer.self_attn
            hooks.extend(
                [
                    layer.input_layernorm.register_forward_pre_hook(residual),
                    mixer.register_forward_hook(attention),
                    layer.post_attention_layernorm.register_forward_hook(after_norm),
                    layer.mlp.register_forward_pre_hook(check_mlp),
                ]
            )
        try:
            for active in PASS_ORDER:
                traces = []
                logits = forward()
                assert len(traces) == len(core.layers) and not shared
                if reference is None:
                    reference = traces, as_bytes([logits])
                else:
                    assert traces == reference[0] and as_bytes([logits]) == reference[1]
                for i, (kind, row) in enumerate(zip(mixers(tag), traces)):
                    records.add("layer", arm=active, index=i, mixer=kind, **row)
                records.add(
                    "logits",
                    arm=active,
                    shape=list(logits.shape),
                    sha256=digest(logits),
                    baseline=digest(baseline),
                    top=logits.argmax(-1)[0].tolist(),
                    baseline_top=baseline.argmax(-1)[0].tolist(),
                    max_delta=(logits - baseline).abs().max().item(),
                    mean_delta=(logits - baseline).abs().mean().item(),
                )
                print(tag, active, "checked", len(traces), "MLP inputs", flush=True)
        finally:
            for handle in hooks:
                handle.remove()
    records.add("end", **health())


def audit_qwen(folder, tag, library, validation=None):
    """Check both 24-layer paths including MLP inputs and final FP32 logits."""
    from round4_timing import suite

    data = read(folder / f"{tag}.jsonl")
    header(data[0])
    check_board(data)
    info = data[0]
    assert info["model"] == tag and info["library_sha256"] == library
    assert info["text"] == sha256(TEXT.encode()).hexdigest()
    assert info["tokens"] == TOKENS and info["keep"] == KEEP and info["transformers"]
    for k in ("config", "weights", "ids"):
        assert HASH.fullmatch(info[k])
    stream = iter(data[1:-1])
    tiles = selected_tiles(folder, tag)
    sizes = {}
    for v in tiles:
        row = next(stream)
        assert row["case"] == tag
        check_kernel(row, v.family, v.args, v.arm, False, {})
        sizes[v.arm] = row["peak"]
        if validation:
            for case, kernels in suite("validation").items():
                if v in kernels:
                    assert validation["binaries"][case, v.name] == (
                        row["source_sha256"],
                        row["binary_sha256"],
                        row["peak"],
                    )
    assert sizes["axis0"] < sizes["r3"]
    traces = []
    for arm in PASS_ORDER:
        path = []
        for i, kind in enumerate(mixers(tag)):
            r = next(stream)
            assert r["kind"] == "layer" and r["arm"] == arm
            assert r["index"] == i and r["mixer"] == kind
            assert all(HASH.fullmatch(r[key]) for key in ("inputs", "feed", "original"))
            assert isfinite(r["max_norm_delta"]) and r["max_norm_delta"] >= 0
            m = r["outputs"]
            assert HASH.fullmatch(m["sha256"])
            assert m["max_int_error"] in (0, 1) and m["max_sum_error"] == 0
            assert 0 <= m["changed"] <= TOKENS * SPECS[tag]
            assert bool(m["changed"]) == bool(m["max_int_error"])
            assert 0 <= m["max_midpoint_distance"] <= 0.001
            assert isfinite(m["max_scale_error"]) and m["max_scale_error"] >= 0
            path.append({k: v for k, v in r.items() if k != "arm"})
        logits = next(stream)
        assert logits["kind"] == "logits" and logits["arm"] == arm
        assert logits["shape"][:2] == [1, KEEP] and len(logits["shape"]) == 3
        assert all(HASH.fullmatch(logits[key]) for key in ("sha256", "baseline"))
        assert 0 <= logits["mean_delta"] <= logits["max_delta"] < float("inf")
        for key in ("top", "baseline_top"):
            assert len(logits[key]) == KEEP
            assert all(0 <= index < logits["shape"][-1] for index in logits[key])
        path.append({k: v for k, v in logits.items() if k != "arm"})
        traces.append(path)
    assert next(stream, None) is None and traces[0] == traces[1]
    layers, logits = traces[0][:-1], traces[0][-1]
    assert len({r["inputs"] for r in layers}) == len(layers)
    return dict(
        layers=len(layers),
        linear=mixers(tag).count("linear"),
        tile=tiles[0].args[4:6],
        ub=sizes,
        elements=len(layers) * TOKENS * SPECS[tag],
        changed=sum(r["outputs"]["changed"] for r in layers),
        max_scale_error=max(r["outputs"]["max_scale_error"] for r in layers),
        midpoint=max(r["outputs"]["max_midpoint_distance"] for r in layers),
        logits=logits["shape"],
        mean_delta=logits["mean_delta"],
        max_delta=logits["max_delta"],
        baseline_top_matches=sum(a == b for a, b in zip(logits["top"], logits["baseline_top"])),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=SPECS)
    parser.add_argument("folder", type=Path, nargs="?", default=DATA)
    parser.add_argument("--weights", type=Path, help="Run using this local checkpoint, then audit")
    opts = parser.parse_args()
    if not __debug__:
        parser.error("Keep assertions enabled")
    if opts.weights is not None:
        run(opts.folder, opts.model, opts.weights)
    from audit_round4_timing import summary

    validation = summary(opts.folder, "validation")
    print(audit_qwen(opts.folder, opts.model, validation["library"], validation))


if __name__ == "__main__":
    main()
