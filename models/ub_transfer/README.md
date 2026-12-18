# 在 310B1 上比较 BERT-Tiny 与 ResNet-18 的 UB 布局

这两个单样本推理实现用同一个编译入口替换地址策略和分块。模型载入、分词和图像预处理在 CPU 上完成，模型前向使用 TileLang 内核。实验结果和精度限制见[第二轮报告](../../experiments/ROUND2.md#两个新模型)。

| 入口 | 输入和输出 | 适合查看的内核 |
|---|---|---|
| [BERT-Tiny](bert.py) | 一个掩码位置，单句段右补齐，最长 512 个词元。输出该位置的 30522 个词表分数 | [加偏置和 GELU](ops.py)、[双向注意力](../qwen2_5/prefill_attention.py) |
| [ResNet-18](resnet.py) | 一张按权重约定预处理的 224×224 RGB 图像。输出 1000 个分类分数 | [批归一化、卷积图块展开和池化](conv_ops.py) |

两者共享 [Cube 矩阵乘](../qwen_common/prefill_gemm.py)和[分类头](classifier.py)。全局内存中的中间张量和模型权重不计入每个核的 UB 峰值。

## 仅运行这两个模型

在仓库根目录按[复跑说明](../../experiments/ROUND2.md#复跑)准备编译器、Python 依赖和输入文件。只运行小样本时，下载命令可省去 `--validation`。每轮选用一个空目录，避免把不同编译器版本的记录混在一起。

```bash
mkdir -p experiments/output
out=$(mktemp -d experiments/output/transfer.XXXXXXXX)
bash experiments/scripts/run_round2.sh "$out" smoke
bash experiments/scripts/run_round2.sh "$out" bert resnet wide
python3 experiments/scripts/view_layout.py \
    "$out"/{bert-time,rn-time,rn-wide-time}.jsonl --output "$out/ub-layout.html"
```

`smoke` 用线性布局和 5120 字节预算核对 BERT。后三个阶段交错计时，浏览器可直接打开生成的 `ub-layout.html`。在 ResNet 扩展分块页，选 `inplace` 和 `inplace@40960` 可比较相同 UB 峰值下的不同分块。把后者改成 `inplace@1792` 可查看空间位置与通道的进一步切分。

已有完整验证数据时，可在同一目录追加全量检查和共用权重的内核切换试验。以下命令只使用两个新模型，不加载 Qwen 权重。

```bash
bash experiments/scripts/run_round2.sh "$out" bert-full bert-extra rn-full rn-extra rn-limits rn-split rn-mid
validation=("$out"/{bert-full,bert-extra,rn-full,rn-extra,rn-limits,rn-split,rn-mid}.jsonl)
timed=("$out"/{bert-time,rn-time,rn-wide-time}.jsonl)
python3 experiments/scripts/audit_round2.py --cache-root "$out" --sources "$out/generated" \
    "${timed[@]}" "${validation[@]}" > "$out/transfer.json"
bash experiments/scripts/run_round2.sh "$out" switch-bert switch-rn switch-bert-repeat switch-rn-repeat ablation
bash experiments/scripts/run_round2.sh "$out" instance-bert instance-rn instance-bert-repeat instance-rn-repeat instances
python3 experiments/scripts/view_layout.py "${timed[@]}" \
    --validation "${validation[@]}" --require-validation --instances --output "$out/ub-layout.html"
```

[`ablation`](../../experiments/scripts/bench_ablation.py) 固定权重和输入，分组切换矩阵核、Softmax 或批归一化以及其余核。[`instances`](../../experiments/scripts/bench_instances.py) 交叉使用两份内容相同的权重和三组独立加载的动态库，比较单独更换权重或加载实例时的耗时。

[计时脚本](../../experiments/scripts/bench_transfer.py)支持 `--policies` 指定策略列表。[全量检查](../../experiments/scripts/eval_transfer.py)还支持 `--limit` 进行小规模调试。带有样本上限的记录不能用于 `--require-validation`。
