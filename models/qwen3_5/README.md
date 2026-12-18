# 在 OrangePi AIpro (20T) 上运行 Qwen3.5-0.8B

本示例支持 batch size 1 的纯文本与贪心解码。TileLang 默认在 NPU 上执行预填充、
解码和 token 选择。全注意力 KV、因果卷积历史及 FP32 Gated DeltaNet 递归状态
保留在 NPU。CPU 负责分词、提交算子和读取生成 token ID 以处理 EOS 与返回结果。

TileLang 路径使用 Transformers 和 JIT 缓存，CLI 与设备端算子位于 [`tilelang_backend/`](tilelang_backend/)，投影复用[共享 Cube 代码](../qwen_common/)。OM 路径用 PyACL 加载预编译模型，ONNX 导出和 AscendCL 运行时位于 [`om/`](om/)。

## TileLang 推理

从仓库根目录执行。使用已有的 310B1 环境，并为 Qwen3.5 指定
独立的 Python 依赖和 JIT 缓存目录。

```bash
source ascend310b/run_310b.sh
qwen3_cache="$HOME/.cache/tilelang-qwen3_5"
python -m pip install --target "$qwen3_cache/deps" 'transformers==5.3.0'
export PYTHONPATH="$qwen3_cache/deps:$PYTHONPATH"
export TILELANG_CACHE_DIR="$HOME/.cache/tilelang-310b1-ub/qwen35"
```

下载官方 checkpoint。下面的命令固定到实测使用的权重版本。

```bash
mkdir -p "$qwen3_cache/weights"
qwen3_url=https://huggingface.co/Qwen/Qwen3.5-0.8B/resolve/2fc06364715b967f1860aea9cf38778875588b17
for file in config.json tokenizer.json tokenizer_config.json chat_template.jinja \
    model.safetensors.index.json model.safetensors-00001-of-00001.safetensors; do
    [[ -s "$qwen3_cache/weights/$file" ]] && continue
    curl -fL --retry 2 "$qwen3_url/$file" -o "$qwen3_cache/weights/$file.part" &&
        mv "$qwen3_cache/weights/$file.part" "$qwen3_cache/weights/$file" || break
done
```

```bash
python -u models/qwen3_5/tilelang_backend/run_qwen.py "$qwen3_cache/weights" --check
python -u models/qwen3_5/tilelang_backend/run_qwen.py "$qwen3_cache/weights" \
    --prompt '请用一句话回答：一年有几个月？' --max-new-tokens 12 --check
```

`--check` 用 CPU FP32 比较每个生成 token 的 ID，并报告 logits 的最大绝对误差。
首次运行会编译所需的 TileLang 内核。CLI 的首 token 时间包括分词、设备准备、
预填充和首个解码步。模型加载和 CPU 参考校验单独计时。

TileLang 将同一输入上的投影打包，预填充每组最多 32 token 的投影使用 Cube GEMM，
解码每步使用 Cube GEMV。单 token 的 embedding、归一化和 SwiGLU 使用固定行数，
每步共用一个 stream 句柄。卷积、递归、门控、注意力、归一化、SwiGLU 和 argmax
由 TileLang 向量内核执行。CLI 可用 `--hybrid` 切换到 CPU FP32
预填充和逐投影 CPU/NPU 往返的旧路径。

## 编译优化对照

[`device_ops.py`](tilelang_backend/device_ops.py) 的 `delta_output` 和
[Qwen2.5 共用算子](../qwen2_5/decode_ops.py) 的 `residual_rmsnorm` 提供手工 UB 复用基线。
[`test_device_ops.py`](tilelang_backend/test_device_ops.py) 可检查 `delta_input` 与
`delta_recurrence` 多步执行的缓存正确性、分块清零和跨块并列最大值。

NPU 常驻路径支持 `--ub-chunks`。它让缓存清零和词表选择在一次 kernel 调用中分块处理。
该模型可选 1（默认）、2 或 4，块数须同时整除 128 行状态和 1940 条候选记录。
另可用 `--delta-rows` 设定 DeltaNet 预填充与解码每块处理的状态行数，可选 8、16（默认）、
32 或 64。`--delta-block-steps` 只控制预填充时连续处理的时间步数。
下例在已构建本仓库 TileLang、准备好权重的环境里同时开启新的 UB 规划与四分块。
选择 32 行和八步预填充，兼顾 UB 大小和请求时间。

```bash
TL_ASCEND_UB_STRATEGY=inplace TILELANG_CACHE_DIR="$(mktemp -d)" \
    python -u models/qwen3_5/tilelang_backend/run_qwen.py "$qwen3_cache/weights" \
    --ub-chunks 4 --delta-rows 32 --delta-block-steps 8 --check
```

同一份权重下交替测量时，32 行比 16 行的请求时间中位数低 2.0%～6.2%。
八步预填充的递归核 UB 跨度从 17792 字节增加到 34432 字节。64 行更快，但要用 67712 字节。
输入范围、容量口径和复跑步骤见 [UB 实验记录](../../experiments/README.md)。

也可用 `--tile-ub-bytes` 给词表归约、缓存清零和 DeltaNet 递归核设定单核预算。
编译器按各自的候选顺序选择第一组可行参数。此时保留 `--ub-chunks` 和 `--delta-rows`
的默认值，可以独立调整 `--delta-block-steps`。其他核仍按原参数编译。

```bash
TL_ASCEND_UB_STRATEGY=inplace TILELANG_CACHE_DIR="$(mktemp -d)" \
    python -u models/qwen3_5/tilelang_backend/run_qwen.py "$qwen3_cache/weights" \
    --tile-ub-bytes 34816 --delta-block-steps 8 --check
```

此命令会打印命中的分块、UB 跨度和被拒绝的候选数。不同预算的结果见[第二轮实验](../../experiments/ROUND2.md)。

OM 导出、构建和 CPU／TileLang／OM 统一计时命令见[板端复跑指南](../../REPRODUCE.md#5-qwen35-动态-jit-与离线-om-对照)。
