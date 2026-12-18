# 在 OrangePi AIpro (20T) 上运行 Qwen2.5-0.5B-Instruct

本示例使用 batch size 1、KV cache 和贪心解码。默认由 CPU 处理提示词前缀，最后一个提示词
token 进入解码路径，预测第一个新 token。解码阶段的 Q/K/V、注意力输出、MLP
及词表投影全部使用现有 TileLang Cube GEMV。NPU 保留 FP16 权重，GEMV 使用
FP32 累加。默认由 CPU 执行 embedding、RMSNorm、RoPE、注意力、SwiGLU、KV cache
和 token 选择，并负责投影之间的张量传输。可分别开启 NPU 解码注意力和 NPU RMSNorm。

入口是 [`run_qwen.py`](run_qwen.py)。预填充注意力、解码算子、RoPE 和 KV 缓存在本目录，线性投影使用[共享 Cube 代码](../qwen_common/)。

## 运行

从仓库根目录执行。复用现有 310B1 环境，将额外 Python 依赖装入用户缓存。

```bash
source ascend310b/run_310b.sh
qwen_cache="$HOME/.cache/tilelang-qwen"
python -m pip install --target "$qwen_cache/deps" 'transformers==4.51.3' einops
export PYTHONPATH="$qwen_cache/deps:$PYTHONPATH"
export TILELANG_CACHE_DIR="$HOME/.cache/tilelang-310b1-ub/qwen25"
```

将 [官方 safetensors 权重和配置](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/main)
放入 `$qwen_cache/weights`。所需文件为 `config.json`、`tokenizer.json`、
`tokenizer_config.json`、`generation_config.json` 和 `model.safetensors`。

```bash
python -u models/qwen2_5/run_qwen.py "$qwen_cache/weights" --check
```

可用 `--prompt` 和 `--max-new-tokens` 指定输入和生成长度。`--check` 对比 CPU
FP32 参考路径的逐步贪心 token ID，并报告所有生成步中 logits 的最大绝对误差。
初次运行需要 JIT 编译，后续运行可以复用磁盘缓存。

要让编译器按 UB 预算选择词表归约的分块，运行下例。

```bash
TL_ASCEND_UB_STRATEGY=inplace TILELANG_CACHE_DIR="$(mktemp -d)" \
    python -u models/qwen2_5/run_qwen.py "$qwen_cache/weights" \
    --npu-embedding --npu-prefill-attention --vocab-ub-bytes 12608 --check
```

`--vocab-ub-bytes` 只限制最后一次词表归约，并开启 NPU 选词。预算以字节为单位，须为
64～196352 之间的 32 的倍数。该模型有 1187 条候选记录，上例按 297、297、297、296 条依次读取。
首阶段仍以 128 个词为一组。结果和边界检查见[第二轮实验](../../experiments/ROUND2.md)。

脚本分别报告模型加载、CPU 预填充、NPU 准备、首 token 和后续解码耗时。
首 token 和端到端生成耗时包含分词、预填充和本次命令的 NPU 准备，排除模型加载、
`--check` 的 CPU 参考推理和终端输出。对比稳态解码时可看后续步骤的平均耗时。

每层 MLP 的 gate/up 和注意力的 Q/K/V 各共享一次投影。NPU 预填充和解码
直接复用同一份打包的 FP16 QKV 权重。默认路径与 `--npu-attention` 路径均
执行 97 次 GEMV/token。开启 NPU 注意力后，QKV 结果在设备上切片，再交给
bias/RoPE 内核。CPU 预填充只生成 KV cache，跳过未使用的词表投影。

其余算子路径开关可通过 `python models/qwen2_5/run_qwen.py --help` 查看。
