# 第三轮实验 · 基于到达定义的 UB 临时缓冲区拆分

2026-12-18，OrangePi AIpro 20T，Ascend 310B1，M300，CANN 9.0.0。基线为 [调研](research/README.md) 提交 `189f0002`。本轮直接编译原算子，自动识别完整写入和后续使用，交给原有 `compact` 规划器分配地址。开关默认关闭。详见 [Pass 设计与开关](round3/pass-design.md)。

## 阶段一 · Qwen3.5 直线代码

[原始 delta_output](../models/qwen3_5/tilelang_backend/device_ops.py#L248-L289) 保留 `split_scratch=False`。对相同的 16 个头、宽度 128、输入打包长度 8320、ε = 1e−6 和自动同步配置，仅改变编译开关。另编译已有的手写变体作为对照。三种实现均在 310B1 上运行。

| 版本 | UB 地址跨度 | 平方临时区起点 | 门控临时区起点 | 源码中的 PipeBarrier / SetFlag |
|---|---:|---:|---:|---:|
| 原程序 | 2336 B | 1280 | 1280 | 19 / 3 |
| 原程序 + 自动拆分 | **1824 B** | 1280 | 768 | 20 / 3 |
| 手工拆分 | 1824 B | 1280 | 768 | 20 / 3 |

自动版少用 512 B（21.9%），达到[该算例的共存下界](research/README.md#qwen35-的门控计算为何需要拆分)。一个临时变量按两次完整定义拆开，分别与 `gate`、`scale` 共址。指数和加法仍原地更新门控阶段的值。逆替换后 TIR 主体结构与原程序相同。生成源码中的 UB 初始化大小和各变量地址与规划结果相符。自动版多一处向量同步，不能用容量变化推算速度。

[板端记录](round3/qwen.jsonl) 中 101 组输入（种子 0 至 100）三种版本输出逐字节一致，和 CPU 参考的最大绝对误差为 0.00048828125。记录也保留了编译库、生成源码、设备二进制和输出的 SHA-256。各自重复 51 次的规划耗时中位数为原版 396 µs、自动版 1292 µs、手工版 380 µs。这批测试有并发编译负载，首次 JIT 和主机计时仅反映本次运行。开发板在实验前后均报告 `Alarm`，与[此前记录](../ascend310b/docs/01-环境说明.md)一致。

## 复跑

先按[环境指南](../REPRODUCE.md#3-构建-tilelang-并验证-npu)完成一次构建。以下命令在仓库根目录执行，每次使用新的输出目录和 JIT 缓存。

```bash
source ascend310b/run_310b.sh
export TL_PLATFORM=M300 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH="$PWD/models:$PWD/experiments/scripts:$PYTHONPATH"
export LD_LIBRARY_PATH="$PWD/tilelang-ascend/build/tvm:${LD_LIBRARY_PATH:-}"
unset TL_ASCEND_UB_STRATEGY TILELANG_LIBRARY_PATH
cmake --build tilelang-ascend/build -j2 --target tilelang tilelang_module
mkdir -p experiments/output
out=$(mktemp -d experiments/output/ub03.XXXXXXXX)
export TILELANG_CACHE_DIR="$PWD/$out/jit"
td=tilelang-ascend/testing/python/language
python -m pytest -q "$td"/test_ascend_{ub_split,ub_strategy}.py
python experiments/scripts/bench_ub_split.py "$out/qwen.jsonl" --seeds 101
```
