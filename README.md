# TileLang Ascend 310B1 片上内存规划

《编译原理》课程项目，在 OrangePi AIpro 20T（Ascend 310B1）上改进 TileLang 的 TensorIR 片上静态内存规划。本次迁移固定了优化前的编译器与模型源码基线，来源为 `310B1-tilelang` 快照 `a550636d5356790adda4ecfb1230e34b03764d8a`。

| 路径 | 用途 |
|---|---|
| [`tilelang-ascend/`](tilelang-ascend/VENDORED_SOURCES.md) | 已适配 M300 的 TileLang、TVM 与第三方源码快照 |
| [`ascend310b/`](ascend310b/README.md) | 板端环境、独立算例、回归检查和适配排障记录 |
| [`models/qwen3_5/`](models/qwen3_5/README.md) | Qwen3.5 的手工 UB 复用算子、TileLang 推理及 OM 构建入口 |
| [`models/qwen2_5/`](models/qwen2_5/README.md) | Qwen2.5 推理回归和 Qwen3.5 使用的共享解码算子 |
| [`experiments/`](experiments/README.md) | UB 策略、真机结果和复跑命令，以及 [CPU、TileLang 与 OM 的计时脚本](experiments/scripts/) |

## 构建与验证

按[板端复跑指南](REPRODUCE.md)准备 CANN 9.0.0、构建 TileLang 和 TVM，再运行 310B1 向量加。指南也提供两代 Qwen 的权重准备、CPU 对照以及 Qwen3.5 的 JIT／OM 测量命令。

## UB 实验

UB（Unified Buffer）是向量计算使用的片上缓冲区。规划器要决定每个临时张量放在哪里，以及哪段地址可以在不同时间重复使用。

[实验记录与复跑命令](experiments/README.md)包括 20600 个合成布局的编译测试、27 组算例和两代 Qwen 的真机对照。实验选项默认关闭。

- `search` 在编译预算内放下了 20490 个合成布局。额外启用[关键路径搜索](tilelang-ascend/src/transform/common/ascend_ub_path.h)后，剩余 110 个也找到了可行布局。测试集包含开发样本，不能据此保证任意程序都能找到解。
- 向量加通过原地合并把每行 128 列时的分块上限从 127 行提高到 191 行。
- Qwen3.5 配合缓存清零和词表选择分块，将默认请求的最大单核 UB 地址跨度从 65792 降至 17664 字节。若同时考虑请求时间，可参照[模型示例](models/qwen3_5/README.md#编译优化对照)试用四分块、32 行、八步预填充。

## 编译器入口

- [`AscendMemoryPlanning`](tilelang-ascend/src/transform/ascend_memory_planning.cc) 负责分配片上缓冲地址。默认设置沿用原有规划。可用 `tl.ascend_ub_strategy` 选择优先复用、紧凑装箱、限次搜索或受限原地合并，详见 [UB 实验记录](experiments/README.md)。
- [Ascend lowering 流水线](tilelang-ascend/tilelang/engine/phase.py)、[目标资源估算](tilelang-ascend/tilelang/carver/arch/ascend.py)和 [AscendC 代码生成](tilelang-ascend/src/target/codegen_ascend.cc)用于检查预算和地址映射的一致性。
- [原有内存规划回归](tilelang-ascend/testing/python/language/test_ascend_memory_planning.py)和 [UB 策略测试](tilelang-ascend/testing/python/language/test_ascend_ub_strategy.py)覆盖循环、分支、同步、显式地址及原地合并。真实负载包含两代 Qwen 的注意力、归一化、门控和递归状态更新。
