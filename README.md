# TileLang Ascend 310B1 片上内存规划

《编译原理》课程项目，在 OrangePi AIpro 20T（Ascend 310B1）上改进 TileLang 的 TensorIR 片上静态内存规划。本次迁移固定了优化前的编译器与模型源码基线，来源为 `310B1-tilelang` 快照 `a550636d5356790adda4ecfb1230e34b03764d8a`。

| 路径 | 用途 |
|---|---|
| [`tilelang-ascend/`](tilelang-ascend/VENDORED_SOURCES.md) | 已适配 M300 的 TileLang、TVM 与第三方源码快照 |
| [`ascend310b/`](ascend310b/README.md) | 板端环境、独立算例、回归检查和适配排障记录 |
| [`models/qwen3_5/`](models/qwen3_5/README.md) | Qwen3.5 的手工 UB 复用算子、TileLang 推理及 OM 构建入口 |
| [`models/qwen2_5/`](models/qwen2_5/README.md) | Qwen2.5 推理回归和 Qwen3.5 使用的共享解码算子 |
| [`experiments/scripts/`](experiments/scripts/) | CPU、TileLang 与 OM 的计时和一致性验证入口 |

## 构建与验证

按[板端复跑指南](REPRODUCE.md)准备 CANN 9.0.0、构建 TileLang 和 TVM，再运行 310B1 向量加。指南也提供两代 Qwen 的权重准备、CPU 对照以及 Qwen3.5 的 JIT／OM 测量命令。

## 编译器入口

- [`AscendMemoryPlanning`](tilelang-ascend/src/transform/ascend_memory_planning.cc) 负责分配片上缓冲地址，后续在此对比优先复用、紧凑装箱和安全原地合并策略。
- [Ascend lowering 流水线](tilelang-ascend/tilelang/engine/phase.py)、[目标资源估算](tilelang-ascend/tilelang/carver/arch/ascend.py)和 [AscendC 代码生成](tilelang-ascend/src/target/codegen_ascend.cc)用于检查预算和地址映射的一致性。
- [内存规划回归](tilelang-ascend/testing/python/language/test_ascend_memory_planning.py)覆盖循环、分支和显式地址等场景。真实负载对照使用 Qwen3.5 的 `delta_output` 与 `residual_rmsnorm` 手工复用版本。
