# TileLang Ascend 310B1 片上内存规划

《编译原理》课程项目，在 OrangePi AIpro 20T（Ascend 310B1）上改进 TileLang 的 TensorIR 片上静态内存规划。本次迁移固定了优化前的编译器与模型源码基线，来源为 `310B1-tilelang` 快照 `a550636d5356790adda4ecfb1230e34b03764d8a`。

| 路径 | 用途 |
|---|---|
| [`tilelang-ascend/`](tilelang-ascend/VENDORED_SOURCES.md) | 已适配 M300 的 TileLang、TVM 与第三方源码快照 |
| [`ascend310b/`](ascend310b/README.md) | 板端环境、独立算例、回归检查和适配排障记录 |
| [`models/qwen3_5/`](models/qwen3_5/README.md) | Qwen3.5 的手工 UB 复用算子、TileLang 推理及 OM 构建入口 |
| [`models/qwen2_5/`](models/qwen2_5/README.md) | Qwen2.5 推理回归和 Qwen3.5 使用的共享解码算子 |
| [`models/ub_transfer/`](models/ub_transfer/README.md) | BERT-Tiny 双向编码器、ResNet-18 图像分类及共享分类头 |
| [`experiments/`](experiments/README.md) | UB 策略、真机结果和复跑命令，以及 [CPU、TileLang 与 OM 的计时脚本](experiments/scripts/) |

## 构建与验证

按[板端复跑指南](REPRODUCE.md)准备 CANN 9.0.0、构建 TileLang 和 TVM，再运行 310B1 向量加。指南也提供两代 Qwen 的权重准备、CPU 对照以及 Qwen3.5 的 JIT／OM 测量命令。

## UB 实验

UB（Unified Buffer）是向量计算使用的片上缓冲区。规划器要决定每个临时张量放在哪里，以及哪段地址可以在不同时间重复使用。

[首轮记录](experiments/README.md)包括 20600 个合成布局的编译测试、27 组算例和两代 Qwen 的真机对照。实验选项默认关闭。

- `search` 在编译预算内放下了 20490 个合成布局。额外启用[关键路径搜索](tilelang-ascend/src/transform/common/ascend_ub_path.h)后，剩余 110 个也找到了可行布局。测试集包含开发样本，不能据此保证任意程序都能找到解。
- 向量加通过原地合并把每行 128 列时的分块上限从 127 行提高到 191 行。
- Qwen3.5 配合缓存清零和词表选择分块，将默认请求的最大单核 UB 地址跨度从 65792 降至 17664 字节。若同时考虑请求时间，可参照[模型示例](models/qwen3_5/README.md#编译优化对照)试用四分块、32 行、八步预填充。

[第二轮记录](experiments/ROUND2.md)把规划器应用到[双向编码器和卷积网络](models/ub_transfer)，并把[按预算选择分块](tilelang-ascend/tilelang/engine/ascend_ub.py)接入两代 Qwen。以下为真实请求中最大的单核 UB 地址跨度，单位是字节。延迟和输出精度单独测量。

| 模型 | 原始线性布局 | 只改地址 | 再允许调整分块 |
|---|---:|---:|---:|
| BERT-Tiny | 20480 | 6144 | 5120 |
| ResNet-18 | 110592 | 40960 | 1792 |
| Qwen2.5-0.5B-Instruct | 38016 | 38016 | 12608 |
| Qwen3.5-0.8B | 65792 | 65792 | 14400 |

若同时考虑延迟，建议从[报告列出的四组配置](experiments/ROUND2.md#主要结果)开始。比如 ResNet-18 在 40960 字节内放宽部分批归一化分块，比相同峰值下固定 8 行快约 4%～5%。压到 1792 字节时，延迟增加约一半。仅调整内核布局的计时更容易受[加载实例](experiments/ROUND2.md#同一份编译文件多次加载)影响。

[复跑脚本](experiments/scripts/run_round2.sh)可以生成交互式地址对照页。另有[循环生存期与规划器对照](experiments/ROUND2.md#仓库示例与规划器)，覆盖实际算例的容量限制、相同输入的分配稳定性和设备同步。

## 课程选题调研

[TileLang 主线调研](experiments/research/tilelang-main-66134e0e.md)比较 GPU 和 Ascend 950 的存储规划。[310B1 选题报告](experiments/research/README.md)考察如何用到达定义分析拆分同一 UB 临时变量中的独立值，复用已有地址规划器。原始的[32 组手写对照](experiments/research/quant.csv)可用 `python -S experiments/scripts/audit_ub_split.py` 离线核对。

## 第三轮 · 按独立定义拆分 UB 临时变量

[第三轮报告](experiments/ROUND3.md) · [交互式地址对照](experiments/round3/addresses.html) · [编译开关与适用条件](experiments/round3/pass-design.md) · [C++ 实现](tilelang-ascend/src/transform/common/ascend_ub_split.h)

- Qwen3.5 原始 `delta_output` 的 UB 跨度由 2336 B 降到 1824 B。完整 0.8B 解码器的三条请求中，58 个生成词元、全部 logits 和有效缓存逐字节相同。
- 融合加法、RMSNorm 和 INT8 动态量化在 16×2048 输入、16×1024 分块下，从 219808 B 的原规划下界降至 187040 B。新方案满足 196352 B 编译预算，已通过 310B1 板端对照。
- 同一组 248 个原始示例配置通过数从 220 增至 227。收益集中在融合量化。开关默认关闭。用 `python -S experiments/scripts/audit_round3.py --all` 可以离线复核第三轮的布局、测量记录和两张交互图。
- [分块对照](experiments/ROUND3.md#阶段五--拆开地址以后怎样使用多出来的空间)采用原广播实现。相对原方案，拆分后保留归约宽度、增加行数让 6 个形状的设备耗时降低 0.57% 至 1.43%，输出逐字节相同。直接加宽时 8 个形状都变慢。
- [独立的广播优化](experiments/round3/broadcast.md)将满足条件的 FP32 广播改为按行复制或填充。保持原分块和地址，9 个融合量化形状的设备耗时下降 **71.88% 至 92.06%**。可在[交互式耗时对照](experiments/round3/latency.html)中分别查看广播、拆分和分块的影响。

## 第四轮 · 消除广播矩阵并按代价选择分块

[第四轮报告](experiments/ROUND4.md) · [交互查看活跃区间和耗时](experiments/round4/explore.html) · [改写条件](experiments/round4/pass-design.md) · [编译器实现](tilelang-ascend/src/transform/common/ascend_ub_broadcast_fusion.h)

- 第三轮已经把 16×2048 融合量化的 UB 地址跨度压到当时的活跃下界 187040 B。保持 16×1024 分块，证明广播完整覆盖后降至 170656 B，再让乘法直接读取紧凑向量，降至 149504 B。
- LSTM 向量阶段通过拆分逐元素定义把地址跨度从 40H 降到 32H 字节。原始 248 组样本中，满足预算的配置从 227 个增加到 233 个，新增四个融合量化和两个 LSTM 配置。
- H 为 5120、6080 的 LSTM 由半行改为整行后，和第三轮相同输入、相同接口的单次启动对照相比，四组设备耗时下降 **14.03% 至 24.73%**。原本能运行整行的较小形状没有稳定提速。
- [按工作量排列量化分块](experiments/scripts/select_round4.py)，再由编译器验证容量。6 个独立输入有 5 个选中实测候选中最快的分块。和同样选块的第三轮相比，轴 0 融合在其中 5 个输入上缩短设备时间 1.43% 到 7.09%，另一个输入的收益无法确认。改变列宽会改变归约次序。
- 73 个原模型特化没有命中新增改写。[显式插入动态量化](experiments/scripts/qwen_round4.py)后，Qwen2.5 和 Qwen3.5 共 48 层的两种量化路径逐层一致，末 8 个位置的 logits 也逐字节一致。仅量化算子在 NPU 上执行，未测整模型加速。
- 融合量化、LSTM 和 RMSNorm 共 3737 组输入在保持归约顺序的板端对照中逐字节一致。三项新优化默认关闭。还修复了 M300 连续 FP32 短拷贝丢失尾部的问题，切换模板时请使用新 JIT 缓存。
- 用 `python -S experiments/scripts/audit_round4.py --all` 可以离线核对第四轮的地址、输出摘要、编译开销、设备计时、分块选择和交互页。

## 第五轮 · 按 UB 压力选择改写和分块

[第五轮报告](experiments/ROUND5.md) · [交互查看分块、地址和 BERT-Tiny](experiments/round5/explore.html) · [编译器设计](experiments/round5/pass-design.md) · [原始记录与复跑](experiments/round5/README.md)

- 在 M300 的 [AscendMemoryPlanning](tilelang-ascend/src/transform/ascend_memory_planning.cc) 中增加可选控制器。[入口](tilelang-ascend/tilelang/engine/ascend_ub.py) `m300_ub_policy("capacity")` 仅在预算不足时启动额外改写。`m300_ub_policy("balanced")` 还会筛选循环内广播，并在需要时尝试受保护的末次读取同址复用。原有默认策略不变。
- 在 48 个新输入的 100 个分块中，第三轮可容纳 79 个，第四轮全开和两种控制器均可容纳 92 个。另在 227 个原本可行的旧算例上，`balanced` 将第四轮的额外地址规划由 165 次减至 6 次，规划耗时按输入取中位数下降 5.91%，合计下降 27.94%。
- 在保持归约顺序的 42 个输入上，`balanced` 相对第四轮全开的设备耗时中位数下降 **2.22%**。相对第三轮，21 个程序相同，20 个两次都更快，1 个慢了 2.82%。4242 组输入与种子组合中，设备版本逐字节一致。另 6 个可变列宽的输入需显式允许改变数值顺序。
- [32 个补充输入](experiments/round5/split-protocol.md)把定义拆分与后续乘法融合分开计时。主批次曾观察到只拆分广播定义有益。独立验证中，未通过筛选的 16 项只有 11 项两次均快，还有 3 项回退超过 1%。据此保留原判据。
- BERT-Tiny 编码器的偏置加 GELU 可在六个读写交接点复用中间值。单行 512 列的跨度从 6144 B 降至 5120 B。另测显式合并 32 行的版本，在默认预算 196352 B 下把整块需求从 196608 B 降到 163840 B，代价是两层合计预存 128 KiB 扩展偏置。
- 同一多行接口下，相比第三轮退回每块 16 行，`balanced` 允许每块处理 32 行，GELU 设备时间中位数下降 **27.56%**。2077 组完整设备输出与原模型相同。11 个整模型请求的配对时间变化中位数为 −0.04%，未观察到稳定的额外整模型加速。
- [修复 JIT 适配器修改共享下标的问题](experiments/round5/cache.md)。可用 `python -S experiments/scripts/audit_round5.py --all` 离线重建各组数据和配对比较，核对 239070 条设备任务。

## 编译器入口

- [`AscendMemoryPlanning`](tilelang-ascend/src/transform/ascend_memory_planning.cc) 负责分配片上缓冲地址。原有自动规划已修正同一时刻首次使用的缓冲区排序。可用 `tl.ascend_ub_strategy` 选择优先复用、紧凑装箱、限次搜索或受限原地合并，详见 [UB 实验记录](experiments/README.md)。
- [Ascend lowering 流水线](tilelang-ascend/tilelang/engine/phase.py)、[目标资源估算](tilelang-ascend/tilelang/carver/arch/ascend.py)和 [AscendC 代码生成](tilelang-ascend/src/target/codegen_ascend.cc)用于检查预算和地址映射的一致性。
- [原有内存规划回归](tilelang-ascend/testing/python/language/test_ascend_memory_planning.py)和 [UB 策略测试](tilelang-ascend/testing/python/language/test_ascend_ub_strategy.py)覆盖循环、分支、同步、显式地址及原地合并。真实负载包含两代 Qwen 的注意力、归一化、门控和递归状态更新。
