# 基于到达定义的 TensorIR 临时缓冲区拆分与复用

**《编译原理》课程选题调研，2026-12-18。** 本地基线 `b9cc27d1`，目标为 OrangePi AIpro 上的 Ascend 310B1（M300）。比较的是每个内核在统一缓冲区（UB）内需要的最大地址跨度。默认编译预算为 **196352 B**，不代表芯片总内存或运行时实测用量。

后续进展见[第三轮实现与板端结果](../ROUND3.md)和[交互式地址对照](../round3/addresses.html)。[第四轮](../ROUND4.md)进一步研究广播消除和分块选择，附[交互实验页](../round4/explore.html)。[第五轮](../ROUND5.md)研究改写触发条件和末次读取同址复用，提供[编译器决策及真实模型对照](../round5/explore.html)。本文保留调研时的判断和手写对照。

**建议先验证 UB 临时变量拆分。** 第一轮人工拆分让 Qwen3.5 的一个内核少用 512 B。本次主机端对照发现，同样的思路还让一个融合量化形状从超限变为可行。两例沿用原有地址规划器。自动识别和改写仍是待实现的课程任务。

在分块、指令顺序、归约顺序和全局内存搬运不变的前提下，编译器能否识别程序员反复使用的暂存区，把互不依赖的值分开分配，让已有规划器找到更小的地址布局，甚至让原先超限的内核通过编译？

## 1. 为什么先做这个

### Qwen3.5 的门控计算为何需要拆分

[`delta_output`](../../models/qwen3_5/tilelang_backend/device_ops.py#L248-L289) 中，一个 512 B 的 `scratch` 先存平方和归约前的平方值，再存门控计算的临时值。后一次由 [`silu` 的第一条乘法](../../models/qwen3_5/tilelang_backend/device_ops.py#L17-L23)完整覆盖，毋须读取前一次的值。第一轮已经有[原核与人工拆分核的设备对照](../README.md#算子对照)。固定宽度 128、自动同步及 `compact`，两种写法的整个核分别需要 **2336 B 和 1824 B**，相差 512 B，下降 21.9%。

下表用半开地址区间重建人工拆分的实际布局。每列表示某条指令执行时必须保护的值，空白表示此刻不需要该位置的值。

| 人工拆分后的 UB 字节区间 | 第一次平方归约 | 将门控输入转为 FP32 | 计算门控负值 |
|---|---|---|---|
| [0, 512) | data | data | data |
| [512, 768) | half_ub | half_ub |  |
| [768, 1280) | scale | scale | **scratch** |
| [1280, 1792) | **square** | gate | gate |
| [1792, 1824) | rms | rms |  |

**为什么只改放置顺序无解？** 假设同一变量始终用同一个地址，同一指令的不同输入、输出都要保护，且不另做原地改写。第一次归约时，除 `gate` 外的五块两两冲突。门控类型转换时，除 `scratch` 外的五块两两冲突。计算门控负值时 `gate` 又与 `scratch` 冲突。这样原来的六块两两冲突，尽管没有一刻六块同时活跃，也至少需要 4 × 512 + 256 + 32 = 2336 B。

拆开两次定义后，早期的 `square` 可以与 `gate` 共址，晚期的 `scratch` 可以与 `scale` 共址。第一列必须同时保留 1824 B，表中布局达到了这个下界。单纯把生存期改成几段、仍强制一个变量始终用同一地址，在这个例子里做不到。这里验证的是单核容量，不能据此推出整个模型峰值下降或加速。

### 融合量化如何在固定分块下通过容量检查

第二轮[主扫描](../ROUND2.md#仓库示例与规划器)中，`compact` 和 `search` 都通过 214/248，`loop` 通过 220/248。再查原始记录，剩余 28 组有 25 组来自融合量化、2 组来自 LSTM、1 组是固定地址冲突。它们不代表真实模型的算子频率。

本次从主扫描选择 32 组对齐的 FP16 双轮扫描形状，使用[既有 M300 单向量映射](../scripts/bench_quant_loop.py#L29-L54)。把 [`tmp_fp32` 在第一阶段的转换和乘积](../../tilelang-ascend/examples/add_rms_norm_dynamic_quant/add_rms_norm_dynamic_quant.py#L184-L217)以及[第二阶段的转换](../../tilelang-ascend/examples/add_rms_norm_dynamic_quant/add_rms_norm_dynamic_quant.py#L298-L323)手工写成三个局部变量。改写仅发生在临时副本上。两边均调用原有 `loop` 规划策略。

| 输入 M×N | 分块 M×N | 原写法 | 手工拆分 | 结论 |
|---|---|---:|---:|---|
| 16×1024 | 16×512 | 110176 B | 104032 B | 均通过 |
| 16×1792 | 16×896 | 192928 B | 182176 B | 均通过 |
| **16×1920** | **16×960** | **下界 206368 B** | **194848 B** | **从超限 10016 B 到余量 1504 B** |
| 16×2048 | 16×1024 | 下界 219808 B | 下界 207520 B | 仍超限 |
| 32×1024 | 32×512 | 下界 219264 B | 下界 204928 B | 仍超限 |

M 取 16 或 32，分块列数从 128 到 1088，步长 64，N 为分块列数的两倍。原写法与归档的 32 项状态、规划跨度或尝试跨度、活跃下界一致。通过数由 **19 增至 20**，原先通过的 19 组全部变小，逐组降幅中位数 **5.57%**。余下 12 组的下界仍超限。超限值只在该策略的生存期约束下成立。

每组均在内存规划前检查 TIR。撤销两个新增逻辑名和分配，并规范化入口处无条件静态分配的声明顺序后，32 组计算主体均结构相等。新增通过的形状另经完整 lowering 生成 AscendC 源码，核对了规划地址和跨度。**本次只检查静态规划和生成的源码。** 未调用毕昇编译或运行设备，自动改写的正确性与性能仍需验证。详见[逐形状表](quant.csv)、[含地址的记录](quant.jsonl)与[核对汇总](evidence.json)。

## 2. 相关工作与项目边界

| 可借鉴的工作 | 证据与课程边界 |
|---|---|
| 到达定义、定义—使用链与变量重命名 | [Cornell 编译课程的 webs](https://www.cs.cornell.edu/courses/cs4120/2023sp/notes/reachdef/) 将一个变量的定义和使用按连通分量分开。[GCC 的 `-fweb`](https://gcc.gnu.org/onlinedocs/gcc/Optimize-Options.html#index-fweb) 为这些分量分配独立伪寄存器。本项目借用这种方法，重点处理 UB 的完整覆盖、别名和设备同步。 |
| 在片上存储中拆分生存期 | Li、Feng、Xue 在 [Compiler-Directed Scratchpad Memory Management via Graph Coloring，2009](https://cgi.cse.unsw.edu.au/~jingling/papers/taco09.pdf) 中已经讨论过聚合对象的生存期拆分与图着色，涉及片上、片外数据传输。本项目只选择旧值已经结束的定义边界，不插入额外复制或换出。 |
| 独立的 `tilelang-ascend` | 在 [ascendc_pto 的规划路径](https://github.com/tile-ai/tilelang-ascend/blob/72a7aa206631fe36978ce3469022996ae55ff783/src/transform/ascend_memory_planning.cc#L681-L716)，按缓冲区建立首末区间，进行线性扫描。[循环处理](https://github.com/tile-ai/tilelang-ascend/blob/72a7aa206631fe36978ce3469022996ae55ff783/src/transform/ascend_memory_planning.cc#L640-L676)会延长循环外定义且在循环内使用的值。当前仓库的[可选 UB 策略](../../tilelang-ascend/src/transform/ascend_memory_planning.cc#L999-L1044)也仍按变量汇总首末时刻。 |
| 原版 TileLang 原生 Ascend 950 | [BuildGenerations](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/ascend/transform/auto_schedule/buffer_alias_analysis.h#L881-L922) 已区分多次写入并检查覆盖范围，[CanAliasGenerations](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/ascend/transform/auto_schedule/buffer_lifetime_analysis.h#L252-L283) 已分析跨迭代兼容性。[地址分配](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/ascend/transform/merge_ub_allocations.cc#L310-L348)按物理存储对象写入偏移。本项目考虑在 310B1 的规划入口前分离可独立寻址的逻辑对象。 |
| 其他编译器的复用策略 | [AscendNPU IR PlanMemory](https://ascendnpu-ir.gitcode.com/en/developer_guide/features/PlanMemory/PlanMemory.html) 已考虑生存期、别名、原地操作和跨流水依赖成本。[Triton](https://github.com/triton-lang/triton/blob/20016b874e911b3ceaae826dc492e24b44f53dd6/lib/Analysis/Allocation.cpp#L451-L493) 汇总显式缓冲区、别名与工作区的活跃信息。[MLIR One-Shot Bufferize](https://mlir.llvm.org/docs/Bufferization/) 借助 SSA 使用链判断原地更新的合法性。无须把这些模块整体移植到 M300。 |
| 联合调度与分配 | Steiner 等的 [OLLA，2022 预印本](https://arxiv.org/abs/2210.12924) 联合优化训练中张量的生存期与位置。Li 等的 [COSMA，2023 预印本](https://arxiv.org/abs/2311.18246) 联合考虑调度、存储分配和替换以减少片外访问。它们的优化粒度和目标与单核 UB 不同。只用来界定相关工作，不拿跨设备数字作对照。 |

本次根据官方源码、课堂讲义和论文原文做定向调研，没有穷尽所有既有实现。另见[原版 TileLang 多级存储调研](tilelang-main-66134e0e.md)。

### 为什么要把正确性放在最前面

TileLang GPU 曾[尝试细化共享内存活跃分析](https://github.com/tile-ai/tilelang/pull/2185)，后因不安全复用和部分内核占用增加而[回退](https://github.com/tile-ai/tilelang/pull/2281)。原生 Ascend 还[修复过嵌套流水过早释放](https://github.com/tile-ai/tilelang/pull/3606)。这些记录说明必须独立验证“旧值不会再用”和“之前发出的读写已完成”。前者是数据流问题，后者是设备同步问题。

## 3. 最小可交付的编译优化

在 [`HoistIfThenElse` 之后、`AscendMemoryPlanning` 之前](../../tilelang-ascend/tilelang/engine/phase.py#L117-L138) 做一次受限 TIR 改写。第一版只处理 M300、自动同步、显式 UB 策略、大小静态已知的本地 `shared.ub`。保留开关和原路径作对照。

1. **提取读写与别名。** 记录每条语句的读取、可能写入和保证完整写入。复用 [`FullUBOperand` 和 `LoopOverwrite`](../../tilelang-ascend/src/transform/ascend_memory_planning.cc#L279-L327) 的物理大小、偏移、连续计数、输入别名等条件。补充 [`ascend_muls` 的立即数形式](../../tilelang-ascend/tilelang/language/ascend_tile.py#L1099-L1100)，覆盖 Qwen 的 `-1.0` 乘法。
2. **分析到达定义。** 只有明确整块覆盖且不读取旧值的写入才截断旧定义。遇到 `scratch = exp(scratch)` 应保留与当前值的联系。部分写、掩码写和读改写都不能单独作为切分点。若无法说明使用来自哪一次定义，维持同一个对象。
3. **拆分逻辑分配。** 把独立的定义—使用分量变成各自的 `Var` 和 `Allocate`，重定向访问指针并保持形状与类型元数据一致。先做直线代码，随后支持每轮先完整定义、没有跨轮读取旧值的简单定长串行循环。每个独立分量分配一个固定地址，不随运行时迭代次数增加分配。
4. **复用现有后端。** 使用原 `compact` 或 `loop` 放置新对象。对比原方案和候选，基线可行时拒绝跨度变大或无法验证的候选。继续用 [`AscendSyncInsert`](../../tilelang-ascend/src/transform/ascend_sync_insert.cc#L342-L392) 检查物理地址重叠，包括循环回边。不要吞掉与容量无关的编译错误。
5. **保守回退。** 第一期跳过地址固定、视图别名、指针逃逸、动态或零次循环、嵌套控制流、未知调用、物理填充未经证明及手动同步的对象。不改全局接口、不重排归约、不改变分块，也不在运行时插入额外内存复制。

### 可选的理论扩展

对读写集合和完整覆盖判定逐轮不变的正次数平坦循环，整块粒度的反向活跃传递可写为 `F(L) = USE ∪ (L − DEF)`。其中 USE 只计在本轮首次完整写之前需要的值，DEF 只计必然完整覆盖。直接展开集合式可得 `F(F(L)) = F(L)`。末轮从循环出口开始，前一轮从末轮的入口开始，再之前各轮的入口与前一轮相同。因而分析最后两轮即可覆盖所有轮的冲突。应逐条语句分别生成冲突对再取并集，同一指令的输入和输出都要保护。

对第二轮[生成的程序](../scripts/stress_ub_loops.py#L14-L56)做离线复核，2048 条记录包含 4132 个循环。以逐轮展开的参考函数为准，循环最多取一轮时有 718 条同时匹配入口活跃集、全部冲突对和字节下界，最多取两轮时为 2048 条。原 `loop` 的保守活跃下界有 1639 条高于展开参考值，仅 2 条最终跨度高于自身活跃下界。这个差距说明有改进分析精度的空间，不能把它直接当成可节省的字节数。这里复用了同一参考函数，尚未验证新的编译实现。上述推导不涵盖异步完成、迭代相关掩码、依赖距离变化或动态控制流。

## 4. 课程验收与可选扩展

| 需要回答的问题 | 对照与通过标准 |
|---|---|
| 新 Pass 是否确实改变了分析对象？ | 展示原始 TIR、到达定义与使用关系、改写后的 TIR 和物理地址。必须直接接收未手工拆分的源程序。 |
| 容量变化能否归因？ | 固定分块、同步开关、规划器和编译器版本，对比原程序、仅改进活跃判断且保留单地址、自动拆分、人工拆分。争取 Qwen 达到 1824 B，融合量化 16×1920、分块 16×960 通过 196352 B 检查。均为验收目标。 |
| 会不会误用旧值？ | 构造部分覆盖、读后写、原地累加、视图、固定地址、零次循环、跨迭代读取及上一轮 DMA 未完成的反例。新增同一轮多次写入的生成样本。独立检查每一对必须共存的值没有地址重叠。 |
| 设备行为如何？ | 复用[量化验证脚本](../scripts/bench_quant_loop.py)。原核可运行时与原核逐位比对。新通过的形状以同分块的手工拆分核为对照，另对 CPU 参考检查三个输出。先查 INT8、缩放因子与 FP16 加法结果，再看屏障与延迟。 |
| 代价是否值得？ | 分开报告规划时间、完整编译时间、设备延迟与覆盖率。相同二进制多次加载作噪声对照，交错计时、两次独立复测。即使没有提速，也能如实报告减少手改与从超预算到可编译的价值。 |

如果只能完成一个阶段，先交付直线代码改写、Qwen 原核的自动复现和反例测试。若要证明默认预算下的实用性，优先继续做到融合量化的循环版本。如果目标改为吞吐，另立 `Broadcast → Mul` 中间张量消除，先测手工变体。若目标改为编译时间，可研究从 TIR 提取必然共存的空间下界，替代[第二轮手写的单块公式](../scripts/bench_selection.py#L12-L30)。第二轮报告的 [52.53% 降幅](../ROUND2.md#自动选块要付出多少编译时间)仅针对选定候选集的主机选块时间。完整跨层联合求解和重做通用装箱器不列入本次课程交付。

## 5. 如何复核

### 直接检查随附数据

从仓库根目录运行以下命令。只需 Python 标准库，无需安装 TileLang 或连接开发板。

```bash
python experiments/scripts/audit_ub_split.py
```

[复核脚本](../scripts/audit_ub_split.py)检查[量化记录](quant.jsonl)中的算子源文件摘要、32 组参数、TIR 比较标记、物理对齐和地址跨度，逐行对照 [CSV](quant.csv)，重算[汇总](evidence.json)中的量化指标并检查 Qwen 地址表。记录中的 `buffers` 用 `[起始字节偏移, 物理字节数]` 表示一块分配。CSV 的 `bound_B` 是规划器使用的同时活跃下界。容量超限时没有可用布局，`span_B` 留空。

### 重跑 32 组量化对照

按[复跑指南](../../REPRODUCE.md)构建 M300 的 TileLang 和 TVM 环境。以下命令使用[主机端对照脚本](../scripts/probe_ub_split.py)重做 TIR 结构检查和地址规划，核对新增通过形状的 AscendC 源码摘要。脚本在临时目录生成算子副本，复跑记录写入新目录。

```bash
source ascend310b/run_310b.sh
export TL_PLATFORM=M300 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$PWD/models:$PWD/experiments/scripts:$PYTHONPATH"
export LD_LIBRARY_PATH="$PWD/tilelang-ascend/build/tvm:${LD_LIBRARY_PATH:-}"
unset TL_ASCEND_UB_STRATEGY TILELANG_LIBRARY_PATH
mkdir -p experiments/output
out=$(mktemp -d experiments/output/ub-split.XXXXXXXX)
python experiments/scripts/probe_ub_split.py "$out/quant.jsonl"
python experiments/scripts/audit_ub_split.py --replay "$out/quant.jsonl"
```

### 可选的历史记录核对

如已保存[首轮算子记录](../README.md#压力实验与算子)和[第二轮扫描与循环记录](../ROUND2.md)，可进一步核对两个 Qwen 内核、248 组扫描和 2048 个合成程序。三个参数依次为 `bench_ub.py` 的布局记录、`scan_ub.py` 的主扫描记录、`stress_ub_loops.py` 的循环记录。用本地记录的实际路径替换下列示例。原始实验档案未纳入版本控制。

```bash
python experiments/scripts/audit_ub_split.py --archives \
    experiments/output/ub01/verified-device.jsonl \
    experiments/output/ub02/planner-final/scan-final.jsonl \
    experiments/output/ub02/loop-traces.jsonl
```
