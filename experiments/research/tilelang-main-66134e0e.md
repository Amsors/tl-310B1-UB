# TileLang 主线如何规划不同存储层次的空间

调研于 2026-12-18，固定在 [tile-ai/tilelang 的 main 快照 66134e0e](https://github.com/tile-ai/tilelang/commit/66134e0e2dd8b3b03f62b454f4d98403036c3dcf)。本地对照为 310B1 仓库的 `b9cc27d1`。核查范围包括源码、文档、合并记录和测试断言。未编译上游或在 950 上运行性能测试。与本地实验的进一步比较见[课程选题调研](README.md)。

**结论**　主线已在多个物理存储池内自动复用空间，也会在流水排程时同时考虑多个池的容量。程序通常先指定分块、数据经过哪些层和主要拷贝。未在查阅的默认流程里找到一个求解器同时决定任意张量的层次归属、分块、流水排程和每个缓冲区的字节地址。[上游编程分工](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/tilelang/ascend/README.md#L211-L226) · [主线支持矩阵](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/README.md#L119-L131) · [原生 Ascend 950 合入记录](https://github.com/tile-ai/tilelang/pull/3308)

## 先拆开三个问题

| 要决定什么 | 例子 | 主线的处理方式 |
|---|---|---|
| 一个分块放在哪层，何时搬运 | GM 到 L1，计算后从 L0C 经 UB 写回 | 算子给出主要分块和数据流。编译器展开硬件操作、安排流水和同步。[Ascend GEMM](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/examples/ascend/example_gemm.py#L63-L79) |
| 一个缓冲区内的元素怎样排 | GPU 共享内存的 swizzle，Ascend 的 ND 到 NZ 转换 | 根据指令、访问方式和布局约束推导索引映射。这会影响物理大小、对齐和访存效率。[CUDA MMA](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/tilelang/cuda/op/gemm/gemm_mma.py#L42-L66) · [Ascend 转换](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/tilelang/ascend/pipeline.py#L93-L111) |
| 多个缓冲区怎样共用容量 | 生存期错开的临时量能否重用一段字节 | 对每个物理池分别求地址。GPU 共享内存和 Ascend 片上存储采用不同算法。[GPU 放置](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/transform/merge_shared_memory_allocations.cc#L983-L1039) · [Ascend 分池](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/ascend/transform/merge_ub_common.h#L544-L598) |

## Ascend 950 如何实现

主线原生 `target="ascend"` 面向 950。本仓库使用独立的 `tilelang-ascend` 代码适配 310B1/M300，存储作用域和容量不能直接套用。下表来自主线的[目标常量](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/ascend/target_utils.h#L17-L28)、[分池规则](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/ascend/transform/onchip_memory_limits.h#L55-L94)和[地址注解](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/tilelang/ascend/language/annotations.py#L22-L33)。

| 950 存储池 | 默认可用容量 | 起始地址对齐 | 自动规划的要点 |
|---|---:|---:|---|
| UB，`shared` / `shared.dyn` | 248 KiB | 32 B | 物理 256 KiB，默认预留 8 KiB。使用 SIMT_VF 再扣 32 KiB。部分预留可由编译选项释放 |
| L1 | 512 KiB | 512 B | 单独复用与校验 |
| L0A、L0B | 各 64 KiB | 512 B | 两个独立池，空闲容量不能互借 |
| L0C | 256 KiB | 1024 B | 单独复用与校验 |
| SS | 3 KiB | 32 B | 顺序放置，跳过自动生存期复用，由代码生成阶段单独校验 |

两个向量核的私有 UB 可以有相同的数值地址。公共分配要在两边各留一份前缀，之后分别规划私有部分，最终按较大的一侧检查容量。[UB 分区实现](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/ascend/transform/merge_ub_allocations.cc#L602-L653) · [SS 校验分工](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/ascend/transform/merge_ub_common.h#L221-L232)

### 1. 排程时先估算各池的压力

[默认开启自动调度](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/tilelang/ascend/pipeline.py#L20-L34)。完成布局推导和填充后，依次分配计算核心、标记可轮换的缓冲区、估算延迟、排程、插入同步并物化多份缓冲区。[编译顺序](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/tilelang/ascend/pipeline.py#L93-L130)

对流水循环，调度器给[各物理池分别设置预算](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/ascend/transform/auto_schedule.cc#L1614-L1642)，[扣除固定用量](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/ascend/transform/auto_schedule.cc#L1049-L1081)。Z3 在依赖、资源和各池预算下，搜索可行的最小启动间隔，也就是相邻两次迭代启动之间的周期数。对每个池，需要自动决定副本数的缓冲区满足以下约束。[目标](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/tilelang/ascend/transform/z3_scheduler.py#L276-L309) · [约束](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/tilelang/ascend/transform/z3_scheduler.py#L461-L485)

```text
1 ≤ 每个缓冲区的副本数 ≤ num_stages
Σ (缓冲区单份字节数 × 副本数) ≤ 该池剩余预算
```

这里并未求字节偏移。源码明确指出，局部调度估算没有完整建模后续存储复用，多个独立调度区域合并时也可能超限。[调度器中的限制说明](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/ascend/transform/auto_schedule.cc#L226-L239)

### 2. 先证明能否共享，再计算地址

自动路径在插入同步时收集[按物理存储划分的读取、写入和保证写入区域](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/ascend/transform/auto_schedule/buffer_alias_analysis.h#L329-L369)，结合[确定的执行先后、分支互斥和跨迭代依赖](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/ascend/transform/auto_schedule/buffer_alias_analysis.h#L555-L587)，生成[允许共用存储的缓冲区对](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/ascend/transform/insert_sync.cc#L3418-L3423)。关闭自动调度时，则由 `InferBufferAliases` 在[地址合并前](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/tilelang/ascend/pipeline.py#L189-L198)根据各流水线内部顺序、匹配的标志、屏障和循环回边[重建依赖图](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/ascend/transform/infer_buffer_aliases.cc#L1210-L1219)。

例如，DMA 还在从 A 读数据时，另一条流水线不能仅凭源码顺序就把 B 写入 A 原来的空间。[手动同步单测](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/testing/ascend/transform/test_ascend_buffer_aliases.py#L37-L52)要求能证明 DMA 完成。上游还修复过只分析内层循环、遗漏外层仍需读取的值的问题。[PR #3606](https://github.com/tile-ai/tilelang/pull/3606)

### 3. 每个池内按冲突图贪心分组

`MergeUBAllocations` 的名字只写了 UB，实际会遍历多个存储池。在有复用信息、未固定地址、大小静态可知的常规情况下，按以下步骤布局。

1. 每个物理缓冲区作为一个顶点。没有证明两者可以共用，就在[冲突图](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/ascend/transform/merge_ub_allocations.cc#L240-L259)中连边。
2. 用类似 DSATUR 的贪心顺序选点。优先处理已用邻接组数多的顶点，再按冲突度、大小、对齐和稳定序号打破平局。逐一试放到兼容组或新组，选当前对齐后总跨度最小的方案。[选点和试放](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/ascend/transform/merge_ub_allocations.cc#L124-L233)
3. 每组所有成员两两兼容，同组共用起始地址，组大小和对齐取各成员最大值。各组按对齐和大小排序后依次排布。符号大小的分配追加到静态区之后。[组间布局](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/ascend/transform/merge_ub_allocations.cc#L78-L105) · [字节偏移](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/ascend/transform/merge_ub_allocations.cc#L310-L348)

如使用 `T.annotate_buffer_addresses`，还要显式固定副本数，哪怕只有一份。受影响的池中，其余分配按第一个对齐空隙放置，该池不再根据生存期复用空间。即便两个对象分时使用，也不允许指定重叠地址。[接口约束](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/tilelang/ascend/language/annotations.py#L53-L71) · [PR #3607](https://github.com/tile-ai/tilelang/pull/3607)

### 4. 对最终占用做物理容量校验

合并后的跨度决定是否通过，单个分配也要检查。静态大小直接比较。符号大小只在能证明超限或仅静态区就已超限时拒绝。`T.annotate_unlimit_memory` 只放宽调度阶段的限制。[容量检查](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/ascend/transform/merge_ub_common.h#L214-L257) · [覆盖五个池的测试](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/testing/ascend/transform/test_ascend_merge_ub_capacity.py#L18-L25) · [放宽调度预算的测试](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/testing/ascend/transform/test_ascend_merge_ub_capacity.py#L146-L158)

两个上游例子说明局部预算与最终容量为何要分开。

- **相加会高估。** 两个 128 KiB 的 UB 缓冲区错时使用。自动调度集成测试检查合并后只有 131072 B，另一条测试检查关闭复用后需要 256 KiB，超过默认 248 KiB。这是上游的 lowering 测试断言。[集成测试](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/testing/ascend/auto_schedule/test_reuse_integration.py#L33-L69) · [开关对照](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/testing/ascend/transform/test_ascend_merge_ub_capacity.py#L80-L85)
- **分开看会低估。** 两个独立流水循环各自选择两份 32 KiB 的 L0A 分块。各自恰好用完 64 KiB，若最终需共存则合计 128 KiB。上游为此增加了编译期容量诊断。该检查会报告超限，没有在这里自动改分块并重新排程。[PR #3655](https://github.com/tile-ai/tilelang/pull/3655)

## GPU 端的实现

| 对象 | 主线怎么做 |
|---|---|
| CUDA 共享内存、ROCm LDS | [CUDA](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/tilelang/cuda/pipeline.py#L261-L266) 和 [ROCm](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/tilelang/rocm/pipeline.py#L89-L92) 都调用 `MergeSharedMemoryAllocations`。对已知大小的分配，按生存区间起点扫描，释放已结束区间，优先取满足对齐的最合适空洞，必要时扩展尾部或追加。新产生的对齐空隙还能再用。[线性扫描](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/transform/merge_shared_memory_allocations.cc#L983-L1039) |
| GPU 的动态与静态共享内存 | `shared.dyn` 中的常量大小也能复用。符号大小在静态区后顺排。静态 `shared` 的合并受 `tirx.merge_static_smem` 控制，默认关闭。`tl.disable_shared_memory_reuse` 可保留合并但关闭生存期复用。[大小处理](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/transform/merge_shared_memory_allocations.cc#L1417-L1469) · [开关](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/transform/merge_shared_memory_allocations.cc#L1603-L1633) · [配置说明](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/tilelang/transform/pass_config.py#L244-L251) |
| Blackwell TMEM | 按列宽从大到小尝试合并，只有能减少分配列数才合并。例如 384 列加三块各 4 列，逻辑共 396 列，分别按硬件粒度取整要 608 列，合并后 512 列可容纳。源码明确保留了后续按生存期复用这些列的改进方向。[TMEM 规划](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/cuda/transform/lower_shared_tmem.cc#L189-L224) |
| 寄存器与线程片段 | TileLang 推导线程与数据的映射，并会比较候选布局的成本。通用 `StorageRewrite` 关闭了自身的常规复用，把物理寄存器复用留给 NVCC 等后端。[布局推导](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/transform/layout_inference/layout_inference.cc#L607-L624) · [候选成本](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/transform/layout_inference/layout_inference.cc#L1459-L1488) · [后端分工](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/transform/storage_rewrite.cc#L1931-L1949) |
| 全局工作区 | 查到的 `HoistGlobalBufferAllocations` 将全局缓冲区分配提到宿主主块。这一步没有和共享内存合并成统一的地址池。[提升分配](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/src/transform/hoist_global_buffer_allocations.cc#L24-L55) |

## 为什么没有看到统一的跨层求解

上游文档明确把主要搬运路径和分块交给算子作者，提供 [autotune 候选接口](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/tilelang/autotuner/tuner.py#L1354-L1375)，按[实测延迟选优](https://github.com/tile-ai/tilelang/blob/66134e0e2dd8b3b03f62b454f4d98403036c3dcf/tilelang/autotuner/tuner.py#L1015-L1024)。物理池的地址和约束各自独立，调度、复用证明、地址放置也由不同阶段处理。GPU 也曾回退一版细化生存期的规划器，原因包括不安全复用及部分已有核占用增加。[PR #2281](https://github.com/tile-ai/tilelang/pull/2281)

据此推断，要自动改层次归属，就需要重写搬运、同步和某些指令的布局，再权衡流水并行度与峰值占用。这比在固定数据流下排地址多出一组选择。没有查到维护者对“为何不做全局联合求解”的统一说明，不能把这一推断当成官方结论。

## 与 310B1 两轮实验的关系

**可验证的算法差别。** 假定同一池、32 B 对齐、静态大小、无固定地址。第一阶段只用 A，结束后第二阶段同时用 B 和 C。A 可以分别与 B、C 复用，B 与 C 必须分开。

| 方案 | 第一阶段 | 第二阶段 | 最小跨度 |
|---|---|---|---:|
| 同组共用基址 | A 占 [0, 128) | B 占 [0, 64)，C 占 [128, 192) | 192 KiB |
| 按字节区间放置 | A 占 [0, 128) | B 占 [0, 64)，C 占 [64, 128) | 128 KiB |

表中位置以 KiB 为单位。共用基址的规则使 A 最多与 B、C 之一同组，另一组至少再占 64 KiB。允许拆分已释放区间时，B 和 C 可以各占 A 的一半。此例仅证明两种放置规则的表达能力有差别，未在设备上测量，不能据此判断哪个后端更快。

**本地实验。** 本地[可选策略](../README.md#对照策略)只对 `shared.ub` 生效，[其他池保留原路径](../../tilelang-ascend/src/transform/ascend_memory_planning.cc#L538-L558)。第二轮在 196352 B 预算下的[主扫描](../ROUND2.md#仓库示例与规划器)中，`compact` 拒绝 34 组。其中 33 组在既定生存期下同时存活的字节数已经超限，另 1 组有固定地址冲突。`loop` 比 `compact` 多通过 6 组。这里的通过指静态规划可行。

进一步研究时可以分开验证两个问题。

1. 固定相同的物理字节数、对齐和冲突关系，对比主线式同基址分组与本地按字节区间放置，分别记录跨度、可行率和规划耗时。
2. 对下界超限的样本优先改生存期证明、排程或缓冲副本数。将各池最终占用反馈给[候选选块](../ROUND2.md#让编译器参与选块)，保留固定地址和同步检查。对可行方案再验证数值与板端延迟。
