# AscendUBLiveRangeSplit 设计

在 M300 上把一个 UB 临时区的独立定义拆成可独立寻址的 TIR 对象。输入是未经手写拆分的算子。只改局部变量、分配及形状表，保持原来的数学运算、指令顺序、分块、循环次数和 GM 搬运。目标是缩短单个向量核所需的最大 UB 地址跨度。

## 编译位置与开关

[Phase 2](../../tilelang-ascend/tilelang/engine/phase.py) 已完成作用域推断、存储改写、展开、简化和条件外提。保留现有调用顺序。

```python
mod = tir.transform.HoistIfThenElse()(mod)
mod = tilelang.transform.AscendMemoryPlanning()(mod)
mod = tilelang.transform.AscendSyncInsert(target, platform)(mod)
mod = tilelang.transform.AscendSyncInsertVS(target, platform)(mod)
```

将 [AscendUBLiveRangeSplit](../../tilelang-ascend/src/transform/common/ascend_ub_split.h) 作为 [AscendMemoryPlanning::Substitute](../../tilelang-ascend/src/transform/ascend_memory_planning.cc) 内部的候选变换。这样可以直接使用原规划器得到的真实物理大小，在同一次 pass 里比较各份方案，避免对外暴露未验证的候选 IR。Python 用已有的 `AscendMemoryPlanning()` 包装和 [PassConfigKey](../../tilelang-ascend/tilelang/transform/pass_config.py)，显式设置以下配置。

```python
pass_configs = {
    "tl.ascend_auto_sync": True,
    "tl.ascend_ub_strategy": "compact",
    "tl.ascend_ub_live_range_split": True,
}
```

默认关闭。只处理 M300 的 AscendC 路径及其 `auto` 模型。固定地址、手动同步、其他规划策略和其他目标保留原流程。不会自动开启同步。手写的全流水屏障仍按原有次序保留。

## 中间表示和数据流

简化示例中的每个变量都是一块完整的静态 FP32 UB。第一个乘法和第二个带立即数的乘法都完整覆盖目的区。指数操作需要旧值，输入和输出使用同一份存储。

```text
输入                                   候选
Allocate scratch[128]                  Allocate scratch[128], scratch_ubv1[128]
Mul(scratch, data, data)               Mul(scratch, data, data)
WholeReduceSum(rms, scratch)           WholeReduceSum(rms, scratch)
Muls(scratch, gate, -1)                Muls(scratch_ubv1, gate, -1)
Exp(scratch, scratch)                  Exp(scratch_ubv1, scratch_ubv1)
Div(gate, gate, scratch)               Div(gate, gate, scratch_ubv1)
```

1. `Rewrite` 识别入口处无条件静态分配，收集候选变量，检查扁平化后的物理形状和有效形状。只接受已识别的语句结构。固定地址和未经证明的控制流会跳过整个函数。
2. `AnalyzeCall` 只信任已知连续向量指令的计数形式。复用 `FullUBOperand` 检查作用域、类型、掩码、零偏移、元素数与实际分配字节数。仅有写权限不代表整块写。归约只允许跟踪源。拷贝所涉及的对象、局部覆盖和无法分析的标量读取排除出候选集合。
3. `Record` 按执行顺序建立定义与使用的分量。对缓冲区 b，整块写且不读 b 时，清除原到达定义并建立新定义。读取或读改写沿用当前分量。若第一条访问需要旧值，放弃拆分该对象。受支持的直线区间中，每次读取只对应一个独立的初始定义。无需构建通用控制流图。
4. `Rename` 按静态出现次数改写每条指令。即使同一个 Evaluate 对象出现两次，也可以分别引用不同的定义。第一段沿用原 Var，随后每段创建同类型 Var、Allocate 及对应的 `initial_buffer_shapes`、`buffer_shapess`、`logic_buffer_shapes` 表项。新名字按声明顺序生成并避开已有名字。仅接受改写时发布 `tl.ascend_ub_split_origins`，记录新名字到原名字的映射。

## 简单串行循环

增加 `"tl.ascend_ub_loop_reuse": True` 后，`Analyze` 沿用原有的 `IsFlatLoop`。仅接受正的静态迭代次数、常量起点、无额外注解且循环体只含直接调用的串行循环。动态、嵌套和条件控制流回退。若某个对象在一轮中首次出现时需要旧值，可能既来自循环前又来自上一轮末尾，整块排除出拆分候选。即使在循环后再写一次也不解除限制。

如果第一次访问总是独立完整定义，每轮都会截断进入时的旧定义。此时循环体内的使用只需要本轮到达定义，非空循环出口可以直接沿用最后一次定义。每个静态定义分量只有一个固定基址，分配数不随迭代次数变化。循环本身保留，前一轮的异步搬运还需由同步阶段单独排序。

## 二维 FP16 输入的完整覆盖证明

在启用上述三个选项及 `tl.ascend_ub_loop_reuse` 后，可再设置 `"tl.ascend_ub_split_dma": True`。这个额外候选把两个扫描阶段的同名输入缓冲区拆开。默认关闭。只在出现至少两个可证明的独立完整搬入时才尝试为该输入建立新版本。

按 [copy_gm_to_ub 的模板实现](../../tilelang-ascend/src/tl_templates/ascend/common.h#L440-L487) 检查实际的矩形搬运。以 16×2048、分块 16×1024 为例，每个向量块处理 8 行。调用形式如下，省略类型注解。

```text
copy_gm_to_ub<half, 1024, 8>(
    gm.read(offset, 8192), in0_ub.write(0, 8192),
    2048, 8, 1024, half(0), 8, 1024)
Cast(xOut_fp32.write(0, 8192), in0_ub.read(0, 8192), CAST_NONE, 8192)
```

1. 模板参数、调用实参中的有效行列、尾部的静态形状、逻辑形状表中的物理和有效形状必须一致。行数为 1 到 4095，FP16 行宽是 16 个元素的倍数，每行字节数不超过 65535。模板使用 `N, M`，形状表使用 `M, N`。
2. GM 源必须是函数参数中的 FP16 全局缓冲区，步长为不小于列数的常量。GM 偏移允许随块和循环变化，拒绝其中隐藏的读取、调用或指针。这里继承原程序满足 GM 边界的前提，单独证明目的 UB 的覆盖范围。
3. 目的缓冲区首地址偏移为零，指针掩码只写，元素数与实际分配相符。仅允许通过完整的 `CAST_NONE` 转为 FP32 读取。任一使用不满足要求即剔除整个对象。一维 `gamma_1d` 未纳入规则。
4. 候选规划器按 Var 身份保存已经证明的输入集合，`LoopOverwrite` 只对这些对象的搬入截断跨迭代活跃性。集合不写入公开 IR，用户无法用同名属性声明完整覆盖。其他复制仍沿用原来的保守分析。

## 布局选择与风险

原始计划、仅拆 FP32 的候选和可选的 FP32 加二维搬运候选使用同一预算与放置算法，两个候选从同一输入独立构建。原计划超限仍运行候选变换，每次只接受跨度严格更小的版本，平局保留先前的计划。全部超限时报告最小尝试跨度和对应下界，保留自动选块器依赖的报错格式。非法固定地址、错误配置和其他编译异常正常传播。

最终选中的 TIR 和规划结果一起发布，`address_map` 和 `size_map` 均按同一组 Var 生成。由 [AscendSyncInsert](../../tilelang-ascend/src/transform/ascend_sync_insert.cc) 分析物理区间重叠并处理流水线依赖。逻辑值死亡不能证明异步 DMA 已经完成，需同时检查生成的同步和设备结果。

## 验证

- [编译测试](../../tilelang-ascend/testing/python/language/test_ascend_ub_split.py) 覆盖重复的语句对象、命名冲突、形状表、回退、超限与恢复、读改写和不确定写入。
- [板端对照](../scripts/bench_ub_split.py) 删除仅由改写新增的 Allocate，逆替换 Var，再比较原始计算主体。另核对完整 lowering、JIT 生成源码、实际分配大小和地址，并从真实设备读取输出，与对照核逐字节比较。
- 数值验证、静态容量、规划耗时与执行延迟独立报告。缩小单核 UB 跨度不能直接推出整模型内存或速度收益。

## 独立的广播代码生成选项

分块实验中，量化核的 msprof 指标 `scalar_exe_ratio` 较高。为了单独测量广播实现对耗时的影响，在 [BroadcastOpCodegen](../../tilelang-ascend/src/target/codegen_ascend.cc#L2318) 增加局部指令选择。可在上文配置中追加 `"tl.ascend_ub_vector_broadcast": True`，也可在自动同步已经开启的 M300 AscendC 内核上单独使用。开关默认关闭，不依赖定义拆分。该步骤发生在地址和同步已经确定之后。

| 已有广播语义 | 可替换的实现 |
|---|---|
| 轴 0，将一行 C 个 FP32 值复制成 R 行 | 每行执行一次 UB 到 UB 的 `AscendC::DataCopy`，复制 C 个元素 |
| 轴 1，将 R 个紧凑存储的 FP32 标量分别扩展成一行 | 每行只读一次 `GetValue(row)`，用 `AscendC::Duplicate` 填充 C 个元素 |

选择条件为二维、带工作区参数、禁止复用源数据的原有 FP32 广播。行列都大于 1，列数是 8 的倍数。轴 1 要求源向量也恰好占整数个 32 B 块。操作数必须是零偏移、完整长度、读写掩码正确的独立 UB 区间。代码生成器逐项检查声明类型、逻辑形状、物理形状、32 B 对齐、静态地址范围和两区间不重叠。缺失证明时回退。工作区参数和前后两道 `PipeBarrier<PIPE_ALL>` 保留，算子仍写出完整广播结果。

[M300 模板](../../tilelang-ascend/src/tl_templates/ascend/common.h#L2072)保留原有调用签名。每组实验将 `M300VectorBroadcast` 还原为 `Broadcast`，要求整份 AscendC 源码与对照完全相同。[测试](../../tilelang-ascend/testing/python/language/test_ascend_ub_vector_broadcast.py)还核对设备 IR、未对齐访问、部分覆盖、地址别名和回退。板端专测包含 NaN 载荷、正负零、非规格化数、无穷和随机 32 位数据，按整数位模式逐个比较。
