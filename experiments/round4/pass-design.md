# 从完整定义到消除 UB 中间矩阵

## 目标与位置

第三轮在 M300 上给同一个 UB 对象的独立定义分配不同地址。部分超限程序的活跃字节下界已经超过 196,352 B。本轮考察两个问题。

1. 哪些指令能证明旧值已经死亡？保留全部指令，只缩短活跃区间。
2. 哪些扩展出来的矩阵能从程序中删除？让消费者直接读取紧凑向量，再为新程序分配地址。

这两步放在 [Phase 2](../../tilelang-ascend/tilelang/engine/phase.py#L109-L138) 的
[AscendMemoryPlanning::Substitute](../../tilelang-ascend/src/transform/ascend_memory_planning.cc)
内部。此处已有 `Flatten2DBuffer` 收集的物理和有效形状、`AscendStorageRewrite` 生成的静态分配以及简化后的指针与循环，尚未发布最终地址。沿用原管线中的调用顺序。

```python
mod = tir.transform.HoistIfThenElse()(mod)
mod = tilelang.transform.AscendMemoryPlanning()(mod)
mod = tilelang.transform.AscendSyncInsert(target, platform)(mod)
mod = tilelang.transform.AscendSyncInsertVS(target, platform)(mod)
```

选择结束后同时发布 TIR、`address_map`、`size_map`、UB 跨度和活跃下界。两种同步分析都能看到新地址及真实操作数。其后仍由资源域验证、向量指令选择和掩码合法化处理语义指令。这样可以在原计划超限时继续评价改写，并保证所有方案使用同一个预算和放置算法。

## IR 与完整覆盖证明

以 16 行、2048 列、每块 1024 列的量化算子为例。M300 上每个向量块处理 8 行。下列伪 IR 省略无关指令，方括号表示从偏移零开始的元素数。

```text
for j in range(2):
    Cast(gamma.write[1024], half.read[1024])
    Broadcast(axis=0, shape=[8,1024], expanded.write[8192], gamma.read[1024], tmp)
    Mul(product.write[8192], x.read[8192], expanded.read[8192], 8192)
...
for j in range(2):
    Cast(gamma.write[1024], half.read[1024])
    Broadcast(axis=0, shape=[8,1024], expanded.write[8192], gamma.read[1024], tmp)
    Mul(y.write[8192], x.read[8192], expanded.read[8192], 8192)
```

[DenseUBBroadcast::Match](../../tilelang-ascend/src/transform/common/ascend_ub_broadcast.h)
验证二维 FP32 广播的模板、轴、行列、连续读写数量、掩码、偏移、分配长度、形状和独立的字节工作区。只接受紧凑的一行或一列，按 32 B 对齐，拒绝填充、尾块、重解释和非类型标记的指针。
[AscendUBLiveRangeSplit::AnalyzeCall](../../tilelang-ascend/src/transform/common/ascend_ub_split.h)
把目的缓冲区记为完整定义，把紧凑向量记为读取。第二个循环可以获得独立的
`gamma_ubv1` 和 `expanded_ubv1`。规划器仅凭本次分析保存的 Var 集合识别循环第一次覆盖。遇到读在写前或不支持的使用，对象退出候选。

另一个独立候选识别完整的 FP32 Fill、Sub、Reciprocal、Maxs 和 Mins。Fill 需要精确的模板、FP32 常量和覆盖整个分配的写指针。其余指令沿用一元、二元和标量计数形式的检查。读改写与其到达定义保留在同一组。这个候选适用于 LSTM 向量阶段反复写入的临时数组。不同拆分候选都从相同输入构建，仅选择跨度严格缩小的方案。

### 到达定义和循环回边

对进入分析的缓冲区，完整写入产生一个定义，并杀死该对象的所有旧定义。用经典数据流方程表示为

```text
IN[s]  = 并集 { OUT[p] | p 是 s 的前驱 }
OUT[s] = GEN[s] ∪ (IN[s] − KILL[s])
```

实现利用了控制流限制。直线代码按指令顺序维护最近的完整定义，读操作加入该定义的使用集合。单层正次数循环按静态定义点命名，同一地址可在下一轮再次使用。若循环中先读后写，第一次读取可能来自循环前的定义，也可能来自上一次迭代，分析会保留该对象。没有为一般控制流图求解不动点。

例如下列程序中，前两次迭代的 `out` 都应使用循环前的系数。只检查第一次乘法与广播之间的语句，会漏掉第二次迭代读取的系数已改变。

```text
expanded = Broadcast(coeff)
for i in range(2):
    out = Mul(x, expanded)
    coeff = Fill(2.0)
```

这个反例禁止将 `expanded` 替换为每次现读的 `coeff`。若把广播移入循环并紧放在乘法前，则每次迭代都读本轮的系数，可以重新证明该替换。

## 消除广播

[AscendUBBroadcastFusion::Collect 和 TryGroup](../../tilelang-ascend/src/transform/common/ascend_ub_broadcast_fusion.h)
按语句出现次序枚举整个函数。只接受静态分配、直线调用和正次数的单层串行循环。处理两类使用。

- 每个定义后面紧接同一循环或直线区域内的一次乘法。即使同一个 TIR 节点多次出现，也逐次匹配。
- 一个外层定义支配所有乘法，紧凑向量从该定义到末尾都没有其他访问。这一保守约束包含循环尾与回边。RMSNorm 中循环外定义一次、循环内两处原地乘法属于此类。

所有使用均需匹配，广播结果只能出现在乘法右操作数。数据及结果允许为同一缓冲区，禁止交换浮点操作数。检查工作区只用作写入型临时区。删除所有匹配的广播、对应的分配及形状记录，仅在工作区失去所有引用时删除它。示例中的第一组计算变为

```text
for j in range(2):
    Cast(gamma.write[1024], half.read[1024])
    M300BroadcastMul(product.write[8192], x.read[8192], gamma.read[1024], 0, 8, 1024)
```

内部指令向同步模块声明一次写、两次读，归属 PIPE_V。生成的
[AscendC 模板](../../tilelang-ascend/src/tl_templates/ascend/common.h)
对轴 0 逐行调用计数形式的 Mul，对轴 1 逐行读取标量并调用 Muls。保留调用两侧的 PIPE_ALL 屏障，覆盖标量管线的读取。重新规划后仅在跨度没有增加时采用融合。函数属性
`tl.ascend_ub_fused_broadcasts` 和 `tl.ascend_ub_fused_muls` 分别记录静态删除数和替换数。

## 启用范围与验证

三个新选项均默认关闭，见 [PassConfigKey](../../tilelang-ascend/tilelang/transform/pass_config.py)。适用范围为 M300 AscendC、compact 策略、自动同步和没有外部固定地址的函数。广播拆分要求已有活跃区间拆分和循环复用，逐元素扩展要求已有活跃区间拆分。融合可独立开启，涉及循环时要求循环复用。轴选择用于区分容量与运行时间影响，空间持平时也可能需要多次读取同一行标量。

[回归测试](../../tilelang-ascend/testing/python/language/test_ascend_ub_broadcast_fusion.py) 覆盖共享语句节点、跨回边改写、右操作数约束、工作区、形状、动态控制流和手工地址等反例。板端同时测试正常编译与关闭 Bisheng 自动同步的路径。实际算子另做同一输入的容量复扫、固定分块逐字节对照和不同分块的独立数值检查。

## 运行时边界

规划器中的完整覆盖针对 UB 对象。31×1001 量化输入的 GM 拷贝带尾块掩码，两个 UB 乘法的广播仍然写满各自的物理块。反过来，即使预算允许放置，也要单独检查 GM 写回。[量化实验的检查](../scripts/round4_cases.py)要求 INT8 行距为 32 的倍数，或整次拷贝可以合并为一次不超过 65535 B 的连续写回。本实验每个子块均有多行，不使用单行例外。64×1008、分块 64×336 在容量表里有解，但每行的源地址步长无法由多行 DMA 表示，设备实验排除了这一组合。

将原有量化程序的行数减半作为参考时还发现了另一个独立问题。16×2176 的参考分块是 8×1088，单个向量块只需要把 4 个 FP32 缩放因子从 UB 拷到 UB。原来的计数式 DataCopy 只移动整 32 B 块，长度为 4 时目的值全部残留，长度为 11 时最后 3 个残留。对齐的长度 8 正常。

[M300 连续 FP32 拷贝](../../tilelang-ascend/src/tl_templates/ascend/common.h)的修正对全部策略生效。前缀仍走 DataCopy，余下 1 至 7 个元素按 uint32 位型读写，标量区间两侧使用 PIPE_ALL 屏障。没有扩大读取范围，也没有改变其他类型、多行带步长的重载或其他平台。[最小回归](../../tilelang-ascend/testing/python/language/test_ascend_ub_copy_tail.py)先把目的区填为 42，再检查 1、4、8、11、15、17 个元素，覆盖符号零、次正规数、无穷和 NaN 负载。改动模板头文件后应使用新的 JIT 缓存目录。

## 按地址执行小程序

[符号执行测试](../../tilelang-ascend/testing/python/language/test_ascend_ub_broadcast_values.py)按两个轴、八类程序、八个随机种子生成 128 个输入程序。随机选择分配顺序、初值、循环次数及部分原地操作。原程序按变量名保存值。规划后按每 32 B 一格写入分配器的真实地址，任何一个格子被其它值覆盖都会影响后续读取。把小循环逐次展开，比较仅拆分与继续融合两种程序的所有乘法和绝对值输入。广播被表示为依赖轴和源值的表达式，能检查移动到消费点后是否读到同一个值。

程序包含先读后写的循环回边、循环外稳定定义、重复出现的同一条语句、乘法左操作数、额外使用以及共享工作区的一对可融合与不可融合定义。负对照故意把紧凑系数放进仍活跃的大矩阵中，验证模拟器能抓到局部覆盖。它检查定义和地址关系，实际的浮点语义和异步行为另由板端测试覆盖。
