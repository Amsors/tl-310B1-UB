# 把容量约束和执行代价分开决策

## 插入位置

沿用 [Phase 2](../../tilelang-ascend/tilelang/engine/phase.py) 中的 [AscendMemoryPlanning::Substitute](../../tilelang-ascend/src/transform/ascend_memory_planning.cc)。上游已生成静态分配、形状和具体操作数。下游的 AscendSyncInsert、AscendSyncInsertVS 和最终代码生成只接收选中的一份程序和地址。控制器本身不移动任何同步指令。保留原来的错误路径，不吞掉形状、固定地址或其他编译错误。

[Python 入口](../../tilelang-ascend/tilelang/engine/ascend_ub.py) `m300_ub_policy("balanced", budget=196352)` 返回独立的 pass_configs 字典。要求 M300、AscendC、自动同步、compact、循环复用、完整定义及 DMA 拆分和向量广播。没有启用控制器时仍使用原来的手动开关。手动的第四轮候选开关与控制器冲突时报告错误。已有外部地址、其它目标或不支持的同步和放置策略保留原路径。

## 候选与回退

一次候选包含 PrimFunc、拥有定义证明的规划器及选择原因。所有拆分都从同一份原程序开始。融合只能以相应的已拆分程序和同一份 Var 身份证明为输入。始终用真实预算规划，分别计算实际地址跨度和活跃下界。仅判断下界可能漏掉碎片。

1. A 在 compact 结果上尝试 FP32 与 DMA 定义拆分，跨度严格下降才替换。记录这一时刻的实际跨度。
2. `capacity` 在 A 可行时结束。否则与 B 同顺序尝试广播拆分、逐元素拆分和双轴融合。拆分持平时保留先前方案，融合持平时允许替换。
3. `balanced` 超限时，拆分后若已装下就结束。否则先试轴 0，仍超限才从**未融合的同一拆分版本**尝试双轴。依然超限时，尝试从 A 的地址关系建立下述原地链。
4. `balanced` 在 A 可行时使用[静态筛选](../../tilelang-ascend/src/transform/common/ascend_ub_decision.h)。遍历原有语句时按语句出现次数计数，使用循环的真实静态次数。阈值见[实验方案](protocol.md)。每个合格轴 0 广播必须实际消除，并且融合乘法数与广播数相同。非循环的稳定广播不能通过这一步。若未全部命中或没有严格缩小 A 的跨度，连同尝试性的定义拆分一起撤销。
5. 选中候选必须通过同一预算检查。成功后在 PrimFunc 属性中记录 `tl.ascend_ub_base_bytes`、`tl.ascend_ub_extra_plans`、`tl.ascend_ub_decision`、`tl.ascend_ub_reason` 和 `tl.ascend_ub_merged`。额外规划次数只计真实调用，不计未产生改写的匹配尝试。

## 受保护的最后读取

BERT-Tiny 的[加偏置与 GELU](../../models/ub_transfer/ops.py)已经以逐元素运算表达。其临时量可以在相邻生存期的共同端点复用。以简化后的三条指令为例。

```text
factor = Muls(square, 0.044715)
factor = Adds(factor, 1)
cubic  = Mul(x, factor)
```

如果 square 在第一条之后没有读取，factor 之前没有使用，则第一条可在同一地址读写整行。同理，第三条可覆盖右输入 factor，保持 x 和浮点操作数顺序。沿用规划器原来的 successor 映射。遍历中一旦再次发现旧值访问，就删除该边。每条边由一次读到新变量的首次写，写入顺序严格向后，不会成环。合并后用链首初次访问到链尾最后访问的整个区间参与原装箱算法，所有成员取相同基址。

`coalesce` 可以单独测量这一候选。与首轮 inplace 的 Add、Div 左输入规则独立。新候选要求分配静态、直线控制流、无视图与未知调用，紧邻前一条全流水屏障。只允许未填充、零偏移、形状一致、长度为 64 倍数的单行 FP32，核对类型标记和每个指针的完整访问掩码。仅支持 Add、Div 的左输入，Mul 的右输入，立即数 Muls 与 Exp 的唯一向量输入。允许原先已有的原地操作继续执行，不为它们建立新边。复用形式可以参照现有 [GELU 乘法示例](../../tilelang-ascend/examples/activation/gelu_mul.py)。

## 风险与验证

- [规划测试](../../tilelang-ascend/testing/python/language/test_ascend_ub_decision.py)覆盖阈值两侧、重复语句、单次循环、局部匹配、地址和后端保护、预算不足、后续再次访问、部分覆盖、非立即数、无屏障、指针逃逸和收益持平。
- [GELU 设备回归](../tests/test_round5_board.py)直接编译模型原程序，分别启用和关闭 Bisheng 自动同步，核对两种精度和动态行数的结果与 CPU 参考。
- 形状筛选是基于第四轮观测的启发式。跨度、同步和类型检查约束合法性，无法证明更快。只对给定分块作决定。跨分块的数值顺序由调用者和外层选择器约束。

## 独立验证地址交接

[直线程序回归](../../tilelang-ascend/testing/python/language/test_ascend_ub_decision.py)在 64、128、256 三种宽度下各生成 32 份程序。每份使用 18 个逻辑缓冲区，改变 Add、Div、Mul、Muls、Adds、Exp 的组合、操作数顺序、旧值的后续读取和屏障。验证器从原程序的读写序列独立计算最后一次访问，不读取规划器内部的存活区间。两个生命周期相交的物理分配若有重叠，须在同一条允许的语句完成整块交接。随后按实际偏移，以 32 B 为单位写入逻辑值编号，并逐次核对读取的编号。

该测试验证存储复用关系。指令本身的数值和异步执行由模型 GELU 设备测试、真实输入重放及全模型输出检查覆盖。对 512、128 两种宽度的模型原程序，[跟踪脚本](../scripts/trace_round5.py)输出带读写掩码的语句序列。[离线验证](../scripts/round5_gelu.py)检查每个交接点，以及不允许发生同址复用的 Cast 语句上的同时存活量。

复扫旧工厂时，四个策略继承同一份原始同步选项。即使调用了含控制器配置的辅助函数，也不能额外给其中一组打开同步。没有自动同步的工厂会跳过这些改写。新计时网格和模型实验则对四组统一启用自动同步。Bisheng 自身的自动同步选项是另一个开关，只有专门的 GELU 回归用它构造第二种编译条件。
