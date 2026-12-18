# 310B1 上的二维 UB 广播

[第三轮总报告](../ROUND3.md) · [交互式耗时对照](latency.html) · [选择条件](pass-design.md#独立的广播代码生成选项)

## 从测量中提出问题

在 310B1 的融合量化核上，缩小 UB 地址跨度后，直接增加每块列数反而更慢。原广播实现下 9 个量化形状的 msprof 标量执行比值中位数都大于 0.98。两次扫描中都要把一行权重复制成二维矩阵，另外还要把每行的缩放系数复制到所有列。[M300 的通用模板](../../tilelang-ascend/src/tl_templates/ascend/common.h#L2088-L2128)对这两种广播逐元素执行标量读和写。计数器覆盖整个内核，各流水线可以重叠，因此需要单独替换广播来量化它的影响。

[代码生成器](../../tilelang-ascend/src/target/codegen_ascend.cc#L2318-L2406)在已知物理布局后选择专用模板。向下复制权重时每行使用一次 `DataCopy`，向右填充标量时每行读取一次并使用 `Duplicate`。保留原缓冲区、工作区、前后同步和所有消费指令。两种实现都实际写出完整矩阵，没有融合后续乘法。

这里复用了已有的 [UB 间复制](../../tilelang-ascend/src/tl_templates/ascend/common.h#L578-L595)和[尾块广播](../../tilelang-ascend/src/tl_templates/ascend/common.h#L1494-L1524)用过的设备原语。尾块路径的源行步长按 32 B 向上对齐。当前路径的缩放系数连续存放，8 个 FP32 值共占 32 B，必须按标量下标读取。不同的布局约定是单独检查源形状和物理地址的原因。

```python
# 追加到已有 M300 AscendC 配置
pass_configs.update({
    "tl.ascend_auto_sync": True,
    "tl.ascend_ub_vector_broadcast": True,
})
```

默认关闭。仅支持可以证明整块连续、32 B 对齐、源与目的地址不相交的二维 FP32 广播。详细条件见[设计说明](pass-design.md#独立的广播代码生成选项)。这个开关可以独立于临时变量拆分使用。生成源码中每个匹配调用的函数名改成 `M300VectorBroadcast`，其余字符与对应对照相同。

## 在哪些程序上生效

[复扫脚本](../scripts/scan_vector_broadcast.py)复用第三阶段相同的 248 组原始示例和带二维输入拆分的规划配置，选取容量通过的 227 组。先用默认广播完成 lowering，再用同一份设备 IR 打开广播优化重做代码生成。要求每个新调用改回原名后整份源码完全一致。这里的计数按静态源码出现次数计算，循环体只数一次。

| 示例 | 生成 AscendC 的配置 | 含广播 | 至少替换一处 | 向下复制调用 | 向右填充调用 |
|---|---:|---:|---:|---:|---:|
| WY1 | 48 | 48 | 48 | 144 | 240 |
| WY2 | 48 | 48 | 48 | 288 | 480 |
| 融合量化 | 47 | 47 | 47 | 94 | 47 |
| 分页注意力 | 24 | 24 | 24 | 0 | 72 |
| RMSNorm | 12 | 12 | 12 | 0 | 12 |
| KPool | 2 | 2 | 1 | 0 | 1 |
| 其余 10 类 | 46 | 0 | 0 | 0 | 0 |
| 总计 | 227 | 181 | 180 | 526 | 852 |

[原始记录](vector-scan.jsonl)按[阶段三数据](dma-scan.jsonl)的 `examples` 子序列从 0 编号。1379 处广播中，保留原实现的一处是 KPool 的 [INT32 位模式广播](../../tilelang-ascend/examples/kpool/example_glm53_kpool_compress.py#L211-L220)。WY 两个变体贡献了 1152 处，样本分布明显不均。部分混合 Cube 和向量示例在原编译流程有跨核循环次数警告。这里只检查源码，未验证 WY、分页注意力和 KPool 在 M300 上的执行结果。

## 正确性检查

- [模板测试](../../tilelang-ascend/testing/python/language/test_ascend_ub_vector_broadcast.py)用 7 个形状覆盖两个方向，包含列数 8、24、72、256、1024。每个形状使用 10 组输入，包括正负零、极小值、无穷、不同 NaN 载荷和随机位模式。原核、向量广播、向量广播加毕昇 `--cce-auto-sync=off` 共 210 次板端调用。所有结果与 CPU 整数位模式展开完全一致，TileLang 自动同步始终开启。
- [独立 RMSNorm 测试](../scripts/check_vector_rms.py)使用[原有 M300 前向算子](../../tilelang-ascend/examples/normalization/rms_norm.py#L38-L195)。64 行，列数为 256、512、1024，传给原算子的候选行数为 16 或 32，候选列数为 64。原算子内部重新分块为 8×128 或 16×128。FP16、FP32 两种输入各 6 组。每组 101 份输入，含常数、接近零、局部大值和随机样本。比较两版的所有输出字节并与 CPU FP32 归一化后转回原类型的结果核对。只测正确性。

[独立 RMSNorm 记录](vector-rms.jsonl)中，1212 组设备结果逐字节一致。每个形状的源码摘要都与静态复扫一致。相对 CPU，FP32 最大绝对误差是 6.68×10⁻⁶，FP16 是 0.001953125。FP32 的相对和绝对容差均为 2×10⁻⁵，FP16 均为 2×10⁻³。这个对照没有测量 RMSNorm 的延迟。

## 交叉实验如何归因

沿用[阶段五的逐轮配对方法](../ROUND3.md#如何计时)。每组形状先固定两个分块参数，做四种组合。对新放得下的大分块另外跑两个版本。没有大分块的 128×1792 保留前四种组合。

| 记录中的名称 | 地址规划 | 分块 | 广播 |
|---|---|---|---|
| `base` | 原有紧凑规划与循环内复用 | 原分块 | 原实现 |
| `vector` | 同上 | 原分块 | 向量化 |
| `dma` | 自动拆分 FP32 和二维 FP16 输入 | 原分块 | 原实现 |
| `vector_dma` | 同上 | 原分块 | 向量化 |
| `dma_wide` 或 `dma_rows` | 同上 | 加宽或增加行数 | 原实现 |
| `vector_dma_wide` 或 `vector_dma_rows` | 同上 | 加宽或增加行数 | 向量化 |

- 同一行列分块、地址策略不变时，用向量广播版与各自原广播版配对。摘要中的 `vs_scalar_pct` 回答广播降低了多少用时。
- 同一分块都用向量广播时，用 `vector_dma` 与 `vector` 配对。`vs_vector_pct` 衡量地址拆分和同步变化的影响。
- 拆分和广播实现都固定时，用更大的分块对比原分块。`vs_fixed_pct` 衡量额外空间用于改变分块的效果。直接将两个开关全开后的大分块与最初基线相比，不能分离三个因素的贡献。

列方向 9 组、52 个版本。行方向 6 组、36 个版本。其中有 12 个相同二进制在两个方向复用，共 76 个不同的内核二进制。每个方向独立编排加载与计时顺序。[列分块记录](vector-columns/summary.json)与[行分块记录](vector-rows/summary.json)保留配对区间、句柄波动和计数器。每个向量化版本都核对了还原后的完整源码、分块选择和被拒绝的候选、UB 跨度、同时活跃下界、同步指令计数。原广播对照的源码与同形状输出摘要还须和阶段五记录相同。

## 保持布局和列宽，单独替换广播

下表中四列时间均为设备任务的中位数，单位为 µs。百分比只比较同一行前两种实现。最后一列的分块已加宽，单看它和原核无法判断拆分有多少收益。

| 输入 | 原核 | 只换广播 | 配对变化 | 换广播再拆分 | 两者开启再加宽 |
|---|---:|---:|---:|---:|---:|
| 16×1024 | 1111.8 | 311.7 | −71.93% | 311.8 | 594.2 |
| 16×1920 | 1811.0 | 396.8 | −78.09% | 396.8 | 574.8 |
| 16×2048 | 1799.2 | 329.2 | −81.70% | 327.2 | 607.7 |
| 128×1024 | 8871.2 | 2494.9 | −71.88% | 2492.8 | 4756.3 |
| 128×1792 | 15421.4 | 4279.6 | −72.25% | 4289.6 | 维持原宽 |
| 128×1920 | 14493.7 | 3169.3 | −78.14% | 3173.5 | 4598.0 |
| 128×2048 | 14374.5 | 2612.9 | −81.81% | 2616.1 | 4861.9 |
| 128×4096 | 25368.5 | 2845.2 | −88.78% | 2863.3 | 5042.5 |
| 128×8192 | 47599.8 | 3779.8 | −92.06% | 3795.9 | 5922.2 |

只改广播，主机首轮下降 67.27% 至 91.79%，独立复测下降 67.36% 至 91.91%，设备任务下降 **71.88% 至 92.06%**。三个进程对每个形状都验证相同的 11 组输入。固定列宽，量化值、缩放因子和 FP16 加法输出都逐字节相同。8 个形状加宽后，25208832 个 INT8 元素中仍有 8 个相差 1，与阶段五完全一致。

以 16×2048 为例，打开拆分和向量广播并选择 1024 列后，耗时从 1799.2 µs 降到 607.7 µs。只换广播，保留原布局和 512 列就已经降到了 329.2 µs。再允许拆分，512 列用时 327.2 µs。切换到 1024 列抵消了部分收益。

列方向的 8788 条设备任务和行方向的 6084 条任务都与实际发起顺序匹配。分别有 11 条和 7 条缺失静态元数据。与阶段五一样，保留这些任务的耗时，排除其不完整的流水线计数。列方向原布局的 `scalar_exe_ratio` 中位数范围从 0.983～0.991 变成了 0.688～0.961。仍有大量标量执行。

## 在向量广播基础上拆分和调整分块

- **只拆分**。固定原分块，比较 `vector_dma` 和 `vector`。列方向 9 个形状的设备耗时变化为 −0.582% 至 +0.627%，行方向 6 个形状为 −0.332% 至 +0.625%。方向不一致，且两个方向的同一二进制句柄间差异最大可分别达到 0.876% 和 0.926%。这组证据支持拆分扩大可编译范围，无法说明仅改变地址就能普遍加速。
- **只加宽**。固定拆分和向量广播，比较 `vector_dma_wide` 和 `vector_dma`。8 个可加宽形状的设备耗时上升 44.88% 至 90.72%，两轮主机计时也都变慢。三次的配对区间下端均大于零。
- **只增行**。比较 `vector_dma_rows` 和 `vector_dma`，两者的归约宽度相同。下表中行数是算子参数，每个向量块实际处理其一半。设备耗时单位为 µs，区间按阶段五的配对方法计算。

| 输入 | 行数 | 主机首轮 | 主机复测 | 设备增行前 → 后 | 设备变化 | 设备配对 95% 区间 |
|---|---:|---:|---:|---:|---:|---:|
| 32×1024 | 16 → 32 | −2.088% | −1.651% | 623.1 → 609.7 | −2.168% | [−2.305%, −2.110%] |
| 64×512 | 32 → 64 | −0.801% | −0.400% | 629.6 → 618.1 | −1.733% | [−2.164%, −1.429%] |
| 128×512 | 32 → 64 | −1.039% | −1.480% | 1257.2 → 1235.3 | −1.901% | [−2.129%, −1.354%] |
| 128×1024 | 16 → 32 | −2.170% | −2.019% | 2491.1 → 2436.6 | −2.186% | [−2.273%, −2.173%] |
| 128×2048 | 16 → 32 | −2.695% | −2.766% | 2614.0 → 2536.2 | −2.975% | [−3.000%, −2.943%] |
| 128×4096 | 16 → 32 | −4.267% | −3.945% | 2860.7 → 2733.9 | −4.425% | [−4.480%, −4.331%] |

6 组设备计时的配对区间上端都小于零，降幅中位数为 2.177%。两轮主机计时方向相同，但 64×512 的主机复测配对区间为 [−1.128%, +0.052%]，包含零。6 个形状一共验证 66 组输入，11534336 个 INT8 元素以及全部缩放和加法输出在 6 个版本间逐字节一致。相对 CPU 参考，INT8 最大差 1，缩放因子最大绝对差 5.96×10⁻⁸。

128×4096 可以在两个独立进程组里交叉核对。保持拆分、向量广播和 16×512 分块不变，两次设备测量分别为 2863.3 与 2860.7 µs。沿列方向扩到 16×1024 需要 5042.5 µs。沿行方向扩到 32×512 只需要 2733.9 µs。两种新分块每块元素数相同，方向不同。百分比仍分别和各自进程内的原分块配对。

## 为什么列数增加仍可能变慢

对齐输入记为 M×N，每个向量块处理 R 行，每次扫描 W 列。原算子分块参数为 2R×W，借助[单向量映射](../scripts/bench_quant_loop.py)在 M300 上将两半分开执行。本组 M 是 R 的整数倍，N 是 W 的整数倍。总计有 M/R 个向量块。按[原算子](../../tilelang-ascend/examples/add_rms_norm_dynamic_quant/add_rms_norm_dynamic_quant.py#L190-L324)和[实际生成源码](vector-sources.json.gz)的循环直接计数。

| 部分 | 原广播模板 | 向量广播模板 |
|---|---|---|
| 两次扫描中的权重广播 | 各 2MN 次标量读和写 | 2MN/W 次按行复制，每次 W 个元素 |
| 两次扫描之间的系数广播 | 各 MW 次标量读和写 | M 次标量读取、M 次行填充 |
| 求和及求最大值的行归约 | 2MW 次标量输入读取 | 2MW 次标量输入读取 |

以 128×1024 为例，W 从 512 增到 1024 后，权重行复制从 512 次变成 256 次，每次的长度翻倍。[两次归约](../../tilelang-ascend/src/tl_templates/ascend/common.h#L1029-L1064)仍然逐列执行，合计标量输入读取从 131072 次变成 262144 次。仅增加分块行数不会改变表中三个总量。这些数字是模板循环中的操作次数，未计入寄存器优化、流水线并行和访存代价，不能直接折算成时钟周期。

## 复核和复跑

### 只验证选块

按[总报告的复跑说明](../ROUND3.md#复跑)完成编译并设置环境变量后，可以先重现 128×4096 的选块结果。以下程序调用现有的 [`select_ub_tile`](../../tilelang-ascend/tilelang/engine/ascend_ub.py) 和[融合量化的 M300 映射](../scripts/bench_split_tiles.py#L48-L53)，只生成 AscendC，无需重新计时。候选参数依次为 M、N、列数、行数。

```bash
python - <<'PY'
from bench_split_tiles import batched
from tilelang.engine.ascend_ub import select_ub_tile

base = {
    "tl.ascend_auto_sync": True,
    "tl.ascend_ub_strategy": "compact",
    "tl.ascend_ub_loop_reuse": True,
    "tl.ascend_ub_vector_broadcast": True,
}
split = {**base, "tl.ascend_ub_live_range_split": True, "tl.ascend_ub_split_dma": True}
tiles = [(128, 4096, 512, rows) for rows in (32, 16)]
for opts, choices in [(base, tiles), (split, tiles[1:]), (split, tiles)]:
    t = select_ub_tile(batched, choices, budget=196352, pass_configs=opts)
    print(t.args, t.peak, t.rejected)
PY
```

第一项会拒绝 32 行，原因是下界 219264 B 超出预算，随后选中 16 行，使用 110176 B。第二项只对相同的 16 行启用拆分，使用 93792 B。第三项恢复两个候选，选中 32 行，使用 186496 B。这三个数字都表示每个向量块所需的 UB 地址跨度。

### 复核全部记录

从仓库根目录执行。只检查随附记录和页面不需要设备、编译器或第三方包。

```bash
python -S experiments/scripts/scan_vector_broadcast.py
python -S experiments/scripts/check_vector_rms.py
python -S experiments/scripts/audit_split_tiles.py experiments/round3/vector-columns
python -S experiments/scripts/audit_split_tiles.py experiments/round3/vector-rows
python -S experiments/scripts/audit_broadcast_sources.py
python -S experiments/scripts/audit_broadcast_sources.py --show columns 16x2048 vector_dma_wide
python -S experiments/scripts/view_split_tiles.py
```

先按[总报告的复跑说明](../ROUND3.md#复跑)准备编译环境并设置新的 `out` 和 JIT 缓存。复扫只生成代码。其余命令需 310B1，计时还需要 msprof 和 CANN 导出工具。交叉实验的输出目录与原测量分开。

```bash
python -m pytest -q tilelang-ascend/testing/python/language/test_ascend_ub_vector_broadcast.py
python experiments/scripts/scan_vector_broadcast.py --output "$out/vector-scan.jsonl"
python experiments/scripts/check_vector_rms.py --output "$out/vector-rms.jsonl" --scan "$out/vector-scan.jsonl"
bash experiments/scripts/run_split_tiles.sh "$out/vector" columns-vector
bash experiments/scripts/run_split_tiles.sh "$out/vector" rows-vector
python -S experiments/scripts/audit_broadcast_sources.py --root "$out/vector" --cache "$out/vector/tiles-cache"
```

[计时脚本](../scripts/run_split_tiles.sh)也可单独指定阶段。例如，先依次运行两个方向的 `prepare`，再各自运行 `main repeat profile audit`。本轮采用该顺序，两个方向的 JIT 共用缓存。部分准备工作与其他测试并行，不用交叉实验的准备耗时评价编译速度。计时时所有方向依次独占实验流程。
