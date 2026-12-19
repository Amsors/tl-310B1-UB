# Ascend 310B1 的 UB 静态规划实验

[第五轮报告](ROUND5.md)研究编译器何时保留原程序、何时改写，以及如何在原生预算下利用最后一次读取合并 BERT-Tiny 的中间缓冲区。[交互实验页](round5/explore.html)可比较分块、查看地址交接并对照模型与算子的耗时。[复核指南](round5/README.md)给出无板卡检查和设备复跑方法。

[第四轮报告](ROUND4.md)和[交互实验页](round4/explore.html)展示如何利用完整定义消除广播矩阵、拆分 LSTM 临时变量，并用设备计时校准融合量化的分块选择。

本文保留首轮记录。[第三轮报告](ROUND3.md)记录了自动拆分 UB 临时变量的编译实现与设备验证。BERT-Tiny、ResNet-18、循环内复用和自动分块见[第二轮报告](ROUND2.md)。后续的[课程选题调研](research/README.md)比较了[主线存储规划](research/tilelang-main-66134e0e.md)与本地实现，并提供临时缓冲区拆分的静态对照和复核方法。

实验于 2026 年 12 月 17 日在 OrangePi AIpro 20T（Ascend 310B1，M300）上进行，使用 CANN 9.0.0、PyTorch 2.6.0、torch_npu 2.6.0。基线为本仓库的 `75784a76`，首轮归档中的旧编号为 `9aca783d`。本次用相同 TVM 源码树的已有共享库，重新编译本仓库的 TileLang。板上 `npu-smi` 在实验前后均显示 `Alarm`，此前的[环境说明](../ascend310b/docs/01-环境说明.md)也记录了该现象。完整构建流程见[板端复跑指南](../REPRODUCE.md)。

[规划策略](#对照策略) · [真机算子](#算子对照) · [模型计时](#同进程交替对照) · [关键路径搜索](#可选的关键路径搜索) · [编译耗时](#规划耗时) · [复跑命令](#复跑)

| 目标 | 本轮观察 |
|---|---|
| 编译期减少超限 | 在 20600 个不同的合成布局中，配对记录里的原有自动规划通过 12562 个，`search` 通过 20490 个。给关键路径搜索最多 262144 次迭代，剩下 110 个也都找到了可行布局 |
| 在原预算内容纳更大的分块 | FP32 向量加每行 128 列时，`inplace` 将最大分块从 127 行增加到 191 行。两端均在 310B1 验证 |
| 降低整模型的最大单核 UB 跨度 | Qwen3.5 默认请求的最大跨度为 65792 字节。单独启用规划仍为 65792 字节，两处四分块配合规划降至 17664 字节 |
| 同时考虑延迟与 UB 用量 | 对 Qwen3.5，四分块后将递归核从 16 行改成 32 行，最大跨度为 34240 字节（八步预填充为 34432 字节）。同进程测得请求时间缩短 2.0%～6.2% |

## 如何读结果

- **布局峰值**按每个核的 `max(address_map + size_map)` 计算，单位为字节。地址和物理大小按 32 字节对齐，保留短行、比较掩码和亚字节类型的物理布局。脚本逐个核对 AscendC 中的 `GetWithOffset` 字节偏移。
- **编译预算**来自本仓库 M300 生成代码的 196352 字节。硬件配置的 UB 容量为 253952 字节，实验沿用编译器预算。原有路径固定请求 196352 字节，新策略有 UB 分配时按峰值请求 `InitBuffer`。这两项静态指标都不能直接解释为硬件计数器实测值。
- **下界**为同一时刻必须共存的缓冲区物理字节数之和的最大值。达到下界的布局在给定生存期和合并规则下已最紧凑。连续地址、对齐与固定位置可能使下界不可达。
- **通过**表示规划成功且地址没有越过预算。原有线性模式仍可能生成越界布局，标为 `overflow`。规划器主动拒绝时标为 `rejected`。两种情况均跳过上板。

## 对照策略

[内存规划实现](../tilelang-ascend/src/transform/ascend_memory_planning.cc)只给 `shared.ub` 增加可选策略。L1 和 L0 仍沿用原有开关。以下名称可直接用于测量脚本的 `--strategies`。

| 名称 | 放置规则 |
|---|---|
| `linear` | 默认对照，按声明顺序连续分配 |
| `auto` | 开启原有 `tl.ascend_memory_planning`，先尝试追加新空间，空间不足才回收 |
| `reuse` | 依首次使用顺序，为每个缓冲区寻找能容纳它的最低地址 |
| `compact` | 在 `reuse` 基础上尝试按大小和相交缓冲区总字节数排序，保留最小峰值。若下界可行但布局超限，最多再尝试推迟放置 16 个候选中的一个 |
| `search` | 仅在 `compact` 超限且下界可行时继续尝试。把第一个装不下的块与前面的块交换，最多 2048 轮。仍失败则按最后使用时间重新排序，最多再尝试 256 轮前移。超过 32 块后按规模降低次数，找到可行解即停 |
| `inplace` | 在 `compact` 前先尝试让 M300 全长 FP32 Add 或 Div 的输出复用第一输入。和 `search` 是两条独立的实验路线 |

手动同步时只有控制流外的全流水屏障能结束当前阶段。开启 `tl.ascend_auto_sync` 后，规划器可以在直线语句之间复用，后续同步插入按地址范围检查依赖。循环、条件分支和指针别名范围内保守地合并生存阶段。显式地址在全程保留，遇到越界、未对齐或地址冲突时拒绝规划。

原地合并检查三个操作数互异、整块等长、无偏移、无固定地址、输出首次写入、第一输入最后读取，以及前面的读取有同步保障。后续对第一输入的访问会撤销对应合并。只有通过这些检查的操作才允许输入与输出在同一阶段重叠。M300 内核没有 UB 分配时，新策略会省去未使用的 `ascend_ub` 声明和初始化。

### 为什么优先复用仍然可能超限

取[碎片化回归样例](../tilelang-ascend/testing/python/language/test_ascend_ub_strategy.py)中的四块缓冲区，地址、大小均用 32 KiB 为单位。每次访问后结束一个阶段。

| 缓冲区 | 生存阶段，含端点 | 大小 | reuse 起始地址 | compact 起始地址 |
|---|---|---:|---:|---:|
| A | 0～5 | 1 | 0 | 3 |
| B | 1～3 | 1 | 1 | 0 |
| C | 2～6 | 1 | 2 | 4 |
| D | 4～7 | 3 | 3 | 0 |

第 4 阶段，B 已经释放。按首次使用顺序放置时，A 和 C 之间只空出 1 个单位，放不下 D。于是 D 被追加到 C 之后，总跨度达到 196608 字节。先放 D，让 B 和 D 分时共用地址 0，跨度降至 163840 字节，等于 A、C、D 同时存活的下界。

## 真机容量边界

固定向量加为每行 128 个 FP32 元素。输入与输出共三块 UB 时，每个分块最多容纳 `floor(196352 / (3 × 128 × 4)) = 127` 行。原地合并只需两块，可容纳 191 行，增加 50.4%。两个端点都用形状 `24257 × 128` 验证，分别发射 191 和 127 个分块，没有尾块。192 行仍需 196608 字节，规划器拒绝上板。

首次测试暴露了向量加示例中全局维度与参数同名的问题。生成代码沿用 1024 列的行距，导致预填 NaN 的输出没有全部写入。示例现已将默认形状移到脚本入口，测试在 lowering 前核对输入输出形状。上面使用的是修正后重新编译的结果。

### 分块是否更快

以下取自 `--compare-tiles add`。每行三个配置使用完全相同的输入，交替运行 30 轮，每轮每配置连续调用 32 次，前后同步。计时含 Python 调用和同步开销，不含编译、张量准备和 CPU 参考计算。表内是单次平均耗时的中位数，单位为微秒。

| 输入形状 | 分块行数变化 | 线性布局，原分块 | 原地合并，原分块 | 原地合并，较大分块 |
|---|---|---:|---:|---:|
| 1024×1024 | 64 → 128 | 1635.2 | 1661.3 | 1586.3 |
| 24257×128 | 127 → 191 | 4890.6 | 4886.1 | 4856.6 |

1024×1024 下，仅做原地合并时延迟增加约 1.6%，放大分块后比线性基线低约 3.0%。第二种形状降低约 0.7%。两个形状的较大分块在 30 轮里均比对应基线快，但收益大小依赖形状。

## 算子对照

[bench_ub.py](scripts/bench_ub.py) 测了 27 组算例，包括不同形状与同步选项。6 种策略共 162 种组合，其中 145 种满足预算，覆盖 26 组算例。4 个线性布局超预算，另有 13 个组合在规划阶段被拒绝。唯一在所有策略下都超限的是 192 行的向量加。

每个可执行配置使用种子 3101、3102、3103，各自和 CPU 计算比较，并核对缓存源码的 SHA-256 与本次 lowering 一致。浮点输出预填 NaN，递归算例同时检查回写状态，词表选择只核对有效通道。435 次对照全部通过，同算例下各策略的有效输出逐元素一致。与 CPU 的最大绝对误差为 0.002703，来自 Sigmoid。向量加要求完全相等，其他容差见脚本的 `Reference` 和 `sample`。

以下为代表性峰值，单位为字节。后缀 `_sync` 表示另开自动同步。基线能执行的 23 组算例里，`inplace` 有 14 组峰值下降、9 组持平。这些算例的 `search` 和 `compact` 生成源码相同。

| 算例 | linear | auto | reuse | compact | inplace |
|---|---:|---:|---:|---:|---:|
| add，64×128 | 98304 | 98304 | 98304 | 98304 | 65536 |
| add，128×128 | 196608 超限 | 拒绝 | 拒绝 | 拒绝 | 131072 |
| sigmoid，64×128 | 98304 | 98304 | 98304 | 98304 | 98304 |
| sigmoid_sync，64×128 | 98304 | 98304 | 65536 | 65536 | 65536 |
| sigmoid_large_sync，128×128 | 196608 超限 | 131072 | 131072 | 131072 | 131072 |
| swiglu | 3584 | 3584 | 2560 | 2560 | 2560 |
| rmsnorm | 14432 | 14432 | 12352 | 12352 | 12352 |
| residual_rmsnorm | 14432 | 14432 | 14400 | 14400 | 14400 |
| delta_output、delta_output_sync | 2336 | 2336 | 2336 | 2336 | 2336 |
| delta_split | 2848 | 2848 | 2336 | 2336 | 2336 |
| delta_split_sync | 2848 | 2848 | 1824 | 1824 | 1824 |
| attention_gate_sync | 3584 | 3584 | 3584 | 3584 | 2560 |
| prefill_qkv | 1408 | 1408 | 1152 | 1152 | 1152 |
| delta_recurrence | 17792 | 17792 | 17728 | 17664 | 17664 |
| embedding_rows | 6176 | 6176 | 6176 | 6144 | 6144 |

[Qwen3.5 的 delta_output](../models/qwen3_5/tilelang_backend/device_ops.py) 默认把平方归约和门控计算共用的临时量写到同一块 `scratch`。`split_scratch=True` 让它们使用两个独立的逻辑缓冲区，保持算法一致。手动同步时新规划器能恢复手写布局的 2336 字节。配合自动同步后，分开的生存期使峰值再降到 1824 字节，比原手写版本少 21.9%。仅打开自动同步对原手写版本没有这项收益。模型推理仍使用默认版本。

单算子的时间变化应结合生成代码解读。例如 `prefill_softmax` 的四个新策略生成源码摘要完全相同，但单次耗时中位数在 6.36～6.89 毫秒间波动。不能把每个计时差异都归因于规划策略。

## Qwen3.5 的峰值来自哪里

用 Qwen3.5-0.8B 默认英文提示生成 8 个 token，预填充按单步执行。逐个检查这次请求的 29 个 JIT 内核，18 个使用 UB。开启 `inplace` 后，其中 10 个内核的地址跨度缩小，8 个持平。最大的两块分别用于清零递归状态、选择词表候选，它们各自需要一整块连续空间。重新排列缓冲区没有降低这两个内核的峰值。

据此增加了可选参数 `--ub-chunks`。清零时填充一次全零分块，依次写入不同的状态行。词表选择按原顺序读取候选记录，在块之间保留当前最大值与索引，只用严格大于更新，保证并列时仍选第一个。两个内核均保持单次调用。块数必须同时整除该模型的 128 行递归状态与 1940 条词表候选，默认 1。

下表来自 `--compare-tiles qwen`，固定 `inplace`，其余计时条件与向量加相同。每个单元格给出 UB 字节数和每次耗时中位数（微秒）。

| 内核 | 1 块 | 2 块 | 4 块 |
|---|---:|---:|---:|
| `zero_delta_cache` | 65792 / 2511.7 | 33024 / 2522.2 | 16640 / 2334.1 |
| `vocab_select` | 62112 / 118.6 | 31072 / 118.2 | 15552 / 117.9 |

六种配置和 CPU 参考完全一致。清零的四分块版本在 30 轮中均更快，中位数降低 7.1%。词表选择只有 15 轮更快，未观察到稳定的延迟收益。

两处均改为四分块后，这次请求的最大单核地址跨度由 65792 降至 17664 字节，下降 73.2%，峰值移到 `delta_recurrence`。该数字衡量这次推理实际编译出的内核中最大的静态 UB 地址范围。它不代表模型权重、KV 缓存或设备总内存的降幅。

### 两代模型的默认英文提示

用仓库的 `--check` 与各自的 CPU FP32 参考对照，两代模型的 8 个 token 均逐个匹配，解码文本为 `2 + 2 equals 4.`。Qwen2.5-0.5B-Instruct 另开 NPU embedding 和预填充注意力，沿用单块词表选择。表内内核数取自单独的 JIT 缓存，大小单位为字节。

| 模型与设置 | 使用 UB / 总内核数 | 有申请但没有 UB 访问 | 最大地址跨度 | 最大初始化申请 | logits 最大绝对误差 |
|---|---:|---:|---:|---:|---:|
| Qwen3.5，原有线性布局 | 18 / 29 | 11 | 65792 | 196352 | 0.023299 |
| Qwen3.5，`inplace`，单块 | 18 / 29 | 0 | 65792 | 65792 | 0.023299 |
| Qwen3.5，`inplace`，四分块，16 行，单步预填充 | 18 / 29 | 0 | 17664 | 17664 | 0.023299 |
| Qwen3.5，`inplace`，四分块，32 行，八步预填充 | 20 / 31 | 0 | 34432 | 34432 | 0.023299 |
| Qwen2.5，`inplace` | 10 / 21 | 0 | 38016 | 38016 | 0.104996 |

先用实验开始时保存的线性基线和改动后的默认路径交叉核对，29 个内核的原始源码 SHA-256、UB 地址和物理跨度均相同。仅启用规划时，去掉初始化申请和 UB 地址偏移的差别，29 个核的源码仍可逐个匹配。在 16 行、单步预填充下加入四分块后可匹配 27 个，余下两个对应清零与词表选择。启用规划的两代模型中，每个核的申请量都等于该核的地址跨度。未经优化的 196352 字节是固定初始化量，不能作为实际访问范围的对照基准。

32 行、八步预填充也单独从空 JIT 缓存运行。冷启动时，准备设备端模型用了 319.07 秒，首轮预填充用了 21.71 秒，含首次编译开销。下文的预热后请求计时不包含这些开销。

Qwen3.5 的 CPU 参考使用 PyTorch 回退实现。Qwen2.5 的 Transformers 报告 `eager` 注意力未实现滑动窗口，本轮只验证了短提示。两代模型分别核对各自的 token ID，分词表不同。

### Qwen3.5 的多提示校验

用[正确性脚本](scripts/check_qwen35.py)分别运行五种配置，包括原有线性布局、只用 `inplace`，以及 `inplace` 配合四分块并选用 16、32、64 行。每种都比较单步预填充和最多连续八步的预填充，前者是 CLI 默认路径。每条提示分别从空缓存开始。校验覆盖预填充结束和解码结束时的卷积历史、递归状态以及 KV 缓存的有效前缀。

| 提示 | 输入 token | 生成 token | 停止条件 | 与 CPU 对齐的 logits 最大绝对误差 |
|---|---:|---:|---|---:|
| 用英文要求依次列出 1 到 40 | 36 | 36 | 达到长度上限 | 0.016510 |
| 英文问 2 + 2 | 26 | 11 | 结束符 | 0.023299 |
| 中文问一年有几个月 | 20 | 11 | 结束符 | 0.026644 |

五种配置下，两种预填充的 logits 与上述缓存均逐元素一致。跨配置逐条核对八步路径的 logits 摘要和 24 组缓存 SHA-256，全部相同。每种配置的三个回答共 58 个 token，逐个与 CPU 一致。长生成在长度上限处截断，不能据此判断模型能否列完 40 个数。四分块、16 行的首次运行在写完两条英文记录后收到终止信号，表中使用完整重跑的结果。两次的英文正确性记录完全一致。

对四分块、32 行另做了 NPU 缓存边界检查。504 个输入 token 生成 8 个 token 后，最后一个输出尚未写入缓存。将其追加后位置恰好为 512，再追加时抛出预期的 `ValueError`。另取 31、32、33 个前缀 token，分别测试整段写入和分两次写入（先写 7 个，再写其余），强制首步停止后继续生成两个 token。六组测试的单步与八步预填充得到相同 ID、logits 和缓存，整段和拆段的续写 ID 与缓存摘要也一致。边界测试没有运行 CPU 参考。

### 第二个问题是递归状态每块处理多少行

四分块让递归算子成为最大的一项。固定每个头的状态矩阵为 128×128，16 个头。在 `inplace` 下，试验每块 8、16、32、64 行。每块行数增大，处理全部状态所需的分块数按比例减少。单步使用解码核，八步使用预填充核，分别比较每步都读写全局内存与在 UB 保留状态、最后写回。

每行要做两次 64 元素的归约。虽然 128 行在 UB 预算内，但一次 `WholeReduceSum` 就要重复 256 次。板上 CANN 9.0 的 `asc/impl/basic_api/kernel_operator_vec_reduce_intf_impl.h` 将该参数上限设为 255。当前实现只用单次调用处理一组归约，因此在编译前拒绝 128 行。进一步扩展需要拆分归约。

下面是 32 轮交替计时的中位数，每轮每配置连续执行 16 次。每轮换配置前恢复相同的初始状态。两种八步方法的 UB 用量相同，时间按一次八步调用统计，未除以 8。

| 行数 | 单步 UB 字节 | 单步 µs | 八步 UB 字节 | 每步读写 µs | 保留状态 µs |
|---:|---:|---:|---:|---:|---:|
| 8 | 9376 | 1057.7 | 9472 | 5323.9 | 5435.0 |
| 16（默认） | 17664 | 723.5 | 17792 | 4164.0 | 3827.9 |
| 32 | 34240 | 590.3 | 34432 | 3521.3 | 3314.6 |
| 64 | 67392 | 470.2 | 67712 | 3219.4 | 2977.7 |

每组对照中的输出与写回状态在不同分块下逐元素一致，和 CPU FP32 的最大绝对误差低于 `4.5e-8`。相对 16 行，32 行用量仍低于原始模型的 65792 字节峰值，单步与保留状态的八步分别少用 18.4% 和 13.4% 的时间。64 行在这组对照中最快，分别少用 35.0% 和 22.2%，代价是最大跨度超过原始峰值。8 行时每步读写全局内存反而快约 2%，保留状态的优势随分块大小变化。

### 对整次推理请求的影响

固定 NPU 常驻权重、512 个缓存位置和 8 个输出 token。输入由[一组固定的 20 个 ID](scripts/qwen35_input20.json)重复、截取到 20 或 128 个。前缀取输入的前 19 或 127 个 token，最后一个作为解码的首个输入。预填充分别用单步和最多连续八步的递归核。每次请求新建缓存，计时含建缓存、预填充、逐步解码和返回 token，排除加载权重、准备模型和每种配置的首轮预热。固定 ID 用于测时间，语义和精度另用上面的真实提示检查。

第一组实验用独立进程依次运行下表五行，再逆序运行一遍。每个进程对每个输入长度交替测量两种预填充方式，各 5 次。下表是正反两轮合并后每格 10 个请求的中位数，单位为毫秒。各列的第一个数表示输入长度，第二个数表示预填充的最大连续步数。

| 配置 | 20 / 1 | 20 / 8 | 128 / 1 | 128 / 8 |
|---|---:|---:|---:|---:|
| 原有线性布局，单块，16 行 | 2250.0 | 2178.6 | 5274.1 | 4772.6 |
| 只启用 `inplace` | 2164.9 | 2088.4 | 5169.9 | 4631.9 |
| `inplace`，四分块，16 行 | 2275.6 | 2203.8 | 5288.9 | 4790.0 |
| `inplace`，四分块，32 行 | 2081.8 | 2022.2 | 4838.8 | 4419.4 |
| `inplace`，四分块，64 行 | 2098.8 | 2050.4 | 4602.1 | 4399.1 |

在 200 个计时请求中，同一输入的 8 个输出 ID 全部相同。按输入长度分组，`torch.npu.max_memory_allocated()` 均为 1566712832 字节（20）和 1594321408 字节（128）。四分块、16 行的静态 UB 峰值虽小，整次请求的中位数却比线性布局高 0.3%～1.2%。四分块、32 行比线性布局低 7.2%～8.3%，其中正序降低 5.2%～6.7%，逆序降低 9.2%～9.8%。

结果对进程间波动敏感。例如在 128 个输入、连续八步时，正序的 32 行和 64 行分别为 4416.8 和 4435.0 毫秒，逆序分别为 4427.2 和 4359.5 毫秒。两者的排名发生变化。独立进程的结果能展示配置的总体表现，难以单独归因到某个算子或规划策略。

### 同进程交替对照

第二组实验只改变递归核行数和预填充步数。全程共用同一份权重，固定 `inplace` 和四分块。每种输入先将六种配置各预热一次，再轮换顺序运行六轮。每种配置恰好在第 1 到第 6 个位置各出现一次。切换内核在计时开始前完成，每次从空缓存开始。

表中每格依次给出请求总时间、首个 token 耗时、后续七个 token 的平均单步耗时。三项分别取六轮的中位数，单位为毫秒。首个 token 包括建缓存、预填充和第一步解码。

| 输入长度 / 预填充步数 | 16 行 | 32 行 | 64 行 |
|---|---:|---:|---:|
| 20 / 1 | 2304.5 / 777.5 / 217.9 | 2238.5 / 729.0 / 215.8 | 2189.5 / 691.9 / 213.9 |
| 20 / 8 | 2234.3 / 707.0 / 218.1 | 2190.1 / 681.5 / 215.6 | 2160.0 / 663.9 / 213.8 |
| 128 / 1 | 5346.5 / 3775.7 / 224.3 | 5013.1 / 3457.1 / 222.2 | 4759.7 / 3220.4 / 220.0 |
| 128 / 8 | 4840.1 / 3269.4 / 224.4 | 4676.2 / 3121.3 / 222.1 | 4561.6 / 3021.8 / 219.9 |

四种输入和预填充组合各有六轮配对。全部 24 轮里，64 行的三项耗时都低于 32 行，32 行也都低于 16 行。32 行的请求中位数比 16 行低 2.0%～6.2%，64 行再降低 1.4%～5.1%。差距主要来自首个 token。以 128 个输入、单步预填充为例，16 行改成 64 行，首个 token 少等待约 555 毫秒，后续每步只少约 4 毫秒。长生成和其他输入形状需要另测。

这 72 次计时的输出与第一组对应输入完全一致。同进程下，请求前已分配的内存随运行进程的状态变化。逐次从峰值扣掉请求开始前的分配量后，72 次均增加 27352064 字节。两组实验均未观察到分块带来的 PyTorch 设备内存节省。

**如何选配置**　这块板上，如果要把八步预填充的 UB 峰值控制在 18 KiB 以内，可用四分块、16 行。想兼顾时间和空间，建议先试四分块、32 行，八步峰值 34432 字节，比原来的 65792 字节低 47.7%。如果能接受 67712 字节，四分块、64 行、八步预填充在本次同进程的两种输入长度下耗时最低。默认配置保持不变。

## 随机压力实验

[stress_ub.py](scripts/stress_ub.py) 将每个缓冲区的编号放入序列两次，打乱后分别作为写入和读取，中间用全流水屏障分隔。每块权重在 1 到 16 之间均匀抽样，按目标压力将大小向下取整到 32 字节的倍数。程序对每个返回的布局独立计算活跃字节下界，并逐对检查同时存活的缓冲区不相交。这些测试只执行编译器 Pass。

### 留出测试

策略确定后换用两组新的随机种子。小样本每个有 5～12 个缓冲区（种子 `223606`），大样本有 13～24 个（种子 `173205`）。两组均按 65%、80%、95%、100% 的目标压力等分。样本没有 Add 或 Div，因而不统计原地合并。

| 策略 | 小样本通过 / 10000 | 大样本通过 / 4000 | 其中 100% 压力通过 / 3500 | 合计通过 / 14000 | 达到下界 |
|---|---:|---:|---:|---:|---:|
| linear | 2478 | 503 | 87 | 2981 | 331 |
| auto | 6891 | 2305 | 983 | 9196 | 1831 |
| reuse | 7531 | 2547 | 1262 | 10078 | 5084 |
| compact | 9980 | 3882 | 3382 | 13862 | 12750 |
| search | 10000 | 3998 | 3498 | 13998 | 12869 |

`reuse` 让 1230 个原先超限的样本通过，同时有 348 个原能通过的样本退步。`compact` 保留了 `reuse` 的全部成功布局作为候选。`search` 在 138 个样本触发，额外解决 136 个。两个漏解都出现在大样本的 100% 压力档。

[独立复核脚本](scripts/check_ub_misses.py)为每个缓冲区设置起始地址变量，为每对同时存活的缓冲区设置先后顺序变量。用 SciPy 1.17.1 的混合整数规划求解，再逐对验证结果。样本 1375 和 2671（从 0 编号）分别找到 195104 和 195552 字节的布局，均达到下界。限次搜索失败不能证明无解。求解器只用于离线复核。

### 多操作数与不规则大小

另取 4000 个样本，种子 `244949`，每个样本有 13～24 个缓冲区。每条语句同时访问 1～3 个不同的缓冲区。先给每块保留一个 32 字节单位，再按 1～1024 的独立权重分配空间。将舍入余量填回峰值阶段的一块缓冲区，使活跃字节下界恰好达到向下对齐的目标。最高压力档的每个样本都需要至少 196352 字节。

| 策略 | 65% | 80% | 95% | 100% | 合计通过 / 4000 | 达到下界 |
|---|---:|---:|---:|---:|---:|---:|
| linear | 453 | 80 | 6 | 0 | 539 | 0 |
| auto | 995 | 867 | 250 | 59 | 2171 | 62 |
| reuse | 999 | 940 | 336 | 67 | 2342 | 228 |
| compact | 1000 | 1000 | 989 | 850 | 3839 | 2885 |
| search | 1000 | 1000 | 1000 | 998 | 3998 | 3034 |

限次搜索漏掉的样本 2927 和 3299 均由混合整数规划找到 196352 字节的可行布局，分别用时约 54 秒和 8 秒。两组随机实验合计 18000 个样本，`search` 通过 17996 个，独立求解器为余下 4 个找到了可行布局。这里同时改变了访问模式和尺寸分布，只用于检查不同输入下的表现。两种生成方式各自的通过率不能解释为真实模型的成功概率。

对这 18000 个样本按编号逐个和 `auto` 配对比较。下表的新增通过和退步都以 `auto` 为参照，退步指原有策略通过且新策略拒绝。

| 策略 | 总通过数 | 新增通过 | 退步 | 达到下界 |
|---|---:|---:|---:|---:|
| auto | 11367 | 0 | 0 | 1893 |
| reuse | 12420 | 1499 | 446 | 5312 |
| compact | 17701 | 6339 | 5 | 15635 |
| search | 17996 | 6629 | 0 | 15903 |

### 策略选择过程

早期的回溯版本只处理至多 12 个缓冲区。在 2000 个较大开发样本中（种子 `141421`），`auto` 通过 1166 个，`compact` 通过 1948 个。换用重排后，重放余下 52 个全部通过，其中 44 个达到下界。第 363 号样本需要第二轮排序，已加入[回归测试](../tilelang-ascend/testing/python/language/test_ascend_ub_strategy.py)。这批样本没有计入留出测试。

### 搜索预算和排序的关系

[离线重放脚本](scripts/replay_ub_search.py)用 Python 标准库重建装箱过程，先核对当前编译器的输出地址或拒绝结果。接着用同样的 2304 次上限测试另一种顺序。将冲突压力、最后使用时间、块大小、首次使用时间四种顺序，分别配合交换和前移两种动作，共八条独立序列。每条序列连续尝试 32 次，然后换下一条，循环 9 轮。两种方法一旦成功就停止。每一份成功布局均逐对验证。

在上述 18000 个样本中，有 299 个触发重排。下表是每种次数上限内累计找回的可行布局数。次数指尝试放置一组缓冲区，一次尝试可以在第一个装不下的缓冲区处提前结束。

| 尝试次数上限 | 32 | 128 | 256 | 512 | 1024 | 2048 | 2304 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 当前编译器 | 190 | 236 | 261 | 279 | 286 | 294 | 295 |
| 八条序列轮换 | 190 | 259 | 269 | 277 | 284 | 290 | 290 |

在 128 次上限下，轮换多找回 23 个样本。放宽至 2304 次时，轮换找回了当前编译器漏掉的 1 个，却丢掉 6 个原先成功的布局。两种方法的中位尝试次数均为 12 次，平均分别为 144.46 和 147.06 次，计入了用完预算仍失败的情况。编译器保留当前顺序。

### 25～32 块的独立测试

再用种子 `264575` 生成 1600 个不规则样本，每个有 25～32 个缓冲区，独立于前述 18000 个样本。原有 `auto` 通过 801 个，`reuse` 通过 865 个，`compact` 通过 1425 个。当前 `search` 通过 1579 个，保留了 `auto` 的全部成功布局。未通过的 21 个全部来自下界为 196352 字节的 400 个满预算样本。

175 个样本触发了重排。在 128 次尝试内，现有顺序解决 113 个，轮换解决 124 个。在完整的 2304 次预算内，现有顺序解决 154 个，轮换解决 157 个。轮换新增 7 个成功布局，同时丢掉 4 个。这组数据说明排序效果也依赖缓冲区个数。轮换只用于离线对照。

### 超出编译期搜索预算后还有哪些可行布局

增加了[独立的 C++ 离线搜索程序](scripts/find_ub_layout.cc)，由[复核脚本](scripts/check_ub_misses.py)调用。先用固定种子选择交换或前移动作，每 256 次打乱顺序重新开始。如果两个种子都没找到布局，依冲突压力从大到小将前 1～8 块连续固定在低地址，再在剩余空间重排。每轮先检查剩余容量能否容纳活跃集。脚本逐对验证所有输出地址。超时或尝试用尽返回 `unknown`。

这条路线用于给现有拒绝样本找出反例，设计时已看过这些样本。它没有接入编译器。样本 1203 的一次探索在无固定块时尝试了 16777216 次仍失败。复跑脚本在固定 5 块后找到解，计入前面失败的搜索共尝试 5692631 次。不能把离线求解能力等同于实时编译能力。

对这 21 个样本还分别运行了上面的混合整数规划，每例限时 30 秒。其中 3 个样本（579、1479、1527）找到可行布局，18 个返回未决。独立的 C++ 搜索在相同输入上为全部 21 个样本找到了布局。这两项复核只比较是否找到解，未做同等 CPU 负载下的求解耗时对照。

汇总四组测试，`search` 在所有 12168 个 `auto` 已通过的样本上仍通过，另解决 7407 个，其中包含 `compact` 相对 `auto` 退步的 6 例。`search` 的 19575 个成功布局中有 16833 个达到活跃字节下界。剩下的 25 个拒绝样本均由离线程序给出达到下界的可行布局，其中 21 个出现在 25～32 块的测试里。

### 超过 32 块后如何限制编译开销

早期版本在超过 32 个可移动缓冲区时完全跳过重排。在 400 个有 33～48 块的不规则开发样本里（种子 `316228`），该版本通过 333 个。第 310 例有 34 块，`auto` 只需要 196064 字节，原先的 `search` 却拒绝了它。离线复核发现仅 6 次尝试就能用 195424 字节装下。

一次重排的比较次数随块数的平方增长。现在用总块数 `n` 分别缩减两组尝试次数，取 `floor(原次数 × 32² / max(n, 32)²)`。例如，64 块时分别上限为 512 和 64 次。这个公式限制最坏情况下的比较工作量，不能保证耗时恒定。

下表为同一批 `compact` 拒绝样本的复核结果。当前编译器列由实际 Pass 产生，离线脚本逐个核对地址。后两列始终用足原有的 2304 次上限，成功时提前停止。

| 样本 | 触发重排 | 当前编译器找回 | 完整预算，两组顺序 | 完整预算，八组轮换 |
|---|---:|---:|---:|---:|
| 33～48 块，开发样本 | 67 | 51 | 54 | 56 |
| 33～64 块，新样本，种子 `360555` | 83 | 56 | 58 | 63 |

第一组共尝试 32644 次，完整预算下的原有顺序需 46576 次。更新后的 `search` 分别通过 384/400 和 373/400，包括上述第 310 例。第二组沿用四档等量压力。两组均未发现原有 `auto` 成功且新 `search` 拒绝的样本。这两组使用与前文不同的规模，单独报告。

**跨进程重复性**　对第一组 400 个样本，用同一份编译器分别启动两个进程，逐个核对生存期和物理大小。原有 `auto` 分别通过 202 和 203 个，15 个样本的通过状态不同。该实现按指针哈希表的顺序收集缓冲区，随后仅按首次使用时间排序，同时首次使用的多块没有统一的次序。其余四种策略的通过状态和所有输出地址均复现。本文中 `auto` 的计数均取自同一批测试的配对记录，复跑可能略有变化。

### 可选的关键路径搜索

上面的 `search` 只在给定顺序下寻找最低的可用地址。[关键路径搜索](../tilelang-ascend/src/transform/common/ascend_ub_path.h)换了一个问题来求解。先给出所有缓冲区在地址上的先后顺序，再对生存期相交的每一对，从靠前的缓冲区向靠后的缓冲区连边。这个图没有环。每个缓冲区从它全部前驱的最大结束地址开始，没有前驱则从 0 开始。这样得到的地址已是该顺序下的最低地址，整个布局跨度等于图中最长路径的字节数。

每轮优先选出最长路径上的一个缓冲区，尝试把它插回所有其他位置。去掉该块后，分别从前往后、从后往前计算最长路径。重新插入时，新路径由前驱路径、本块大小、后继路径三部分组成，和未经过该块的原有路径一起决定新跨度。两次扫描就能评价全部插入位置。每轮的总复杂度为 `O(n²)`。采用固定种子 `3101`，每 1024 轮重新打乱顺序。最终用原规划器逐块复查对齐、地址冲突和预算。

该选项默认关闭。它只在常规 `search` 仍失败、下界允许、不含固定地址且最多 64 块时生效。每个缓冲区用 64 位掩码记录相交关系。可以通过 `pass_configs={"tl.ascend_ub_strategy": "search", "tl.ascend_ub_path_steps": 4096}` 试用，次数上限为 262144。调用成功时，TIR 的 `tl.ascend_ub_path_iterations` 给出实际迭代次数，0 表示前面的步骤已找到布局。搜索耗尽仍然只代表未找到解。

### 单独检验关键路径搜索

对 33～48 块开发组的 67 个 `compact` 漏解，先把独立离线程序的冲突掩码扩到 64 位。它找回 65 个，剩下第 67、91 例各试了 8912896 次仍未解决。关键路径搜索分别在第 3495 和 14274 步找到了达到下界的布局。两种方法每次尝试的工作量不同。

确定算法与上限后，另用种子 `374165` 生成 200 个 33～64 块、压力固定为 100% 的不规则样本。每个样本的活跃字节下界恰为 196352。原有 `auto` 和 `reuse` 均未通过任何样本，`compact` 通过 63 个，常规 `search` 通过 158 个。开启关键路径搜索后，剩余 42 个也都达到了下界。

下表按批次分开计算。只有常规搜索失败的输入才重放关键路径搜索，重建 TIR 时逐例核对原始生存期和物理大小。后四列均统计指定迭代上限内**额外**找到的布局数。

| 输入批次 | 案例数 | 常规 `search` 通过 | 512 步 | 4096 步 | 16384 步 | 262144 步 |
|---|---:|---:|---:|---:|---:|---:|
| 前四组，5～32 块 | 19600 | 19575 | 8 | 21 | 24 | 25 |
| 33～48 块开发组 | 400 | 384 | 4 | 10 | 16 | 16 |
| 33～64 块，四档压力 | 400 | 373 | 9 | 15 | 23 | 27 |
| 33～64 块，新满预算组 | 200 | 158 | 10 | 26 | 34 | 42 |
| 合计 | 20600 | 20490 | 31 | 72 | 97 | 110 |

汇总只统计不同测试批次各一次，包含开发样本。110 个补救布局全都达到相应的活跃字节下界，最难的新样本用了 244093 步。512 和 16384 两档从实际迭代次数分布推算。所有测试中成功的地址都通过了独立的对齐、界限和同时存活区间互斥检查。该结果限于这些输入，不能保证任意程序在给定预算内都能找到解。

## 规划耗时

原先计算物理大小时，每个分配都要遍历一次其内部语句，`uint8` 还会再遍历一次。现在先遍历函数一次，按缓冲区索引尾块比较与广播操作，随后只查找对应操作。此项改动在原有分配策略上也生效。

截取进入 `AscendMemoryPlanning` 之前的 TIR，预热一次，再连续调用该 Pass 51 次。先求每个算例的中位数，再求各策略预算内算例的中位数。以下单位为微秒，包含调用 Pass 的 Python 接口开销，排除其他 Pass、Bisheng 和设备执行。第二轮反转了两个版本的运行顺序。

| 策略 | 同一策略下配对的算例数 | 首轮逐块遍历 | 首轮合并遍历 | 次轮逐块遍历 | 次轮合并遍历 |
|---|---:|---:|---:|---:|---:|
| linear | 23 | 838 | 381 | 815 | 379 |
| auto | 24 | 852 | 376 | 827 | 381 |
| reuse | 24 | 781 | 308 | 761 | 312 |
| compact | 24 | 784 | 307 | 760 | 310 |
| search | 24 | 784 | 310 | 772 | 311 |
| inplace | 26 | 629 | 270 | 612 | 275 |

这两版的 27 组算例、6 种策略给出了相同的接受状态、地址和生成源码摘要。上述算例没有触发重排。

### 超限后继续搜索的成本

从 20600 个样本中取出 `compact` 未通过的 761 个，重新生成输入并核对生存期、大小和下界。对每个样本先预热一次，再测量整个内存规划 Pass，常规重排测七次，关键路径搜索测三次。先取每个样本的中位数，再按组计算中位数、95 分位数和最大值。单位为毫秒，包括失败时返回 TVM 异常的开销，排除 TIR 构造和外部校验。两种预算的关键路径搜索都只测量常规重排失败的同一组 110 个样本，计时包含前面的规划和重排。

| 模式 | 结果 | 案例数 | 中位数 | 95 分位数 | 最大值 |
|---|---|---:|---:|---:|---:|
| 常规重排，5～32 块 | 通过 | 449 | 0.81 | 1.59 | 4.23 |
| 常规重排，5～32 块 | 拒绝 | 25 | 4.83 | 6.03 | 6.49 |
| 常规重排，33～64 块 | 通过 | 202 | 1.65 | 3.95 | 5.02 |
| 常规重排，33～64 块 | 拒绝 | 85 | 5.33 | 6.03 | 6.30 |
| 额外 4096 步 | 通过 | 72 | 9.73 | 40.49 | 56.17 |
| 额外 4096 步 | 拒绝 | 38 | 48.44 | 71.87 | 74.19 |
| 额外 262144 步 | 通过 | 110 | 22.19 | 764.41 | 3075.10 |

比较两种关键路径预算时要把拒绝的样本也算进去。同一组 110 例，4096 步时整个 Pass 的中位数为 19.86 毫秒，95 分位数为 66.90 毫秒。提高上限后，中位数只增加约 2.33 毫秒，但少数输入的编译耗时达到秒级。建议先用常规 `search`，对仍失败且下界允许的核试 4096 步。大预算适合离线排查。

再用 4096 步上限对 27 组实际算例执行 lowering，和常规 `search` 逐项核对。24 组通过的路径迭代次数均为 0，另外 3 组仍被拒绝。地址和生成代码摘要均未变化。关键路径搜索能找回布局的证据来自合成压力样本，当前模型的 UB 改善主要来自生存期复用、受限原地合并和分块。

## 复跑

从仓库根目录进入已构建的板端环境。每次实验使用新的输出目录，脚本拒绝覆盖已有记录。以下第一段可以单独执行，先验证规划与代码生成，无需运行模型。

```bash
source ascend310b/run_310b.sh
export LD_LIBRARY_PATH="$PWD/tilelang-ascend/build/tvm:$LD_LIBRARY_PATH"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
unset TILELANG_LIBRARY_PATH TL_ASCEND_UB_STRATEGY
mkdir -p experiments/output
out=$(mktemp -d experiments/output/ub.XXXXXXXX)
export TILELANG_CACHE_DIR="$PWD/$out/jit-ops"
python experiments/scripts/bench_ub.py "$out/quick.jsonl" \
    --cases add add_large swiglu delta_output delta_split delta_split_sync \
    --strategies linear auto reuse compact search inplace
```

### 压力实验与算子

继续使用同一终端的 `out`，完整重跑布局搜索与真机对照。关键路径搜索只重放上一轮中未通过的样本。若只需算子结果，可以直接执行本段最后的 `bench_ub.py` 命令。

```bash
python experiments/scripts/stress_ub.py "$out/small.jsonl" --cases 10000 --seed 223606
python experiments/scripts/stress_ub.py "$out/large.jsonl" --cases 4000 --seed 173205 --tiles 13 24
python experiments/scripts/stress_ub.py "$out/irregular.jsonl" --cases 4000 --seed 244949 \
    --tiles 13 24 --irregular
python experiments/scripts/replay_ub_search.py "$out"/{small,large,irregular}.jsonl
python experiments/scripts/stress_ub.py "$out/upper.jsonl" --cases 1600 --seed 264575 \
    --tiles 25 32 --irregular
python experiments/scripts/replay_ub_search.py "$out/upper.jsonl"
python experiments/scripts/replay_ub_search.py "$out"/{small,large,irregular,upper}.jsonl \
    --time-repairs "$out/repair-times.jsonl" --repeats 7
# 额外的规模与压力对照
for trial in scaled scaled2; do
    python experiments/scripts/stress_ub.py "$out/$trial.jsonl" --cases 400 --seed 316228 \
        --tiles 33 48 --irregular
done
python experiments/scripts/stress_ub.py "$out/wide.jsonl" --cases 400 --seed 360555 \
    --tiles 33 64 --irregular
python experiments/scripts/stress_ub.py "$out/full.jsonl" --cases 200 --seed 374165 \
    --tiles 33 64 --irregular --pressure 100
for trial in scaled wide; do
    python experiments/scripts/replay_ub_search.py "$out/$trial.jsonl" \
        --beyond-limit "$out/$trial-orders.jsonl"
done
python experiments/scripts/replay_ub_search.py "$out"/{scaled,wide,full}.jsonl \
    --time-repairs "$out/repair-wide.jsonl" --repeats 7
for steps in 4096 262144; do
    python experiments/scripts/replay_ub_search.py \
        "$out"/{small,large,irregular,upper,scaled,wide,full}.jsonl \
        --time-repairs "$out/path-$steps.jsonl" --repeats 3 --path-steps "$steps"
done
# 用独立的离线搜索复核被拒绝的布局
g++ -O3 -std=c++17 experiments/scripts/find_ub_layout.cc -o "$out/find_ub_layout"
for sample in large irregular upper; do
    python experiments/scripts/check_ub_misses.py "$out/$sample.jsonl" "$out/$sample-found.jsonl" \
        --finder "$out/find_ub_layout" --seconds 60
done
python experiments/scripts/check_ub_misses.py "$out/scaled.jsonl" "$out/beyond-found.jsonl" \
    --strategy compact --finder "$out/find_ub_layout" --seconds 60
# 可选，需要 SciPy
python experiments/scripts/check_ub_misses.py "$out/large.jsonl" "$out/witnesses.jsonl"
python experiments/scripts/check_ub_misses.py "$out/irregular.jsonl" \
    "$out/irregular-witnesses.jsonl" --seconds 60
python experiments/scripts/check_ub_misses.py "$out/upper.jsonl" "$out/upper-witnesses.jsonl"
python experiments/scripts/bench_ub.py "$out/layouts.jsonl" \
    --strategies linear auto reuse compact search inplace --pass-repeats 51
python experiments/scripts/bench_ub.py "$out/path-lowering.jsonl" \
    --strategies search --path-steps 4096
python experiments/scripts/bench_ub.py "$out/device.jsonl" --device --repeats 30 --batch 32 \
    --strategies linear auto reuse compact search inplace
python experiments/scripts/bench_ub.py "$out/tiles.jsonl" --compare-tiles add --repeats 30 --batch 32
python experiments/scripts/bench_ub.py "$out/qwen-tiles.jsonl" --compare-tiles qwen --repeats 30 --batch 32
python experiments/scripts/bench_ub.py "$out/delta-rows.jsonl" --compare-tiles delta --repeats 32 --batch 16
```

只做 lowering 时省略 `--device`。按算例查看 JSONL 里的 `layout` 与 `device` 记录。用 `--pass-repeats` 可重放进入内存规划之前的同一份 TIR，统计单独调用 Pass 的时间。

在已有 AscendC JIT 调用中，可直接传入 `pass_configs={"tl.ascend_ub_strategy": "compact"}`。也可以在导入 TileLang 前设置 `TL_ASCEND_UB_STRATEGY`。显式配置优先，空字符串回到原有开关。修改 C++ 后请重新构建，并为新一轮 JIT 使用空缓存目录。

### 模型与 JIT 源码

先按[复跑指南第 4 节](../REPRODUCE.md#4-下载权重并验证模型)准备两代模型的权重和依赖。沿用上文的 `out`，每次请求使用一个独立缓存，立即生成报告。报告按 M300 生成的稠密 `float`、`half`、`int`、`uint8_t` 对象计算地址跨度。物理行有额外填充的算子应从 TIR 的 `size_map` 取大小。

```bash
q2="$HOME/.cache/tilelang-qwen"
q3="$HOME/.cache/tilelang-qwen3_5"
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
for mode in baseline planned chunked; do
    strategy=inplace
    chunks=1
    comparison=()
    if [[ $mode == baseline ]]; then
        strategy=""
    else
        comparison=(--baseline "$out/baseline.json")
    fi
    if [[ $mode == chunked ]]; then chunks=4; fi
    cache="$PWD/$out/jit-$mode"
    TL_ASCEND_UB_STRATEGY="$strategy" TILELANG_CACHE_DIR="$cache" \
        PYTHONPATH="$q3/deps:$PWD/models:$PYTHONPATH" \
        python -u models/qwen3_5/tilelang_backend/run_qwen.py "$q3/weights" \
        --ub-chunks "$chunks" --check
    python experiments/scripts/inspect_ub.py "$cache" "${comparison[@]}" > "$out/$mode.json"
done
TL_ASCEND_UB_STRATEGY=inplace TILELANG_CACHE_DIR="$PWD/$out/jit-cli-32" \
    PYTHONPATH="$q3/deps:$PWD/models:$PYTHONPATH" \
    python -u models/qwen3_5/tilelang_backend/run_qwen.py "$q3/weights" \
    --ub-chunks 4 --delta-rows 32 --delta-block-steps 8 --check
python experiments/scripts/inspect_ub.py "$out/jit-cli-32" > "$out/cli-32.json"
TL_ASCEND_UB_STRATEGY=inplace TILELANG_CACHE_DIR="$PWD/$out/jit-q25" \
    PYTHONPATH="$q2/deps:$PWD/models:$PYTHONPATH" \
    python -u models/qwen2_5/run_qwen.py "$q2/weights" \
    --npu-embedding --npu-prefill-attention --check
python experiments/scripts/inspect_ub.py "$out/jit-q25" > "$out/q25.json"
```

报告中的 `max_span` 是最大地址跨度，`max_requested` 是最大的 `InitBuffer` 请求。匹配内核时先从源码中除去 UB 初始化行和对象偏移的差别，再计算 SHA-256。改变了计算过程的内核会单列为未匹配项。

下例在推理前设定编译策略，分别记录中英文提示的正确性、固定长度的预热后请求时间。运行时会编译不同步数的预填充核，因此先保存上面的单次请求报告。

```bash
run_qwen_ub_case() {
    local name=$1 cache=$2 strategy=$3 chunks=$4 rows=$5 phase=$6
    local -x TL_ASCEND_UB_STRATEGY="$strategy" EXPERIMENT_JIT_DIR="$PWD/$out/jit-$cache"
    if [[ $phase == real ]]; then
        bash experiments/scripts/run_qwen.sh qwen35 check "$out/real-$name.jsonl" \
            --mode real --ub-chunks "$chunks" --delta-rows "$rows"
    else
        bash experiments/scripts/run_qwen.sh qwen35 tilelang "$out/$phase-$name.jsonl" \
            --lengths 20 128 --blocks 1 8 --repeats 5 --steps 8 \
            --ub-chunks "$chunks" --delta-rows "$rows"
    fi
}
for phase in real forward; do
    run_qwen_ub_case baseline baseline "" 1 16 "$phase"
    run_qwen_ub_case planned planned inplace 1 16 "$phase"
    run_qwen_ub_case chunked chunked inplace 4 16 "$phase"
    run_qwen_ub_case rows32 chunked inplace 4 32 "$phase"
    run_qwen_ub_case rows64 chunked inplace 4 64 "$phase"
done
run_qwen_ub_case rows64 chunked inplace 4 64 reverse
run_qwen_ub_case rows32 chunked inplace 4 32 reverse
run_qwen_ub_case chunked chunked inplace 4 16 reverse
run_qwen_ub_case planned planned inplace 1 16 reverse
run_qwen_ub_case baseline baseline "" 1 16 reverse

TL_ASCEND_UB_STRATEGY=inplace EXPERIMENT_JIT_DIR="$PWD/$out/jit-chunked" \
    bash experiments/scripts/run_qwen.sh qwen35 tilelang "$out/interleave.jsonl" \
    --lengths 20 128 --blocks 1 8 --ub-chunks 4 --delta-rows 16 32 64 --repeats 6 --steps 8
TL_ASCEND_UB_STRATEGY=inplace EXPERIMENT_JIT_DIR="$PWD/$out/jit-chunked" \
    bash experiments/scripts/run_qwen.sh qwen35 check "$out/boundary-32.jsonl" \
    --mode boundaries --ub-chunks 4 --delta-rows 32
```

### 回归测试

在同一终端运行以下命令，三组共通过 224 项。第一组 193 项覆盖 UB、同步插入、编译选项和尾块代码生成。第二组 18 项只选原有内存规划的 AscendC 编译用例。第三组 13 项检查四种分块的多步递归状态、分块清零、词表并列最大值、归约指令限制、配置拒绝与无 UB 的 Cube 代码。原有 `wholereducesum` 调用触发了弃用警告。

前两组共排除 15 项，涉及其他硬件上的双向量核设备用例、故意制造依赖冲突的用例和 PTO 编译用例。上述数量只代表所选回归集。

```bash
tests=tilelang-ascend/testing/python/language
TL_ASCEND_UB_STRATEGY=inplace python -m pytest -q \
    "$tests"/{test_ascend_ub_strategy,test_ascend_sync_insert,test_ascend_compile_flags}.py \
    "$tests/test_tilelang_ascend_language_tail_mask_codegen.py" \
    -k 'not auto_sync_pass_prevents_dependency_hazard'
python -m pytest -q "$tests/test_ascend_memory_planning.py" -k 'not test_npu and not pto'
TL_ASCEND_UB_STRATEGY=inplace TILELANG_CACHE_DIR="$PWD/$out/jit-chunked" \
    python -m pytest -q models/qwen3_5/tilelang_backend/test_device_ops.py
```
