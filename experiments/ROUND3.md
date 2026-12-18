# 第三轮实验 · 基于到达定义的 UB 临时缓冲区拆分

2026-12-18，OrangePi AIpro 20T，Ascend 310B1，M300，CANN 9.0.0。基线为 [调研](research/README.md) 提交 `189f0002`。本轮直接编译原算子，自动识别完整写入和后续使用，交给原有 `compact` 规划器分配地址。开关默认关闭。详见 [Pass 设计与开关](round3/pass-design.md)。

## 阶段一 · Qwen3.5 直线代码

[原始 delta_output](../models/qwen3_5/tilelang_backend/device_ops.py#L248-L289) 保留 `split_scratch=False`。对相同的 16 个头、宽度 128、输入打包长度 8320、ε = 1e−6 和自动同步配置，仅改变编译开关。另编译已有的手写变体作为对照。三种实现均在 310B1 上运行。

| 版本 | UB 地址跨度 | 平方临时区起点 | 门控临时区起点 | 源码中的 PipeBarrier / SetFlag |
|---|---:|---:|---:|---:|
| 原程序 | 2336 B | 1280 | 1280 | 19 / 3 |
| 原程序 + 自动拆分 | **1824 B** | 1280 | 768 | 20 / 3 |
| 手工拆分 | 1824 B | 1280 | 768 | 20 / 3 |

自动版少用 512 B（21.9%），达到[该算例的共存下界](research/README.md#qwen35-的门控计算为何需要拆分)。一个临时变量按两次完整定义拆开，分别与 `gate`、`scale` 共址。指数和加法仍原地更新门控阶段的值。逆替换后 TIR 主体结构与原程序相同。生成源码中的 UB 初始化大小和各变量地址与规划结果相符。自动版多一处向量同步，不能用容量变化推算速度。

[板端记录](round3/qwen.jsonl) 中 101 组输入（种子 0 至 100）三种版本输出逐字节一致，和 CPU 参考的最大绝对误差为 0.00048828125。记录也保留了编译库、生成源码、设备二进制和输出的 SHA-256。各自重复 51 次的规划耗时中位数为原版 396 µs、自动版 1292 µs、手工版 380 µs。这批测试有并发编译负载，首次 JIT 和主机计时仅反映本次运行。开发板在实验前后均报告 `Alarm`，与[此前记录](../ascend310b/docs/01-环境说明.md)一致。

## 阶段二 · 简单串行循环与融合量化

在原有 `loop` 策略（`compact` + `tl.ascend_ub_loop_reuse` + 自动同步）上打开 `tl.ascend_ub_live_range_split`。对齐 FP16 融合加法、RMSNorm、INT8 动态量化中，`tmp_fp32` 在第一次扫描先装转换结果，再装乘积，第二次扫描又装转换结果。三条独立定义分别分配。没有按迭代次数复制存储。代码仍使用[第二轮的单向量映射](scripts/bench_quant_loop.py)，把两个向量子块映射到两个 M300 块。

### 哪些程序受益

[成对扫描](round3/scan.jsonl)的预算为 196352 B。下表是静态容量通过数。各组有重合，不可相加。降幅中位数只对原先可行且确实变小的配置统计。

| 样本 | 原方案通过 | 自动拆分通过 | 原已通过且变小 | 变小部分的中位降幅 |
|---|---:|---:|---:|---:|
| 第二轮 16 类原始示例 | 220/248 | 221/248 | 40 | 2.76% |
| 调研时两轮扫描的单向量版本 | 19/32 | 20/32 | 19 | 5.57% |
| 新增三轮扫描，行数 16、32、64 | 45/93 | 49/93 | 45 | 5.58% |

原始示例按第二轮参数构建，含双向量代码，仅做静态比较。248 组原方案的状态、跨度、下界与旧记录完全相同。收益集中在融合量化，其他 15 类未观察到新的空间收益。原有 1 个固定地址冲突仍报错。32 组与[调研人工版](research/quant.jsonl)的状态、下界和尝试跨度相同，成功者在还原名称后地址表也相同。新增组逐 32 列扫描 64 到 1024，N 为分块列数的 3 倍。新通过的输入和列分块为 16×2784 / 928、16×2880 / 960、32×1440 / 480、64×672 / 224。

### 容量与设备正确性

[板端记录](round3/quant.jsonl)包含原有 9 个形状以及 3 个同分块下原先超限的形状。下表中原始超限项为该策略下的同时活跃下界。每个通过项均核对实际生成的地址和 InitBuffer 大小。

| M×N | 分块 M×N | 原方案 | 自动拆分 | 对照 |
|---|---|---:|---:|---|
| 16×896 | 16×896 | 182208 B | 182176 B | 原核 |
| 16×1792 | 16×896 | 192928 B | 182176 B | 原核 |
| 32×896 | 32×448 | 192000 B | 179456 B | 原核 |
| 16×1920、16×2880、16×4800 | 16×960 | 下界 206368 B | **194848 B** | 同分块人工版 |

每个形状使用 101 个种子，包括全一、局部抵消和特殊大值。1212 组中，INT8 量化值、FP16 加法结果和 FP32 缩放因子与各自对照逐字节相等。新通过的三组分别迭代 2、3、5 次，均经毕昇编译并在板上运行，自动与手工版都有 40 处 PipeBarrier、11 处 SetFlag。原九组中两个单轮配置比原核多一处屏障且只节省 32 B，应单独评估是否值得。

独立 CPU 参考中，FP16 加法结果完全一致，缩放因子最大绝对误差为 1.49×10⁻⁷。35888128 个 INT8 元素中 19 个相差 1，距舍入中点最大 3.82×10⁻⁶。两版设备输出彼此一致，不能归因于拆分。原核超限时不能比较相同分块下的运行时间。

### 反例和独立验证

[随机程序](scripts/stress_ub_split.py)使用种子 3103，产生多次整块重写、局部覆盖、读改写、循环入口旧值和循环退出读取。前向逐轮展开，在每次读取时按 32 B 粒度比较原对象和实际物理地址最后一次写入的指令编号。另用[独立的反向活跃分析](scripts/stress_ub_loops.py)检查所有必须共存的对象对。2048 个程序含 4114 个循环，拆分策略下核对 604320 次输入读取及 90526 对冲突。64 组变小，改善组降幅中位数 5.88%，其余持平。详见[摘要和完整记录的校验值](round3/stress.json)。这些程序采用有序的逻辑读写，不能模拟 DMA 完成时间。

[集成测试](../tilelang-ascend/testing/python/language/test_ascend_ub_split.py)将实际分配的地址交给同步插入，检查循环末尾的 DMA 读与下轮同址向量写之间有配对的 MTE3_V 事件。另外验证了 1、2、3、100000 次迭代的版本数量不变。

初次扩大回归时 130 项通过、10 项失败。7 项在 NPU 上随机初始化或做参考比较时遇到 CANN 与 TVM 的冲突，独立重编译的 `189f0002` 也复现 7 项失败。另 3 项显式指定 A3，310B1 无法加载其设备内核。保留原测试，另用[临时 M300 适配](scripts/check_m300_regressions.py)将参考计算和输入生成放在 CPU 并修改向量映射，10 项均通过。这些适配测试不能证明 A3 行为。

## 复跑

先按[环境指南](../REPRODUCE.md#3-构建-tilelang-并验证-npu)完成一次构建。以下命令在仓库根目录执行，每次使用新的输出目录和 JIT 缓存。

```bash
source ascend310b/run_310b.sh
export TL_PLATFORM=M300 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH="$PWD/models:$PWD/experiments/scripts:$PYTHONPATH"
export LD_LIBRARY_PATH="$PWD/tilelang-ascend/build/tvm:${LD_LIBRARY_PATH:-}"
unset TL_ASCEND_UB_STRATEGY TILELANG_LIBRARY_PATH
cmake --build tilelang-ascend/build -j2 --target tilelang tilelang_module
mkdir -p experiments/output
out=$(mktemp -d experiments/output/ub03.XXXXXXXX)
export TILELANG_CACHE_DIR="$PWD/$out/jit"
td=tilelang-ascend/testing/python/language
python -m pytest -q "$td"/test_ascend_{ub_split,ub_strategy}.py
python experiments/scripts/bench_ub_split.py "$out/qwen.jsonl" --seeds 101
```

同一终端复跑第二阶段。设备实验和扫描的完整数据随仓库保存，压力测试的 JSONL 按需生成。只检查随附数据时直接执行最后一行，不需要 TileLang 或设备。

```bash
python experiments/scripts/bench_ub_split.py "$out/quant.jsonl" --suite quant --seeds 101
python experiments/scripts/scan_ub_split.py "$out/scan.jsonl"
python experiments/scripts/stress_ub_split.py "$out/stress.jsonl"
python experiments/scripts/check_m300_regressions.py
python -S experiments/scripts/audit_round3.py --traces "$out/stress.jsonl"
python -S experiments/scripts/audit_round3.py
```
