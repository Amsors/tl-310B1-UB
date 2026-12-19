# 第五轮记录与复跑指南

从[报告](../ROUND5.md)进入，也可以把 [explore.html](explore.html) 下载到本地直接打开。页面包含数据，支持按算例查看选块顺序、分开比较定义拆分和轴 0 融合、逐条检查 GELU 的地址交接，以及比较原生预算下不同分块对整模型的影响。浏览器无需连接网络。

## 无板卡复核

在仓库根目录使用 Python 3.9 或更高版本。只用标准库，无需导入 TileLang、PyTorch 或模型权重。保留 Python 断言。

```bash
python -S experiments/scripts/audit_round5.py --all
python -S experiments/scripts/audit_round5.py --all --detail > /tmp/ub05-detail.json
```

第一条命令复核原始记录并重新计算汇总。第二条还为每组输入给出各策略的选择、相同轮次的配对变化和重采样区间。`--all` 要求有 BERT 原方案、原生预算补充组和广播拆分补充组的完整实测数据。去掉该参数后允许只有主微基准的复跑目录，存在的补充组仍会检查。

[校验清单](checksums.json)记录解压后的文件摘要。脚本还会追查第四轮输入、校准结果和对照数据，重建选择顺序，检查编译库、生成源码、二进制和输出的对应关系，按种子重放调用顺序，并逐条消耗 msprof 的任务。摘要用于发现不一致。重新验证所编译程序的计算结果需要板卡。

## 输入和字段

| 记录 | 用途 |
|---|---|
| [protocol.md](protocol.md) 与 [pass-design.md](pass-design.md) | 计时前的候选约束、假设与实现边界 |
| [grid.jsonl](grid.jsonl) | 48 个输入、100 个分块、每块 9 个策略的静态结果。含失败尝试、地址摘要、生成代码摘要、A 至 D 的预选及简单策略 |
| [selected.jsonl](selected.jsonl) | 对 20 个允许改变分块的输入，实际调用[选块接口](../scripts/select_round5.py)。记录被拒绝的参数、选中代码、预热后 5 轮随机顺序的选块耗时 |
| [scan.jsonl](scan.jsonl) | 复扫第四轮 527 条旧记录，保留原分组与顺序。含显式地址冲突、超限和仅供静态分析的例子 |
| [models.jsonl](models.jsonl) | 73 个模型程序的原始与规划前 IR 操作计数、源代码和 UB 跨度。另含首轮 inplace 与强制试探同址复用 |
| [traces.jsonl](traces.jsonl) | 两个 BERT-Tiny GELU 在相邻预算下的决策、地址、屏障、语句和读写掩码 |
| [pass.jsonl](pass.jsonl) | 同一批 227 个可行程序的单遍规划耗时。每个输入第一轮预热，随后 11 轮。每轮的字典键顺序就是执行顺序 |
| [counts.jsonl](counts.jsonl) | 对同一批 227 个程序另行读取四种策略实际调用规划器的次数。每个结果都与正式编译库的跨度、存活下界、地址摘要交叉核对 |
| [fixed](fixed/)、[rows](rows/)、[hidden](hidden/)、[width](width/) | 固定分块、等列宽改行数、长 LSTM、可改列宽量化的正确性和计时 |
| [bert](bert/) | 原模型的逐样本全量输出摘要、同权重请求计时与两层编码器 GELU 的单独设备采样 |
| [fold](fold/) | [原生预算补充对照](fold-protocol.md)，含相同输入视图下的选择记录、地址与读写轨迹、分块执行与三种多行版本的整模型输出核对 |
| [split](split/) | [拆分与融合补充对照](split-protocol.md)，另 32 个量化输入。静态清单位于本目录的 `grid.jsonl`，单独核对协议、输入和各手动策略与 D 的关系 |

- `peak` 为实际地址跨度，`live` 为该候选的同时存活字节下界，`attempted` 为超限时尝试的跨度。单位均为 B。下界依赖当前 IR 和合法复用方式，不能据此排除所有其他算法。
- `base_bytes` 记录同一分块在 A 下的跨度。`reason` 说明保留、预筛选、预算压力或强制试探。`decision` 是具体改写，`match` 是代码与地址一致的手工对照。`extra_plans` 是 A 之后额外执行的布局规划次数，不含 A 自身的多次尝试。
- `picks` 中的名字指向本输入内去重后的实测程序。不同策略生成同样的代码时共用记录。例如 A 可能指向名称含 balanced 的实测程序。实际策略看 `plans`，还应检查参数、源码和地址。跨输入不合并。
- 各微基准目录中的 `prepare` 用 101 个种子检查结果，`main` 与 `repeat` 记录主机同步耗时，`pilot` 仅用于选出 E，`profile` 与 `profile2` 是另外两次 msprof 采样。每个采样目录归档一份原始 `op_summary` CSV，含校验和预热，均逐项对齐后才统计正式轮次。
- 在 `split` 补充组中，S 只拆分广播定义，F 继续做轴 0 融合。P 是在 D 通过筛选时用 F，否则用 S 的备选规则。这里没有 E，`pilot` 单列复查方向。汇总的 `pooled.increments` 是主批次事后提出假设的 59 个分块，`split.device` 是 32 个新输入的独立验证，`split.criteria` 重建事先记录的判据。两批不混合。
- `tasks` 的每对数分别是任务总数和缺少块数的任务数。`quality.missing_by_phase` 将微基准的缺失记录分为输出检查、预热和正式计时。所有任务的时长必须为有限正数。
- `handle_order` 用每个加载实例的中位时间检查排序。在两个正式进程中，若候选的三个实例均比对照的三个都快则计入 `faster`，反向计入 `slower`。共享同一份实测程序计入 `shared`，其余归到 `mixed`。这个检查不用 1% 阈值。
- 行列组合在同列宽内要求输出相同。改变列宽时，`vs_D` 逐宽度保存与 D 的 INT8 差异数、行缩放差异数、INT8 最大绝对差。另有 `changed` 与 `scale_changed` 以各输入第一个可行列宽为参照，不能混用。
- BERT 用 `native` 表示原生预算 A，`I` 表示首轮同址规则。其余策略使用 5120 B 编译预算，`echo` 与 A 指向同一组已加载程序。B、C 与 A 的所有源码一致时，只在正确性阶段重复运行。模型语料、权重、捕获的中间张量和可执行文件不进归档。
- 在单独的 `fold` 目录，全部程序使用默认预算 196352 B。`A` 和 `D` 共享 32 行的视图和预展开偏置，`direct16` 直接使用 16 行视图。`native` 与 `echo` 都是原模型的每块 1 行。各文件记录调用顺序、偏置和内核摘要。此处的 D 与原模型相比同时改变了分块和地址，解释同址优化贡献时应同时查阅同接口 A 和 `direct16`。

## 重新运行设备实验

按[板端指南](../../REPRODUCE.md)第 1 至 3 节准备环境。微基准和模型静态扫描均无需加载权重。BERT 实测使用[第二轮相同的本地资源](../ROUND2.md#复跑)，需要 `~/.cache/tilelang-ub02` 下的 BERT-Tiny 和 SQuAD 1.1 开发集，以及 `~/.cache/tilelang-qwen/deps` 中的 Transformers 依赖。模型实测运行时只读本地文件。

```bash
source ascend310b/run_310b.sh
cmake --build tilelang-ascend/build -j2 --target tilelang tilelang_module
mkdir -p experiments/output
out=$(mktemp -d experiments/output/ub05.XXXXXXXX)
bash experiments/scripts/run_round5.sh "$out" grid scan models traces
bash experiments/scripts/run_round5.sh "$out" select pass counts
bash experiments/scripts/run_round5.sh "$out" fixed rows hidden width
bash experiments/scripts/run_round5.sh "$out" split-grid split
# 有本地 BERT 资源时执行
bash experiments/scripts/run_round5.sh "$out" bert fold
python -S experiments/scripts/archive_round5.py "$out" "$out/public"
python -S experiments/scripts/view_round5.py "$out/public"
python -S experiments/scripts/audit_round5.py "$out/public" --all
```

只做微基准可直接运行 `bash experiments/scripts/run_round5.sh "$out"`，包括静态扫描与审计。归档后验证时去掉 `--all`。同一轮应使用相同构建、工作树版本、JIT 缓存和编译标志。正式计时时保持设备和主机空闲，不能同时编译其他任务。脚本拒绝覆盖已有输出，可单独指定 `fixed/prepare`、`rows/profile2`、`bert/main` 等阶段。BERT 的设备采样和补充组都读取 `bert/prepare` 捕获的真实激活，需保留本地 `bert/inputs`。补充组的离线核对还会读取原模型的两次设备采样，对齐激活和原始输出。

`counts` 依赖本仓库板端构建的 CMake Unix Makefiles 和对应的目标文件。正式编译器仅对 C 和 D 输出额外规划次数。[计数脚本](../scripts/count_round5.py)在 `$out/count-build` 单独重编译规划器，在返回函数处多写两个已有的计数值。链接时只替换该目标文件，保留原来的构建目录。计数进程检查加载路径及两份库的摘要。所有计时进程都使用原始编译库。

仅静态复扫支持断点续跑。若进程异常中止，保留旧文件，在已装入上述板端环境的终端按下列方式继续。输入文件须由完整 JSON 行组成，来自同一编译库和同一第四轮扫描记录，首行和每条输入的身份必须一致。复核还会与第四轮的手动策略比对。

```bash
mv -n "$out/scan.jsonl" "$out/partial.jsonl"
PYTHONPATH="$PWD/models:$PWD/experiments/scripts:$PYTHONPATH" TL_PLATFORM=M300 \
  python experiments/scripts/scan_round5.py "$out" scan --prefix "$out/partial.jsonl"
```

计时中断时应保留失败的日志并重新执行该完整阶段，不能拼接不同进程的部分耗时。

## 回归测试

下列命令在仓库根目录、已构建的 310B1 板端环境中运行。测试程序会加载已有的归档，建议在复跑计时以外的时段执行。原内存规划测试中的 7 个 NPU 用例假定双向量映射，单向量 M300 通过[适配脚本](../scripts/check_m300_regressions.py)单独运行这 7 个和另 3 个同步回归，原文件保持不动。

```bash
source ascend310b/run_310b.sh
export TL_PLATFORM=M300 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH="$PWD/models:$PWD/experiments/scripts:$PYTHONPATH"
export LD_LIBRARY_PATH="$PWD/tilelang-ascend/build/tvm:$LD_LIBRARY_PATH"
export TILELANG_CACHE_DIR="$(mktemp -d)"
unset TL_ASCEND_UB_STRATEGY TILELANG_LIBRARY_PATH TL_CCE_AUTO_SYNC TL_CCE_OPT_LEVEL
python -S -m unittest discover -s tilelang-ascend/testing/python/cache -p 'test_*.py'
td=tilelang-ascend/testing/python/language
python -m pytest -q "$td"/test_ascend_{ub_decision,ub_broadcast_fusion,ub_broadcast_values,ub_copy_tail,ub_vector_broadcast,ub_split,ub_strategy,sync_insert,sync_insert_one_trip}.py
python -m pytest -q "$td/test_ascend_memory_planning.py" -k 'not test_npu'
python experiments/scripts/check_m300_regressions.py
python -m pytest -q experiments/tests
python -S experiments/scripts/audit_round3.py --all
python -S experiments/scripts/audit_round4.py --all
python -S experiments/scripts/audit_round5.py --all
```

## 跨编译器版本核对

[第二轮参考摘要](bert-reference.json)由第二轮本地的 `bert-full.jsonl` 生成。对三组策略分别按文章和段落编号排序，依次取样本名、词元数、填充长度、遮词位置、目标词和所有 30522 个设备输出的摘要，计算整组 SHA-256。第五轮先在每个样本内检查六组设备输出，再把整组摘要和第二轮比较。已保留原始第二轮记录的环境可以重新生成该参考值。

```bash
python -S experiments/scripts/round5_bert.py experiments/output/ub02/bert-full.jsonl \
  | diff -u experiments/round5/bert-reference.json -
```
