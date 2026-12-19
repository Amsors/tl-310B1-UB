# 第四轮实验记录

先看[实验报告](../ROUND4.md)或在浏览器中打开[交互页](explore.html)。[Pass 设计](pass-design.md)说明哪些定义可以拆开、哪些使用允许融合以及哪些情况保留原程序。

在仓库根目录运行下列命令即可离线复核。只需要 Python 标准库，保持断言开启。

```bash
python -S experiments/scripts/audit_round4.py --all
python -S experiments/scripts/audit_round4_timing.py
```

## 文件对应关系

| 记录 | 内容 |
|---|---|
| [scan.jsonl](scan.jsonl) | 527 个配置乘七种策略。不同组可能含有相同形状，分别统计 |
| [traces.jsonl](traces.jsonl) | 三类算子共九个程序的静态指令、实际 UB 地址、来源变量和存活区间 |
| [pass.jsonl](pass.jsonl) | 原有可行配置的配对编译耗时 |
| [model-cases.json](model-cases.json)、[models.jsonl](models.jsonl) | 原模型的参数清单与 73 个特化的编译对照 |
| [quant.jsonl](quant.jsonl)、[rms.jsonl](rms.jsonl)、[lstm.jsonl](lstm.jsonl) | 原分块或等列宽控制版本的真机输出哈希和数值检查 |
| [fixed](fixed/) | 量化固定分块、等列宽增大行数、RMSNorm 与 LSTM 原分块计时 |
| [calibration](calibration/)、[selection.jsonl](selection.jsonl) | 在单一输入上测量分块并拟合，记录候选顺序导致的拒绝与最终选择 |
| [replica](replica/) | 首次校准和选块记录。保留两次独立拟合，报告使用重跑结果 |
| [validation](validation/)、[selected.jsonl](selected.jsonl) | 六个独立输入的测量和所选分块的 101 组种子检查 |
| [hidden](hidden/) | 长 LSTM 的三种单次启动方案 |
| [alignment](alignment/) | 列宽排序的补充对照，单独使用八个输入 |
| [qwen25.jsonl](qwen25.jsonl)、[qwen35.jsonl](qwen35.jsonl) | 显式加入动态量化后的真实前向对照，包含权重、各层输入输出及 logits 摘要 |

## 计时记录

每个计时目录含五个 JSONL 文件和两份 msprof 导出的 CSV，均用 gzip 压缩。离线脚本直接读压缩文件，也能读复跑时的原始目录。

- `prepare` 预编译，记录源码和内核二进制摘要。长 LSTM 和列宽补充组在此阶段另做 101 组对照。
- `main`、`repeat` 在未启用 profiler 的独立进程中测主机可见时间，单位为每批纳秒。
- `profile`、`profile2` 在另外两个进程中采集设备任务。执行顺序来自 JSONL，时间来自 CSV 的 `Task Duration(us)`。校验、预热和测量都参与任务对齐，只有正式轮次用于速度比较。

离线审计可以验证记录和摘要的相互一致性。重新验证原始输入的数值结果或获取新设备耗时需要[板端复跑](../scripts/run_round4.sh)。这里不包含权重、激活、JIT 二进制或完整的 profiler 工程。
