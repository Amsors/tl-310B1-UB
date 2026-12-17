# TileLang × Ascend 310B1 (OrangePi AIpro 20T) 适配文档

本目录包含 OrangePi AIpro (20T) / Ascend 310B1 的运行环境、独立算子示例和验证记录。编译器、依赖源码与上游算例的兼容修改保存在 [`tilelang-ascend/`](../tilelang-ascend/VENDORED_SOURCES.md)。两代 Qwen 的入口见[仓库首页](../README.md)。
默认运行环境已切换为 **CANN 9.0.0 + 驱动 25.2.0**；早期 CANN 8.0.0 适配和排障记录保留作对照。

| 文档 | 内容 |
|---|---|
| [01-环境说明.md](docs/01-环境说明.md) | 硬件/系统/CANN/bisheng 版本，venv 与关键包，GE_INIT_DISABLE 等环境变量及副作用 |
| [02-交付产物.md](docs/02-交付产物.md) | 快速开始、产物清单、适配补丁明细与能力边界 |
| [03-实测结果.md](docs/03-实测结果.md) | 已通过的算子与配置、复现命令、历史失败与真机基线 |
| [04-踩坑流程.md](docs/04-踩坑流程.md) | 排障时间线、定位方法与小结 |
| [05-源码快照与提交.md](docs/05-源码快照与提交.md) | 单仓库 vendor 快照、提交前检查与维护约定 |

**结论**：tilelang JIT 全链路（DSL → TIR → AscendC codegen → bisheng dav-m300 → NPU 执行）已在 310B1 真机跑通，
elementwise add 1024×1024 fp32 / 128 blocks 输出与参考一致（"Kernel Output Match!"）。

11 月 26 日真机复测覆盖 Lightning Indexer、TopK、W4A4、INT64 Transpose、融合 Quant MatMul 和 BF16 Situ GLU。具体尺寸、数据类型与验证范围见 [11 月 26 日实测](docs/03-实测结果.md#9-2026-11-26-真机复测)。

`tilelang-ascend/examples/bench_test.sh` 的全量模式扫描 TileLang 源码快照中的示例目录。原 `--dirs coverage_310b` 对应的三个板端检查已迁到 [`checks/`](checks/)，单独指定旧目录会报错。从仓库根目录按 [扩展算子覆盖](docs/03-实测结果.md#10-扩展算子覆盖) 中的命令运行。

从仓库根目录快速复现。

```bash
bash ascend310b/run_example_310b.sh
```
