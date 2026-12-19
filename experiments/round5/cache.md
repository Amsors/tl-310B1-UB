# 编译两次时为什么会出现不同的二进制摘要

复核 BERT-Tiny 时，先调用原模型再编译多行版本，与只编译多行版本，曾得到相同源码和不同的库文件摘要。检查[适配器](../../tilelang-ascend/tilelang/jit/adapter/base.py)和[缓存键](../../tilelang-ascend/tilelang/cache/kernel_cache.py)后，在单个 512 列 GELU 上复现了这个问题。

`bias_gelu` 的装饰器指定 `out_idx=[-1]`。编译前，缓存键包含该列表。适配器知道参数个数后，将负数解析为非负下标。旧代码直接修改调用方的列表，令它从 `[-1]` 变为 `[2]`。第二次编译相同源码时，生成了另一个缓存键。在新进程中从磁盘读取同一个库时，也会发生相同的原地修改。

固定三参数的 GELU 在两个版本中都向调用者返回第三个参数。这个问题还可能影响参数个数不同的特化。让同一份 `[-1]` 先后用于三个和五个参数时，旧实现两次都给出下标 2。修复后分别给出 2 和 4。现在适配器复制列表，只在自己的副本中规范化下标。输出、工作区和自动分配参数使用同一个处理函数。

## 实际观测

每个版本从各自的空缓存开始。第一个 Python 进程调用两次，退出后第二个进程使用同一缓存再调用两次。八次生成源码的 SHA-256 前 12 位均为 `fd8f20d6ad35`。

| 版本 | 进程 | 第一次和第二次调用新增库数 | 库 SHA-256 前 12 位 | 工厂最终的输出下标 |
|---|---|---|---|---|
| 修复前 | 首次编译 | 1，1 | 1ce44ee46a57，397b595b641f | `[2]` |
| 修复前 | 磁盘命中 | 0，0 | 1ce44ee46a57，397b595b641f | `[2]` |
| 修复后 | 首次编译 | 1，0 | 4afdfd22925c，4afdfd22925c | `[-1]` |
| 修复后 | 磁盘命中 | 0，0 | 4afdfd22925c，4afdfd22925c | `[-1]` |

库文件摘要用于核对同一个缓存中的程序身份。重新编译可能包含不同的临时文件名。不同构建之间无需匹配上表的摘要，也不能由摘要差异推断机器指令或数值有差异。

## 复核

无板卡时运行 `python -S tilelang-ascend/testing/python/cache/test_adapter_indices.py`，覆盖连续两种参数个数、越界时的部分修改、正下标和工作区列表。真实编译入口由[设备回归](../tests/test_round5_board.py)核对。也可在[板端环境](README.md#重新运行设备实验)中从仓库根目录启动两个新进程。

```bash
source ascend310b/run_310b.sh
export TL_PLATFORM=M300 PYTHONPATH="$PWD/models:$PYTHONPATH"
export LD_LIBRARY_PATH="$PWD/tilelang-ascend/build/tvm:$LD_LIBRARY_PATH"
export TILELANG_CACHE_DIR=$(mktemp -d)
for iteration in 1 2
do
  python - <<'PY'
from hashlib import sha256
from pathlib import Path
import os
from tilelang.engine.ascend_ub import m300_ub_policy, select_ub_tile
from ub_transfer.ops import bias_gelu

cache = Path(os.environ["TILELANG_CACHE_DIR"])
for _ in range(2):
    tile = select_ub_tile(bias_gelu, [(512, "float16", 512)], budget=196352,
                          pass_configs=m300_ub_policy("balanced"))
    kernel = tile.compile()
    binary = sha256(Path(kernel.adapter.lib._name).read_bytes()).hexdigest()
    print(bias_gelu.__jit_impl__.out_idx, kernel.adapter.result_idx,
          tile.source_sha256[:12], binary[:12], len(list(cache.glob("*/kernel_lib.so"))))
PY
done
```
