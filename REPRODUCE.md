# 310B1 编译基线复跑指南

在 OrangePi AIpro 20T（Ascend 310B1）上从新克隆的仓库运行 Qwen2.5-0.5B-Instruct 和 Qwen3.5-0.8B。先用向量加验证 TileLang JIT 和 NPU，再分别用默认英文提示做 CPU FP32 逐 token 对照。

板端实测环境为 Ubuntu 22.04.5、AArch64、`npu-smi` 25.2.0 和 CANN 9.0.0。准备 `git`、`curl`、`make`、系统 GCC/G++ 和能创建 Python 3.11 环境的 Conda。建议预留 15–20 GB 磁盘空间，两份模型权重合计约 2.7 GB。[板端环境与实测版本](ascend310b/docs/01-环境说明.md)

## 1. 准备板载驱动和 CANN 9.0.0

```bash
uname -m
npu-smi info
ls -l /dev/davinci0 /dev/davinci_manager
```

预期为 `aarch64`，且 `npu-smi info` 能识别 `310B1`。确认运行用户有权访问 NPU 设备节点。板载驱动和固件可正常工作时，直接复用它们。

从昇腾社区选择 **9.0.0、310B、AArch64、Ubuntu、离线 Runfile**。已有同版本 Toolkit 和 310B 算子包时，直接进入第 2 步。[昇腾下载页](https://www.hiascend.com/cann/download?versionId=734&ids=d105,h0501,h0602,h0703) · [CANN 9.0.X 安装指南](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900/softwareinst/instg/instg_0000.html)

- [Ascend-cann-toolkit_9.0.0_linux-aarch64.run](https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%209.0.0/Ascend-cann-toolkit_9.0.0_linux-aarch64.run)
- [Ascend-cann-310b-ops_9.0.0_linux-aarch64.run](https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%209.0.0/Ascend-cann-310b-ops_9.0.0_linux-aarch64.run)

在两个安装包所在目录执行。普通用户先安装 Toolkit，再将算子包安装到同一个父目录。

```bash
cann_prefix="$HOME/.local/ascend"
install -d -m 750 "$cann_prefix"
bash ./Ascend-cann-toolkit_9.0.0_linux-aarch64.run --install --install-path="$cann_prefix"
bash ./Ascend-cann-310b-ops_9.0.0_linux-aarch64.run --install --install-path="$cann_prefix"
find "$cann_prefix" -name set_env.sh -print
```

## 2. 创建 Python 环境

```bash
conda create -y -p "$HOME/envs/tilelang" python=3.11 pip
```

本仓库已包含 TileLang、TVM 和板端构建所需的依赖源码。后续命令从仓库根目录执行。若登录环境自动加载了 CANN 8，先用以下命令进入干净的 Bash，再继续配置。[源码快照说明](tilelang-ascend/VENDORED_SOURCES.md)

```bash
env -i HOME="$HOME" USER="$USER" TERM="${TERM:-xterm}" \
  PATH=/usr/bin:/bin:/usr/sbin:/sbin bash --noprofile --norc
```

运行脚本优先使用 `~/envs/tilelang/bin/python`。安装 AArch64 的 PyTorch CPU wheel，NPU 支持由同版本的 `torch-npu` 提供。[PyTorch CPU wheel](https://download.pytorch.org/whl/torch/) · [torch-npu 2.6.0](https://pypi.org/project/torch-npu/2.6.0/)

```bash
export PATH="$HOME/envs/tilelang/bin:$PATH"
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.6.0+cpu'
python -m pip install -r tilelang-ascend/requirements.txt \
  'torch-npu==2.6.0' 'numpy==2.4.6' 'Cython==3.3.1' 'cmake==4.4.5'

site_packages=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
cat > "$site_packages/zz_cann_compat.pth" <<'PY'
import numpy; numpy.float_ = numpy.float64; numpy.complex_ = numpy.complex128; numpy.unicode_ = numpy.str_; numpy.string_ = numpy.bytes_; numpy.int0 = numpy.int64; numpy.uint0 = numpy.uint64; numpy.bool8 = numpy.bool_
PY
```

`.pth` 补齐旧 TBE 代码用到的 NumPy 别名，复用板端实测的兼容设置。它随此 Python 环境加载。[NumPy 兼容说明](ascend310b/docs/01-环境说明.md#21-numpy-2-兼容-shim必需)

## 3. 构建 TileLang 并验证 NPU

把 `TL_CANN_HOME` 设为存放 `set_env.sh` 的 CANN 9.0.0 根目录。下面的路径对应第 1 步的用户目录安装示例。每次打开新终端运行算例或模型时，重新设置 `TL_CANN_HOME` 并加载板端脚本。

```bash
export TL_CANN_HOME="$HOME/.local/ascend/cann-9.0.0"
source ascend310b/run_310b.sh
command -v python bisheng
python --version
bisheng --version
printf '%s\n' "$ASCEND_HOME_PATH" "$ASCEND_OPP_PATH"

cmake -S tilelang-ascend -B tilelang-ascend/build \
  -DUSE_ASCEND=ON -DUSE_CUDA=OFF -DUSE_ROCM=OFF \
  -DUSE_LLVM=OFF -DUSE_GTEST=OFF \
  -DCMAKE_C_COMPILER=/usr/bin/gcc -DCMAKE_CXX_COMPILER=/usr/bin/g++
cmake --build tilelang-ascend/build -j2 --target tilelang tilelang_module

python -c 'import tilelang, tvm; print(tilelang.__file__); print(tvm._ffi.base._LIB._name)'
TILELANG_CACHE_DIR="$(mktemp -d)" \
  bash ascend310b/run_example_310b.sh
```

板端全量编译 TVM 曾用约 1.5 小时。构建完成后，TileLang 从 `tilelang-ascend/build/` 加载共享库，TVM 从 `tilelang-ascend/build/tvm/` 加载。向量加预期输出 `Kernel Output Match!`。遇到 `TVMGetLastPythonError` 符号错误时，检查 TVM 是否加载了仓库构建的 `libtvm.so`，并确认当前 shell 中只有所选 CANN 版本的路径。[构建与动态库加载说明](ascend310b/docs/02-交付产物.md)

## 4. 下载权重并验证模型

下方命令固定了两份模型的 checkpoint 版本。下载失败后可重跑同一命令，已有的非空文件会被跳过。复用已有 `weights` 目录时，先确认其版本与下方一致。也可在另一台机器下载同一批文件，再复制到板上的对应目录。[Qwen2.5 官方文件](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) · [Qwen3.5 官方文件](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17)

```bash
q2="$HOME/.cache/tilelang-qwen"
q3="$HOME/.cache/tilelang-qwen3_5"

download_checkpoint() {
  local dest=$1 url=$2 file
  shift 2
  mkdir -p "$dest" || return 1
  for file in "$@"; do
    [[ -s "$dest/$file" ]] && continue
    curl -fL --retry 2 "$url/$file" -o "$dest/$file.part" || return 1
    mv "$dest/$file.part" "$dest/$file" || return 1
  done
}

download_checkpoint "$q2/weights" \
  https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/7ae557604adf67be50417f59c2c2f167def9a775 \
  config.json generation_config.json tokenizer.json tokenizer_config.json model.safetensors

download_checkpoint "$q3/weights" \
  https://huggingface.co/Qwen/Qwen3.5-0.8B/resolve/2fc06364715b967f1860aea9cf38778875588b17 \
  config.json tokenizer.json tokenizer_config.json chat_template.jinja \
  model.safetensors.index.json model.safetensors-00001-of-00001.safetensors
```

下载完成后，在同一终端安装各模型的 Transformers 依赖并运行校验。每条推理命令只加载对应模型的依赖目录。

```bash
python -m pip install --target "$q2/deps" 'transformers==4.51.3' einops
python -m pip install --target "$q3/deps" 'transformers==5.3.0'

PYTHONPATH="$q2/deps:$PYTHONPATH" TILELANG_CACHE_DIR="$HOME/.cache/tilelang-310b1-ub/qwen25" \
  python -u models/qwen2_5/run_qwen.py "$q2/weights" --check

PYTHONPATH="$q3/deps:$PYTHONPATH" TILELANG_CACHE_DIR="$HOME/.cache/tilelang-310b1-ub/qwen35" \
  python -u models/qwen3_5/tilelang_backend/run_qwen.py "$q3/weights" --check
```

两条命令的预期文本均为 `2 + 2 equals 4.`，各生成 8 个 token，并输出 `CPU comparison: token IDs match`。Qwen3.5 首次运行的 CPU 对照与冷 JIT 合计可能超过五分钟。复跑同一命令会复用各自的 JIT 缓存。切换 CANN 版本或对比规划器改动时，为每个待测版本指定独立的 JIT 缓存目录。[Qwen2.5 选项](models/qwen2_5/README.md) · [Qwen3.5 选项](models/qwen3_5/README.md)

## 5. Qwen3.5 动态 JIT 与离线 OM 对照

CLI 的 `--check` 用于复验 TileLang 与 CPU FP32 的逐 token 一致性。比较 CPU、TileLang 和 OM 的时延时，使用同一个 benchmark 入口，它为三条路径提供相同的输入 ID 和生成步数。输出为新的 JSONL 文件。

若已有同一 checkpoint 和容量的 `decode.om` 与 `prefill.om`，可直接将 `om_dir` 指向该目录。重新导出时，使用 CANN 9 的 ATC，下面以容量 512 为例。构建脚本要求输出目录尚未存在。

```bash
q3="$HOME/.cache/tilelang-qwen3_5"
python -m pip install --no-deps --target "$q3/onnx-deps" \
  'onnx==1.17.0' 'protobuf==3.20.3'
om_dir="$q3/om/stateful-512"
bash models/qwen3_5/build-qwen3p5-0p8b-om.sh 512 "$om_dir"
```

OM benchmark 通过 `OM_PYTHON` 使用可导入 PyACL 和 NumPy 的 Python。默认路径是板上已有的 `~/workspace/run-qwen/.venv/bin/python`，可根据实际环境覆盖。在已加载第 3 节板端环境的终端中执行。

```bash
export OM_PYTHON="$HOME/workspace/run-qwen/.venv/bin/python"
"$OM_PYTHON" -c 'import acl, numpy'
out="$(mktemp -d)"
export EXPERIMENT_JIT_DIR="$out/jit"

bash experiments/scripts/run_qwen.sh qwen35 cpu "$out/cpu.jsonl"
bash experiments/scripts/run_qwen.sh qwen35 tilelang "$out/tilelang.jsonl"
bash experiments/scripts/run_qwen.sh qwen35 om "$out/om.jsonl" --om "$om_dir"
```

## 6. 复核首轮 UB 实验

首轮以 `75784a76` 为基线，统一提交身份前归档的编号为 `9aca783d`。准备好第 3 节的板端环境后，按[实验记录中的复跑命令](experiments/README.md#复跑)检查布局和算子。运行两代 Qwen 的对照还需要第 4 节的权重。

已有首轮结果包时，可以只用 Python 3.11 和 `sha256sum` 离线复核。结果包单独保存，Git 忽略 `experiments/output/`。将 `ub-results.zip` 放在下方路径，从仓库根目录运行。命令会先校验压缩包和包内文件，再分别核对合成布局、关键路径搜索、板端算子和模型记录。

```bash
(
  set -e
  bundle=experiments/output/ub01/ub-results.zip
  expected=3959ff7a6105ce6c78012449bb28c2e20890dcd25e5a429a100e2d7a58eb1713
  printf '%s  %s\n' "$expected" "$bundle" | sha256sum --check -
  review=$(mktemp -d)
  python3.11 -m zipfile -e "$bundle" "$review"
  cd "$review"
  sha256sum --check --quiet SHA256SUMS
  for check in stress path board models; do
    python3.11 "raw/audit_$check.py"
  done
)
```

包内 `README.txt` 说明各批次的用途。`changes.patch` 对应首轮代码、测试及实验报告，在已包含这些提交的工作树中无需再次应用。离线复核检查已有记录，不会重新编译内核或测量硬件性能。

## 7. 复核第二轮 UB 实验

按[第二轮报告](experiments/ROUND2.md#复跑)准备 BERT-Tiny 和 ResNet-18 的权重及验证输入。先执行 `bash experiments/scripts/run_round2.sh experiments/output/try smoke` 验证双向注意力和规划器，再按需运行其余阶段。完整复跑还会用到第 4 节的两代 Qwen。只核对已归档的数据时，使用报告中的离线命令，不需要 CANN 或模型文件。

第二轮结果包和首轮分开存放。已有 `ub-results.zip` 与配套的 `.sha256` 文件时，可在包含这两个文件的目录执行下列命令。核验器只用 Python 标准库，覆盖源码、地址、输出摘要、配对计时、共用权重的内核切换、编译库副本及排序修复前后的对照。请保留 Python 断言。

```bash
sha256sum -c ub-results.zip.sha256
checked=$(mktemp -d)
unzip -q ub-results.zip -d "$checked"
python3 "$checked/verify.py"
```

浏览器直接打开解压目录中的 `ub-layout.html` 即可查看 BERT-Tiny、ResNet-18 和两代 Qwen 的 UB 布局。第二轮补丁基于 `d06aaf50`，具体用法在包内的 `README.txt`。
