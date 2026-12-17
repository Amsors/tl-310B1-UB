#!/usr/bin/env bash
set -euo pipefail

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    echo "Usage: bash $0 [context_tokens [output_dir]]"
    exit 0
fi
if (( $# > 2 )); then
    echo "Usage: bash $0 [context_tokens [output_dir]]" >&2
    exit 2
fi

context=${1:-512}
if ! [[ "$context" =~ ^[1-9][0-9]*$ ]] || (( context < 8 )); then
    echo "The context must be an integer of at least 8 tokens." >&2
    exit 2
fi

task_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$task_dir/../.." && pwd)
cache="$HOME/.cache/tilelang-qwen3_5"
output=${2:-"$cache/om/stateful-$context"}
if [[ -e "$output" || -L "$output" ]]; then
    echo "Output already exists: $output. Choose a new output directory." >&2
    exit 2
fi

# CANN's environment script accepts unset variables.
set +u
source "$repo/ascend310b/run_310b.sh"
set -u
unset GE_INIT_DISABLE ACL_OP_INIT_MODE
export PYTHONPATH="$cache/onnx-deps:$cache/deps:$PYTHONPATH"
export MAX_COMPILE_CORE_NUMBER=${MAX_COMPILE_CORE_NUMBER:-4}
if ! python -c 'import onnx'; then
    echo "Install ONNX into the model cache with the TileLang Python:" >&2
    echo "python -m pip install --no-deps --target '$cache/onnx-deps' onnx==1.17.0" >&2
    exit 1
fi

mkdir -p -- "$(dirname -- "$output")"
output=$(cd -- "$(dirname -- "$output")" && pwd)/$(basename -- "$output")
stage=$(mktemp -d "$(dirname -- "$output")/.qwen-om-build.XXXXXX")
mkdir -- "$stage/models"
cd -- "$stage"
echo "Building Qwen3.5 OMs in $stage"

build() {
    local name=$1 width=$2
    python -u "$task_dir/om/export_qwen_om.py" \
        "$cache/weights" "$name.onnx" --width "$width" --context "$context" \
        2>&1 | tee "export-$name.log"
    atc --model="$name.onnx" --framework=5 --output="$name" --soc_version=Ascend310B1 \
        --precision_mode=allow_fp32_to_fp16 --disable_reuse_memory=1 \
        2>&1 | tee "atc-$name.log"
    mv -- "$name.om" "models/$name.om"
}

build decode 1
build prefill 8
mv -T -n -- models "$output"
if [[ -d models ]]; then
    echo "Output appeared while building. Built models are in $stage/models." >&2
    exit 2
fi
cd -- "$repo"
rm -r -- "$stage"
echo "Built $output/{decode,prefill}.om"
