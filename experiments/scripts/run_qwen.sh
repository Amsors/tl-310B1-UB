#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
source ascend310b/run_310b.sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
model=$1
shift
case "$model" in
    qwen25|qwen35)
        if [[ $model == qwen25 ]]; then
            model_cache="$HOME/.cache/tilelang-qwen"
        else
            model_cache="$HOME/.cache/tilelang-qwen3_5"
        fi
        if [[ $1 == om ]]; then
            exec env -u GE_INIT_DISABLE -u ACL_OP_INIT_MODE \
                "${OM_PYTHON:-$HOME/workspace/run-qwen/.venv/bin/python}" \
                "experiments/scripts/bench_$model.py" "$@"
        fi
        export PYTHONPATH="$PWD/models:$model_cache/deps:$PYTHONPATH"
        export TILELANG_CACHE_DIR="${EXPERIMENT_JIT_DIR:-$model_cache/jit}"
        if [[ $model == qwen35 && $1 == check ]]; then
            shift
            exec python experiments/scripts/check_qwen35.py "$@"
        fi
        exec python "experiments/scripts/bench_$model.py" "$@"
        ;;
    *) echo "Expected qwen25 or qwen35" >&2; exit 2 ;;
esac
