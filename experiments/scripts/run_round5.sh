#!/usr/bin/env bash
# Reuse one build and one fresh JIT cache throughout the experiment.
set -eo pipefail
if [[ $# -lt 1 ]]; then
    echo "Usage: bash $0 OUTPUT [grid select scan models traces pass counts fixed rows hidden width bert fold split-grid split audit]" >&2
    exit 2
fi
mkdir -p -- "$1"
out=$(cd -- "$1" && pwd)
shift
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
source ascend310b/run_310b.sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 TL_PLATFORM=M300
export PYTHONUNBUFFERED=1 TILELANG_CACHE_DIR="$out/cache"
export LD_LIBRARY_PATH="$PWD/tilelang-ascend/build/tvm:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$PWD/models:$PWD/experiments/scripts:$PYTHONPATH"
unset TL_ASCEND_UB_STRATEGY TILELANG_LIBRARY_PATH TL_CCE_AUTO_SYNC TL_CCE_OPT_LEVEL
if [[ $# == 0 ]]; then
    set -- grid select scan models traces pass counts fixed rows hidden width audit
fi

function run_m300_measurement() {
    local suite=$1 stage=$2
    local folder="$out/$suite"
    local prefix="$folder/$stage"
    case "$stage" in
        prepare|main|repeat|pilot|profile|profile2) ;;
        *) echo "Unrecognized stage $stage" >&2; return 2 ;;
    esac
    mkdir -p -- "$folder"
    if [[ -e "$prefix" || -e "$prefix.jsonl" || -e "$prefix.log" ]]; then
        echo "Existing $suite/$stage. Use a fresh output path." >&2
        return 1
    fi
    local job=("$(command -v python)" experiments/scripts/bench_round5.py "$prefix.jsonl"
               "$suite" "$stage")
    if [[ $suite == bert || $suite == fold ]]; then
        if [[ $stage == pilot ]]; then
            echo "BERT uses fixed choices and has no pilot" >&2
            return 2
        fi
        local -x HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
        local -x PYTHONPATH="$HOME/.cache/tilelang-qwen/deps:$PYTHONPATH"
        local driver=experiments/scripts/bert_round5.py
        if [[ $suite == fold ]]; then
            driver=experiments/scripts/bench_round5_fold.py
        fi
        job=("$(command -v python)" "$driver" "$out" "$stage")
    fi
    if [[ $stage == pilot || $stage == profile* ]]; then
        mkdir -- "$prefix"
        msprof --output="$prefix" --task-time=on "${job[@]}" 2>&1 | tee "$prefix.log"
        local cli="$ASCEND_HOME_PATH/tools/profiler/profiler_tool/analysis/msprof/msprof.py"
        local traces=("$prefix"/PROF_*)
        [[ ${#traces[@]} == 1 && -d ${traces[0]} ]]
        python "$cli" import -dir "${traces[0]}" 2>&1 | tee "$prefix-import.log"
        python "$cli" export summary -dir "${traces[0]}" --format csv 2>&1 | tee "$prefix-export.log"
    else
        "${job[@]}" 2>&1 | tee "$prefix.log"
    fi
}

for job in "$@"; do
    case $job in
        grid) python experiments/scripts/plan_round5.py "$out" ;;
        split-grid) python experiments/scripts/plan_round5.py "$out" --split ;;
        select) python experiments/scripts/select_round5.py "$out" ;;
        traces) python experiments/scripts/trace_round5.py "$out" ;;
        counts) python experiments/scripts/count_round5.py "$out" ;;
        scan|models|pass) python experiments/scripts/scan_round5.py "$out" "$job" ;;
        fixed|rows|hidden|width|split)
            for stage in prepare main repeat pilot profile profile2; do
                run_m300_measurement "$job" "$stage"
            done ;;
        fixed/*|rows/*|hidden/*|width/*|bert/*|fold/*|split/*)
            run_m300_measurement "${job%/*}" "${job#*/}" ;;
        bert|fold)
            for stage in prepare main repeat profile profile2; do
                run_m300_measurement "$job" "$stage"
            done ;;
        audit) python -S experiments/scripts/audit_round5.py "$out" ;;
        *) echo "Unexpected job $job" >&2; exit 2 ;;
    esac
done
