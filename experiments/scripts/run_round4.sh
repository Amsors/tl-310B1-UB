#!/usr/bin/env bash
# Run on the 310B1 board after building the compiler. Use a fresh output path.
set -eo pipefail
if [[ $# -lt 1 ]]; then
    echo "Usage: bash $0 OUTPUT [scan traces pass models lstm quant rms fixed calibration select validation selected hidden alignment qwen25 qwen35 audit]" >&2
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
    set -- scan traces pass models lstm quant rms fixed calibration select validation selected hidden alignment audit
fi

function benchmark_round4_stage() {
    local suite=$1 stage=$2
    local folder="$out/$suite"
    local prefix="$folder/$stage"
    mkdir -p -- "$folder"
    if [[ -e "$prefix" || -e "$prefix.jsonl" || -e "$prefix.log" ]]; then
        echo "Existing $suite/$stage in $out. Choose a fresh path." >&2
        return 1
    fi
    local job=("$(command -v python)" experiments/scripts/bench_round4.py "$prefix.jsonl"
               "$suite" "$stage")
    if [[ $stage == profile* ]]; then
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
        scan) python experiments/scripts/scan_round4.py "$out/scan.jsonl" ;;
        traces) python experiments/scripts/trace_round4.py "$out/traces.jsonl" ;;
        pass) python experiments/scripts/time_round4_pass.py "$out" --run ;;
        models) python experiments/scripts/scan_round4_models.py "$out" --run ;;
        quant|lstm|rms)
            python experiments/scripts/check_round4.py "$job" "$out/$job.jsonl" ;;
        fixed|calibration|validation|hidden|alignment)
            for stage in prepare main repeat profile profile2; do
                benchmark_round4_stage "$job" "$stage"
            done ;;
        fixed/*|calibration/*|validation/*|hidden/*|alignment/*)
            benchmark_round4_stage "${job%/*}" "${job#*/}" ;;
        select) python experiments/scripts/select_round4.py "$out" ;;
        selected) python experiments/scripts/check_round4_selection.py "$out" --run ;;
        qwen25|qwen35)
            qwen="$HOME/.cache/tilelang-qwen"
            if [[ $job == qwen35 ]]; then qwen="${qwen}3_5"; fi
            HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONPATH="$qwen/deps:$PYTHONPATH" \
                python experiments/scripts/qwen_round4.py "$job" "$out" --weights "$qwen/weights" ;;
        audit)
            if [[ ! -e "$out/explore.html" ]]; then
                python -S experiments/scripts/view_round4.py "$out"
            fi
            python -S experiments/scripts/audit_round4.py "$out" --all ;;
        *) echo "Unexpected job $job" >&2; exit 2 ;;
    esac
done
