#!/usr/bin/env bash
# Use one build and one cache for all stages so processes load identical binaries.
set -eo pipefail
if [[ $# -lt 2 || ! $2 =~ ^(columns|rows)(-vector)?$ ]]; then
    echo "Usage: bash $0 OUTPUT columns|rows|columns-vector|rows-vector [prepare main repeat profile audit]" >&2
    exit 2
fi
mkdir -p -- "$1"
out=$(cd -- "$1" && pwd)
axis=${2%-vector}
extra=()
if [[ $2 == *-vector ]]; then
    extra+=(--broadcast)
fi
shift 2
if [[ $# == 0 ]]; then
    set -- prepare main repeat profile audit
fi
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
source ascend310b/run_310b.sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONUNBUFFERED=1 TL_PLATFORM=M300
export LD_LIBRARY_PATH="$PWD/tilelang-ascend/build/tvm:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$PWD/models:$PWD/experiments/scripts:$PYTHONPATH"
export TILELANG_CACHE_DIR="$out/tiles-cache"
unset TL_ASCEND_UB_STRATEGY TILELANG_LIBRARY_PATH TL_CCE_AUTO_SYNC TL_CCE_OPT_LEVEL
seed=3900
if [[ $axis == rows ]]; then
    seed=3910
    out=$out/rows
    mkdir -p -- "$out"
fi
if [[ ${#extra[@]} -gt 0 ]]; then
    seed=$((seed + 20))
fi
bench=experiments/scripts/bench_split_tiles.py
for stage in "$@"; do
    if [[ $stage == audit ]]; then
        python -S experiments/scripts/audit_split_tiles.py "$out"
        continue
    fi
    prefix="$out/tiles-$stage"
    if [[ $stage == prepare ]]; then
        prefix="$out/tiles-prep"
    fi
    if [[ -e $prefix || -e $prefix.jsonl || -e $prefix.log ]]; then
        echo "Existing $stage data in $out. Choose a fresh output directory." >&2
        exit 1
    fi
    job=("$(command -v python)" "$bench" "$prefix.jsonl" --axis "$axis" "${extra[@]}")
    case $stage in
        prepare) "${job[@]}" --prepare 2>&1 | tee "$prefix.log" ;;
        main) "${job[@]}" --seed "$((seed + 1))" 2>&1 | tee "$prefix.log" ;;
        repeat) "${job[@]}" --seed "$((seed + 2))" 2>&1 | tee "$prefix.log" ;;
        profile)
            mkdir -- "$prefix"
            msprof --output="$prefix" --task-time=on "${job[@]}" --seed "$((seed + 3))" \
                --warmup 2 --repeats 11 --batch 4 --trials 11 2>&1 | tee "$prefix.log"
            # On this board msprof collects on target but skips automatic export.
            cli="$ASCEND_HOME_PATH/tools/profiler/profiler_tool/analysis/msprof/msprof.py"
            traces=("$prefix"/PROF_*)
            [[ ${#traces[@]} == 1 && -d ${traces[0]} ]]
            python "$cli" import -dir "${traces[0]}" 2>&1 | tee "$prefix-import.log"
            python "$cli" export summary -dir "${traces[0]}" --format csv 2>&1 | tee "$prefix-export.log"
            ;;
        *) echo "Unexpected stage $stage" >&2; exit 2 ;;
    esac
done
