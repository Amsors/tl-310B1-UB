#!/usr/bin/env bash
# Run from a built 310B1 checkout. Each stage uses fresh result filenames.
set -eo pipefail
if [[ $# == 0 || $1 == --help ]]; then
    echo "After report, use OUTPUT replicate [decoder vocab quant-time wide resnet bert selection timings] for a second order."
    echo "Use OUTPUT switch-bert switch-rn switch-bert-repeat switch-rn-repeat ablation after report for shared-weight ablations."
    echo "Use OUTPUT instance-bert instance-rn instance-bert-repeat instance-rn-repeat instances after report for copy controls."
    echo "Usage: bash $0 OUTPUT [smoke|scan|ties|repeat|loops|depth|quant|quant-pairs|quant-time|bert|resnet|wide|bert-full|bert-extra|rn-full|rn-extra|rn-limits|rn-split|rn-mid|qwen25|vocab|qwen35-base|qwen35|state|decoder|selection|tests|report ...]"
    exit 0
fi
mkdir -p -- "$1"
out=$(cd -- "$1" && pwd)
shift
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
source ascend310b/run_310b.sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1 TL_PLATFORM=M300
export LD_LIBRARY_PATH="$PWD/tilelang-ascend/build/tvm:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$PWD/models:$PWD/experiments/scripts:$PYTHONPATH"
unset TL_ASCEND_UB_STRATEGY TILELANG_LIBRARY_PATH
q2="$HOME/.cache/tilelang-qwen"
q3="$HOME/.cache/tilelang-qwen3_5"
vision="$HOME/.cache/tilelang-ub02/vision:$q2/deps:$PYTHONPATH"
scripts=experiments/scripts
transfer=(linear auto reuse compact search inplace)
root=$out
seed=310
if [[ ${1:-} == replicate ]]; then
    shift
    seed=271828
    out="$root/order-$seed"
    mkdir -p -- "$out"
    if [[ $# == 0 ]]; then
        set -- decoder vocab quant-time wide resnet bert selection timings
    fi
    for stage in "$@"; do
        case "$stage" in
            decoder|vocab|quant-time|wide|resnet|bert|selection|timings) ;;
            *) echo "Unexpected replication stage: $stage" >&2; exit 2 ;;
        esac
    done
elif [[ $# == 0 ]]; then
    set -- scan ties repeat loops depth quant quant-pairs quant-time bert resnet wide bert-full bert-extra rn-full rn-extra rn-limits rn-split rn-mid qwen25 vocab qwen35-base qwen35 state decoder selection tests report
fi

run_logged() {
    local name=$1
    shift
    if [[ -e $out/$name.log || -e $out/$name.jsonl ]]; then
        echo "Existing $name results in $out. Use a fresh output directory." >&2
        return 1
    fi
    "$@" 2>&1 | tee "$out/$name.log"
}

validation=("$root"/{bert-full,bert-extra,rn-full,rn-extra,rn-limits,rn-split,rn-mid}.jsonl)
render_view() {
    local options=()
    if [[ -f $root/order-271828/timings.json ]]; then
        options=(--replication "$root/order-271828")
    fi
    if [[ -f $root/instances.json ]]; then
        options+=(--instances)
    fi
    python "$scripts/view_layout.py" "$root"/{bert-time,rn-time,rn-wide-time}.jsonl \
        --validation "${validation[@]}" --require-validation --qwen "$root" \
        "${options[@]}" --output "$root/ub-layout.html"
}

model_check() {
    local name=$1
    shift
    local cache="$out/jit-$name"
    if [[ -e $cache || -e $out/$name-report.json ]]; then
        echo "Expected a fresh model cache and report for $name" >&2
        return 1
    fi
    TILELANG_CACHE_DIR="$cache" run_logged "$name" python "$@"
    python "$scripts/inspect_ub.py" "$cache" > "$out/$name-report.json"
}

run_regression() {
    local t=tilelang-ascend/testing/python/language
    TL_ASCEND_UB_STRATEGY=inplace python -m pytest -q \
        "$t"/{test_ascend_ub_strategy,test_ascend_sync_insert,test_ascend_compile_flags}.py \
        "$t/test_tilelang_ascend_language_tail_mask_codegen.py" \
        -k 'not auto_sync_pass_prevents_dependency_hazard' || return 1
    python -m pytest -q "$t/test_ascend_memory_planning.py" -k 'not test_npu and not pto' || return 1
    TL_ASCEND_UB_STRATEGY=inplace python -m pytest -q \
        models/qwen3_5/tilelang_backend/test_device_ops.py models/qwen2_5/test_vocab_tiles.py || return 1
    python -m pytest -q experiments/tests/test_ub_transfer.py experiments/tests/test_audit_round2.py
}

for stage in "$@"; do
    echo "Running $stage in $out"
    export TILELANG_CACHE_DIR="$root/jit-transfer"
    case "$stage" in
        scan)
            run_logged scan-final python "$scripts/scan_ub.py" "$out/scan-final.jsonl"
            run_logged scan-boundary python "$scripts/scan_ub.py" "$out/scan-boundary.jsonl" --wy-boundary
            ;;
        ties)
            run_logged ties python "$scripts/replay_ub_ties.py" "$out/ties.jsonl" --expect-stable
            ;;
        repeat)
            for tag in a b; do
                run_logged "repeat-$tag" python "$scripts/stress_ub.py" "$out/repeat-$tag.jsonl" \
                    --cases 400 --seed 316228 --tiles 33 48 --irregular
            done
            ;;
        loops)
            run_logged loop-traces python "$scripts/stress_ub_loops.py" "$out/loop-traces.jsonl"
            ;;
        depth)
            TILELANG_CACHE_DIR="$out/jit-depth" run_logged depth \
                python "$scripts/bench_depthwise_loop.py" "$out/depth.jsonl"
            ;;
        quant)
            TILELANG_CACHE_DIR="$out/jit-quant" run_logged quant-final \
                python "$scripts/bench_quant_loop.py" "$out/quant-final.jsonl" --seeds 101
            ;;
        quant-pairs)
            TILELANG_CACHE_DIR="$out/jit-quant-tiles" run_logged quant-pairs \
                python "$scripts/bench_quant_tiles.py" "$out/quant-pairs.jsonl" --pairs 101 --warmups 0 --repeats 0
            ;;
        quant-time)
            TILELANG_CACHE_DIR="$root/jit-quant-tiles" run_logged quant-time \
                python "$scripts/bench_quant_tiles.py" "$out/quant-time.jsonl" --order-seed "$seed"
            ;;
        smoke)
            PYTHONPATH="$vision" run_logged smoke python "$scripts/bench_transfer.py" bert \
                "$out/smoke.jsonl" --policies linear inplace@5120 --repeats 0 --warmups 0
            python "$scripts/audit_round2.py" "$out/smoke.jsonl"
            ;;
        bert|resnet)
            name=bert-time
            cap=5120
            if [[ $stage == resnet ]]; then name=rn-time; cap=12288; fi
            PYTHONPATH="$vision" run_logged "$name" python "$scripts/bench_transfer.py" "$stage" \
                "$out/$name.jsonl" --policies "${transfer[@]}" "compact@$cap" "inplace@$cap" \
                --repeats 21 --warmups 3 --seed "$seed"
            ;;
        wide)
            PYTHONPATH="$vision" run_logged rn-wide-time python "$scripts/bench_transfer.py" resnet \
                "$out/rn-wide-time.jsonl" --policies inplace inplace@40960 inplace@196352 inplace@12288 inplace@9216 inplace@4096 inplace@1792 \
                --max-bn-rows 32 --repeats 21 --warmups 3 --seed "$seed"
            ;;
        bert-full|rn-full)
            model=bert
            if [[ $stage == rn-full ]]; then model=resnet; fi
            PYTHONPATH="$vision" run_logged "$stage" python "$scripts/eval_transfer.py" "$model" "$out/$stage.jsonl"
            ;;
        bert-extra|rn-extra)
            model=bert
            cap=5120
            if [[ $stage == rn-extra ]]; then model=resnet; cap=12288; fi
            PYTHONPATH="$vision" run_logged "$stage" python "$scripts/eval_transfer.py" \
                "$model" "$out/$stage.jsonl" --policies auto reuse compact search "compact@$cap"
            ;;
        rn-limits)
            PYTHONPATH="$vision" run_logged rn-limits python "$scripts/eval_transfer.py" resnet \
                "$out/rn-limits.jsonl" --max-bn-rows 32 --policies inplace@40960 inplace@196352 inplace@9216
            ;;
        rn-split)
            PYTHONPATH="$vision" run_logged rn-split python "$scripts/eval_transfer.py" resnet \
                "$out/rn-split.jsonl" --max-bn-rows 32 --policies inplace inplace@4096 inplace@1792
            ;;
        rn-mid)
            # Keep a repeated policy across validation processes. @12288
            # selects different widths with 8 and 32 candidate rows.
            PYTHONPATH="$vision" run_logged rn-mid python "$scripts/eval_transfer.py" resnet \
                "$out/rn-mid.jsonl" --max-bn-rows 32 --policies inplace@40960 inplace@12288
            ;;
        qwen25)
            q25=(models/qwen2_5/run_qwen.py "$q2/weights" --npu-embedding --npu-prefill-attention --check)
            PYTHONPATH="$q2/deps:$PYTHONPATH" model_check 25-linear "${q25[@]}"
            for name in plain auto; do
                opts=()
                if [[ $name == auto ]]; then opts=(--vocab-ub-bytes 12608); fi
                TL_ASCEND_UB_STRATEGY=inplace PYTHONPATH="$q2/deps:$PYTHONPATH" \
                    model_check "25-$name" "${q25[@]}" "${opts[@]}"
            done
            ;;
        vocab)
            TL_ASCEND_UB_STRATEGY=inplace PYTHONPATH="$q2/deps:$PYTHONPATH" TILELANG_CACHE_DIR="$root/jit-25-vocab" \
                run_logged 25-vocab python "$scripts/bench_vocab.py" "$out/25-vocab.jsonl" --seed "$seed"
            ;;
        qwen35-base)
            q35=(models/qwen3_5/tilelang_backend/run_qwen.py "$q3/weights" --check --delta-block-steps 8)
            PYTHONPATH="$q3/deps:$PYTHONPATH" model_check 35-linear "${q35[@]}"
            TL_ASCEND_UB_STRATEGY=inplace PYTHONPATH="$q3/deps:$PYTHONPATH" model_check 35-plain "${q35[@]}"
            ;;
        qwen35)
            for choice in auto:34816 low:18432 tight:14400; do
                TL_ASCEND_UB_STRATEGY=inplace PYTHONPATH="$q3/deps:$PYTHONPATH" \
                    model_check "35-${choice%:*}" models/qwen3_5/tilelang_backend/run_qwen.py "$q3/weights" \
                    --check --tile-ub-bytes "${choice#*:}" --delta-block-steps 8
            done
            ;;
        state)
            for name in manual tight; do
                opts=(--ub-chunks 4 --delta-rows 32)
                if [[ $name == tight ]]; then opts=(--tile-ub-bytes 14400); fi
                for mode in real boundaries; do
                    TL_ASCEND_UB_STRATEGY=inplace PYTHONPATH="$q3/deps:$PYTHONPATH" TILELANG_CACHE_DIR="$out/jit-state" \
                        run_logged "35-$name-$mode" python "$scripts/check_qwen35.py" \
                        "$out/35-$name-$mode.jsonl" --mode "$mode" "${opts[@]}"
                done
            done
            ;;
        decoder)
            TL_ASCEND_UB_STRATEGY=inplace PYTHONPATH="$q3/deps:$PYTHONPATH" TILELANG_CACHE_DIR="$root/jit-state" \
                run_logged 35-decoder python "$scripts/bench_decoder_tiles.py" "$out/35-decoder.jsonl" --seed "$seed"
            ;;
        selection)
            # Replay the exact retries from bert, wide, vocab, and decoder.
            run_logged selection python "$scripts/bench_selection.py" "$out/selection.jsonl" --seed "$seed"
            ;;
        timings)
            if [[ $root == "$out" ]]; then
                echo "Use replicate timings for the second timing summary." >&2
                exit 2
            fi
            python "$scripts/audit_round2.py" --sources "$root/generated" --reference-root "$root" \
                "$out"/{bert-time,rn-time,rn-wide-time,quant-time,25-vocab,35-decoder,selection}.jsonl \
                > "$out/timings.json.tmp"
            mv "$out/timings.json.tmp" "$out/timings.json"
            render_view
            ;;
        tests)
            TILELANG_CACHE_DIR="$out/jit-regression" run_logged regression run_regression
            ;;
        switch-bert|switch-rn|switch-bert-repeat|switch-rn-repeat|instance-bert|instance-rn|instance-bert-repeat|instance-rn-repeat)
            arch=${stage#*-}
            program=bench_ablation
            if [[ $stage == instance-* ]]; then program=bench_instances; fi
            switch_seed=314159
            if [[ $arch == *-repeat ]]; then switch_seed=271828; fi
            PYTHONPATH="$vision" run_logged "$stage" python "$scripts/$program.py" \
                "${arch%-repeat}" "$out/$stage.jsonl" --seed "$switch_seed"
            ;;
        instances)
            python "$scripts/audit_round2.py" --sources "$root/generated" \
                "$out"/instance-{bert,rn}{,-repeat}.jsonl > "$out/instances.json.tmp"
            mv "$out/instances.json.tmp" "$out/instances.json"
            if [[ -f $root/summary.json ]]; then render_view; fi
            ;;
        ablation)
            switches=("$out"/{switch-bert,switch-rn}.jsonl)
            if [[ -f $out/switch-bert-repeat.jsonl || -f $out/switch-rn-repeat.jsonl ]]; then
                switches+=("$out"/{switch-bert-repeat,switch-rn-repeat}.jsonl)
            fi
            python "$scripts/audit_round2.py" --sources "$root/generated" \
                "${switches[@]}" > "$out/ablation.json.tmp"
            mv "$out/ablation.json.tmp" "$out/ablation.json"
            ;;
        report)
            python "$scripts/audit_round2.py" \
                --cache-root "$out" --sources "$out/generated" \
                "$out"/{scan-final,scan-boundary,ties,repeat-a,repeat-b,loop-traces,depth,quant-final,quant-pairs,quant-time}.jsonl \
                "$out"/{bert-time,rn-time,rn-wide-time,25-vocab,35-decoder,selection}.jsonl "${validation[@]}" \
                "$out"/35-{manual,tight}-{real,boundaries}.jsonl \
                "$out"/{25-linear,25-plain,25-auto,35-linear,35-plain,35-auto,35-low,35-tight}.log \
                "$out"/{25-linear,25-plain,25-auto,35-linear,35-plain,35-auto,35-low,35-tight}-report.json > "$out/summary.json.tmp"
            mv "$out/summary.json.tmp" "$out/summary.json"
            render_view
            ;;
        *) echo "Unknown stage $stage" >&2; exit 2 ;;
    esac
done
