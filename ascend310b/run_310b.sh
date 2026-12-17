#!/bin/bash
# Environment for running tilelang-ascend on OrangePi AIpro (Ascend 310B1).
# Defaults to CANN 9.0.0; TL_CANN_HOME can select another complete toolkit.
# Usage from the repository root: source ascend310b/run_310b.sh
export ASCEND_HOME_PATH="${TL_CANN_HOME:-/home/HwHiAiUser/workspace/orangepi-ascendnpuir-examples/deps/cann-9.0.0}"
if [[ -f "$ASCEND_HOME_PATH/set_env.sh" ]]; then
    source "$ASCEND_HOME_PATH/set_env.sh"
else
    source "$ASCEND_HOME_PATH/aarch64-linux/script/set_env.sh"
fi
export PATH="$HOME/envs/tilelang/bin:$PATH"
export TL_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../tilelang-ascend" && pwd)"

# Clean PYTHONPATH: drop stale CANN paths from the system environment so a
# CANN 8 tbe (built for Python 3.9) can never shadow the selected toolkit's
# Python packages when TL_CANN_HOME points elsewhere.
_clean_pythonpath() {
    local IFS=':' entries=() p
    read -ra entries <<< "${PYTHONPATH:-}"
    local out=()
    for p in "${entries[@]}"; do
        [[ -z "$p" ]] && continue
        # Skip any path that belongs to a different CANN installation.
        case "$p" in
            /usr/local/Ascend/*|*/ascend-toolkit/*)
                [[ "$p" == "$ASCEND_HOME_PATH"* ]] && out+=("$p")
                ;;
            *) out+=("$p") ;;
        esac
    done
    local joined
    joined=$(IFS=':'; echo "${out[*]}")
    export PYTHONPATH="$TL_ROOT${joined:+:$joined}"
}
_clean_pythonpath

# GE_INIT_DISABLE=1: tilelang's bundled TVM (3rdparty/tvm) and CANN's tbe TVM
# are two incompatible builds that share the same C symbols (TVMFuncRegisterGlobal,
# etc.).  They cannot coexist in the same process.  GE's C++ layer imports tbe
# via Python C API, which triggers the TBEMetaPathFinder redirect
# (tbe.tvm → sys.modules['tvm']) and resolves to tilelang's TVM instead of
# tbe's own.  This causes "Cannot find global function cce.product_init".
# Disable GE to avoid the conflict; reference computations must run on CPU.
export GE_INIT_DISABLE=1
# tilelang's own env: skip aclops lazy init (same rationale).
export ACL_OP_INIT_MODE=1
# The cython JIT wrapper is compiled with $CXX; pin the system g++ so the
# linuxbrew toolchain (newer glibc) is never picked up accidentally.
export CXX=/usr/bin/g++
