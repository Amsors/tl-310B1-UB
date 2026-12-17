#!/bin/bash
# Run the 310B1 elementwise example with generous timeouts.
# torch_npu aclnn ops under GE_INIT_DISABLE=1 can take minutes on first JIT.
set -e
board_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$board_dir/run_310b.sh"
cd -- "$TL_ROOT"
exec timeout 1200 python "$board_dir/examples/elementwise/elementwise_add_310b.py" "$@"
