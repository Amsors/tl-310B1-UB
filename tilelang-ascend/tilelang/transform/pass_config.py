# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
# TODO: Add more documentation for each pass config

from __future__ import annotations

from enum import Enum


class PassConfigKey(str, Enum):
    """Pass configuration keys for TileLang compiler."""

    # TileLang specific configs
    TL_SIMPLIFY = "tl.Simplify"
    """Enable/disable TileLang simplification passes. Default: True"""

    TL_DYNAMIC_ALIGNMENT = "tl.dynamic_alignment"
    """Memory alignment requirement for dynamic shapes. Default: 16"""

    TL_DISABLE_DYNAMIC_TAIL_SPLIT = "tl.disable_dynamic_tail_split"
    """Disable dynamic tail splitting optimization. Default: False"""

    TL_DISABLE_WARP_SPECIALIZED = "tl.disable_warp_specialized"
    """Disable warp specialization optimization. Default: False"""

    TL_CONFIG_INDEX_BITWIDTH = "tl.config_index_bitwidth"
    """Bitwidth for configuration indices. Default: 32"""

    TL_DISABLE_TMA_LOWER = "tl.disable_tma_lower"
    """Disable TMA (Tensor Memory Access) lowering. Default: False"""

    TL_DISABLE_SAFE_MEMORY_ACCESS = "tl.disable_safe_memory_legalize"
    """Disable safe memory access optimization. Default: False"""

    TL_DEBUG_MERGE_SHARED_MEMORY_ALLOCATIONS = "tl.debug_merge_shared_memory_allocations"
    """Enable debug information for merge shared memory allocations. Default: False"""

    TL_ASCEND_AUTO_SYNC = "tl.ascend_auto_sync"
    """Enable/disable TileLang AscendSyncInsert pass. Default: False"""

    TL_ASCEND_AUTO_SYNC_VS = "tl.ascend_auto_sync_vs"
    """Enable/disable TileLang AscendSyncInsertVS pass. Default value setted dynamically according target"""

    TL_ASCEND_MEMORY_PLANNING = "tl.ascend_memory_planning"
    """Enable/disable TileLang AscendMemoryPlanning pass. Default: False"""

    TL_ASCEND_UB_STRATEGY = "tl.ascend_ub_strategy"
    """Override UB placement with 'reuse' (first fit), 'compact' (also try size and
    interference order), 'search' (bounded reordering on compact overflow)
    or 'inplace' (compact with M300 full FP32 Add/Div coalescing).
    The empty string follows TL_ASCEND_MEMORY_PLANNING. Manual-sync kernels need
    full barriers for reuse. M300 AscendC requests the planned span from InitBuffer."""

    TL_ASCEND_UB_PATH_STEPS = "tl.ascend_ub_path_steps"
    """Optional critical path search after 'search' fails. Disabled at 0 (default).
    Allows up to 262144 iterations for at most 64 UB tiles without fixed offsets."""

    TL_ASCEND_UB_BUDGET = "tl.ascend_ub_budget"
    """Optional UB span limit in bytes, including alignment and fixed addresses.
    Zero keeps the compiler limit. A positive value requires an explicit UB
    strategy, 32-byte alignment and cannot increase the platform budget.
    This limit participates in placement, including retries and path search."""

    TL_ASCEND_UB_LOOP_REUSE = "tl.ascend_ub_loop_reuse"
    """Use per-iteration lifetimes for fully overwritten temporary buffers
    in flat, positive constant-trip serial loops. Requires an explicit UB
    strategy and auto sync on M300. Disabled by default."""

    TL_ASCEND_UB_LIVE_RANGE_SPLIT = "tl.ascend_ub_live_range_split"
    """Split independent full definitions of dense FP32 UB temporaries.
    Opt-in for M300 AscendC with compact placement and automatic sync.
    Set TL_ASCEND_UB_LOOP_REUSE to include flat positive-trip serial loops.
    Keep the original kernel unless the split plan reduces its UB span."""

    TL_ASCEND_UB_SPLIT_DMA = "tl.ascend_ub_split_dma"
    """Also try independent 2D FP16 GM-to-UB loads followed by full casts.
    Requires TL_ASCEND_UB_LIVE_RANGE_SPLIT and TL_ASCEND_UB_LOOP_REUSE.
    Incomplete or padded rows are excluded. Disabled by default."""

    TL_ASCEND_UB_SPLIT_ELEMENTWISE = "tl.ascend_ub_split_elementwise"
    """Also try splitting FP32 definitions involving full Fill, Sub,
    Reciprocal, Maxs and Mins. Requires TL_ASCEND_UB_LIVE_RANGE_SPLIT.
    Evaluated independently of the DMA candidate. Disabled by default."""

    TL_ASCEND_UB_SPLIT_BROADCAST = "tl.ascend_ub_split_broadcast"
    """Recognize full aligned FP32 broadcast definitions and compact reads
    when splitting UB lifetimes. Requires TL_ASCEND_UB_LIVE_RANGE_SPLIT and
    TL_ASCEND_UB_LOOP_REUSE. Disabled by default."""

    TL_ASCEND_UB_FUSE_BROADCAST_MUL = "tl.ascend_ub_fuse_broadcast_mul"
    """Consume compact FP32 vectors in place of fully covered Broadcast
    temporaries on the right of Mul. Select "axis0", "axis1", or "both".
    Requires M300 AscendC, compact placement and automatic synchronization.
    For flat serial loops enable TL_ASCEND_UB_LOOP_REUSE. Empty by default."""

    TL_ASCEND_UB_VECTOR_BROADCAST = "tl.ascend_ub_vector_broadcast"
    """Select row copies or vector fills for aligned 2D FP32 UB broadcasts
    on M300 with automatic synchronization. Independent of UB splitting.
    Keeps the original layout and both full barriers. Disabled by default."""

    TL_ASCEND_UB_REWRITE_POLICY = "tl.ascend_ub_rewrite_policy"
    """Opt in to M300 UB candidate selection with m300_ub_policy().
    "capacity" retains a fitting baseline and otherwise enables the full
    broadcast and elementwise pass. "balanced" also screens dense loop-local
    multiplies and tries protected last-use coalescing under pressure.
    "coalesce" probes the latter on its own. Empty keeps manual options."""

    TL_ASCEND_AUTO_CV_COMBINE = "tl.ascend_auto_cv_combine"
    """Enable/disable TileLang CombineCV pass. Default: True.

    Infer Cube/Vector ownership for unscoped Ascend operations while respecting
    explicit ``T.Scope("C")`` and ``T.Scope("V")`` annotations. When disabled,
    resource-specific operations require explicit scopes.
    """

    TL_ASCEND_VECTOR_MASK_REUSE = "tl.ascend_vector_mask_reuse"
    """Reuse compatible A2/A3 AscendC Vector-mask state. Default: True.

    When False, each selected Vector terminal rebuilds its full required mask.
    """

    TL_ASCEND_AUTO_CV_SYNC = "tl.ascend_auto_cross_core_sync"
    """Enable/disable TileLang Auto CV Synchronization. Default: False"""

    TL_ASCEND_TAIL_MASK = "tl.ascend_tail_mask"
    """Enable/disable the Ascend tail-block valid-region scheme
    (AscendTailMaskPropagation): rewrites supported vector, compare/select,
    broadcast, and reduce ops on a UB tail tile to compute only the valid
    region. Opt-in so non-tail kernels are unaffected. Default: False"""

    TL_ASCEND_PTO_USE_PIPE_IN_CV_COPY = "tl.ascend_pto_use_pipe_in_cv_copy"
    """Enable PTO copy-through-pipe path in cross CV copy. When False, PTO falls back to copy-through-GM path. Default: True"""

    TL_ASCEND_EXCEPTION_DUMP = "tl.ascend_exception_dump"
    """Enable/disable AI CORE exception dump callback. Requires a CANN version
    that provides aclrtExceptionInfoCallbackRegister / aclrtGetArgsFromExceptionInfo.
    Default: False"""

    # TIR related configs
    TIR_ENABLE_EQUIV_TERMS_IN_CSE = "tir.enable_equiv_terms_in_cse_tir"
    """Enable equivalent terms in TIR Common Subexpression Elimination. Default: True"""

    TIR_DISABLE_CSE = "tir.disable_cse_tir"
    """Disable TIR Common Subexpression Elimination. Default: False"""

    TIR_SIMPLIFY = "tir.Simplify"
    """Enable/disable TIR simplification passes. Default: True"""

    TIR_DISABLE_STORAGE_REWRITE = "tir.disable_storage_rewrite"
    """Disable storage rewrite optimization. Default: False"""

    TIR_DISABLE_VECTORIZE = "tir.disable_vectorize"
    """Disable vectorization optimization. Default: False"""

    TIR_USE_ASYNC_COPY = "tir.use_async_copy"
    """Enable asynchronous memory copy operations. Default: True"""

    TIR_ENABLE_DEBUG = "tir.enable_debug"
    """Enable debug information in generated code. Default: False"""

    TIR_MERGE_STATIC_SMEM = "tir.merge_static_smem"
    """Merge static shared memory allocations. Default: True"""

    TIR_ADD_LOWER_PASS = "tir.add_lower_pass"
    """Additional lowering passes to be applied. Default: None"""

    TIR_NOALIAS = "tir.noalias"
    """Enable pointer non-aliasing assumptions. Default: True"""

    CUDA_KERNELS_OUTPUT_DIR = "cuda.kernels_output_dir"
    """Output directory for generated CUDA kernels. Default: empty string"""


from tvm.target import Target
from os import environ
from logging import getLogger

logger = getLogger(__name__)

_TARGET_PASS_DEFAULTS: dict[str, dict[str, bool]] = {
    "ascendc": {},
    "pto": {
        PassConfigKey.TL_ASCEND_AUTO_SYNC_VS: True,
    },
}

# A process-wide experiment setting lets existing JIT workloads use the same
# policy without mutating individual decorators or invalidating their local caches.
_UB_STRATEGY = environ.get("TL_ASCEND_UB_STRATEGY", "")


def _resolve_target_model(target: str | Target) -> str:
    """Extract the effective target model string from a target argument.

    Returns one of: 'ascendc', 'pto', 'auto', 'cuda', 'hip', 'llvm', etc.
    For :class:`tvm.target.Target` inputs, returns ``target.model``;
    for strings, returns the string as-is.

    Parameters
    ----------
    target : Union[str, Target]
        User-specified target. May be ``"auto"``, ``"ascendc"``, ``"pto"``,
        a TVM ``Target`` object, or other backend strings.

    Returns
    -------
    str
        The effective target model string. Empty string if target is falsy.
    """
    if isinstance(target, Target):
        return getattr(target, "model", "") or ""
    return target or ""


def _apply_target_pass_defaults(
    target: str | Target,
    pass_configs: dict | None,
) -> dict:
    """Fill in per-target default values for pass_configs keys not set by the user.

    Returns a new dict; the input is not modified. User-explicit settings
    always take priority over per-target defaults.

    Parameters
    ----------
    target : Union[str, Target]
        User-specified target. ``"auto"`` is treated as ``"ascendc"``
    pass_configs : Optional[dict]
        User-provided pass_configs dict. May be ``None``.

    Returns
    -------
    dict
        A new dict with per-target defaults applied for any keys the user
        did not explicitly set.
    """
    configs = {}
    if pass_configs:
        for k, v in pass_configs.items():
            configs[k.value if hasattr(k, "value") else k] = v

    model = _resolve_target_model(target)
    effective = "ascendc" if model in ("auto", "") else model
    if effective == "ascendc" and _UB_STRATEGY:
        configs.setdefault(PassConfigKey.TL_ASCEND_UB_STRATEGY.value, _UB_STRATEGY)
    defaults = _TARGET_PASS_DEFAULTS.get(effective, {})

    for key_str, val in defaults.items():
        raw_key = key_str.value if hasattr(key_str, "value") else key_str
        if raw_key not in configs:
            configs[raw_key] = val

    return configs


# Framework-derived Bisheng options for a single kernel. Historically the VS-sync
# pairing (#1346) was applied by writing TL_CCE_* into ``os.environ``, which leaked
# across kernels (#1386); it is now derived per kernel here and turned into compile
# flags by ``LibraryGenerator.resolve_compile_flags``. ``os.environ`` is only read.
_DEFAULT_COMPILER_OPTIONS = {"cce_auto_sync": True, "opt_level": 2, "pto_debug": False}


def _coerce_opt_level(value) -> int:
    text = str(value).strip()
    if text not in ("0", "1", "2", "3"):
        raise ValueError(f"Invalid opt_level={value!r}, expected one of: 0, 1, 2, 3")
    return int(text)


def normalize_compiler_options(pass_configs=None) -> dict:
    """Derive a kernel's Bisheng options: ``{cce_auto_sync, opt_level, pto_debug}``.

    Resolved from ``pass_configs`` (``TL_ASCEND_AUTO_SYNC_VS`` pairs with
    ``cce_auto_sync=False`` / ``opt_level=3``, preserving #1346) and the
    ``TL_CCE_AUTO_SYNC`` / ``TL_CCE_OPT_LEVEL`` / ``TL_PTO_DEBUG`` env vars. The env
    vars are lenient read-only fallbacks keeping their exact pre-existing semantics
    -- only ``"off"`` disables auto-sync, only ``"1"`` enables PTO debug -- so a
    malformed value never raises and a stray env var cannot break a compile for a
    target that ignores the option. Never mutates ``os.environ``.

    These are the framework's defaults; callers override the resulting flags via
    ``compile_flags``, which are appended last (bisheng is last-wins).
    """
    resolved = dict(_DEFAULT_COMPILER_OPTIONS)

    # VS sync pairs with cce-auto-sync=off + O3 (#1346).
    if pass_configs and pass_configs.get(PassConfigKey.TL_ASCEND_AUTO_SYNC_VS, False):
        resolved.update(cce_auto_sync=False, opt_level=3)

    env_auto_sync = environ.get("TL_CCE_AUTO_SYNC")
    if env_auto_sync is not None:
        resolved["cce_auto_sync"] = env_auto_sync.strip().lower() != "off"
    env_opt_level = environ.get("TL_CCE_OPT_LEVEL")
    if env_opt_level is not None:
        resolved["opt_level"] = _coerce_opt_level(env_opt_level)
    env_pto_debug = environ.get("TL_PTO_DEBUG")
    if env_pto_debug is not None:
        resolved["pto_debug"] = env_pto_debug.strip() == "1"

    return resolved


def process_default_pass_config(target, pass_configs):
    return _apply_target_pass_defaults(target, pass_configs)
