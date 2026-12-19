# Licensed under the MIT License.
"""Select an M300 JIT specialization using the actual UB planner, without running it."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from hashlib import sha256
import re

import tilelang
from tilelang import tvm
from tilelang.transform.pass_config import process_default_pass_config

M300_UB_BYTES = 196352


def m300_ub_policy(policy: str = "balanced", *, budget: int = M300_UB_BYTES) -> dict:
    """Build a fresh pass_configs mapping for a single M300 AscendC kernel.

    Both policies start with compact placement, loop reuse and independent
    FP32/DMA definitions. "capacity" tries the full extra rewrite only on
    overflow. "balanced" also screens repeated short-row broadcasts for
    fusion and can rescue straight-line FP32 chains by coalescing last uses.
    "coalesce" isolates the latter for analysis even at a generous budget.

    These flags preserve the supplied tile and its reduction order. Use
    select_ub_tile to compare compatible specializations. Manual broadcast
    splitting, elementwise splitting and fusion flags are mutually exclusive
    with this controller. No defaults are changed outside this mapping.
    """
    if policy not in ("capacity", "balanced", "coalesce"):
        raise ValueError(f"Unknown M300 UB rewrite policy: {policy!r}")
    if type(budget) is not int or not 0 < budget <= M300_UB_BYTES or budget % 32:
        raise ValueError(f"UB budget must be a positive multiple of 32 up to {M300_UB_BYTES} bytes")
    return {
        "tl.ascend_auto_sync": True,
        "tl.ascend_ub_strategy": "compact",
        "tl.ascend_ub_budget": budget,
        "tl.ascend_ub_loop_reuse": True,
        "tl.ascend_ub_live_range_split": True,
        "tl.ascend_ub_split_dma": True,
        "tl.ascend_ub_vector_broadcast": True,
        "tl.ascend_ub_rewrite_policy": policy,
    }


@dataclass(frozen=True)
class UBTile:
    """A feasible specialization and its preceding capacity failures."""

    args: tuple
    budget: int
    peak: int
    live: int
    rejected: tuple
    source_sha256: str
    _prim: tvm.tir.PrimFunc = field(repr=False)
    _jit: object = field(repr=False)
    _config: dict = field(repr=False)

    def compile(self):
        """Compile the chosen PrimFunc with exactly the flags used during selection."""
        jit = self._jit
        kernel = tilelang.compile(
            self._prim,
            target="ascendc",
            platform="M300",
            target_host=jit.target_host,
            execution_backend=jit.execution_backend,
            pass_configs=dict(self._config),
            compile_flags=jit.compile_flags,
            out_idx=jit.out_idx,
            workspace_idx=jit.workspace_idx,
            verbose=jit.verbose,
        )
        if sha256(kernel.get_kernel_source().encode()).hexdigest() != self.source_sha256:
            raise RuntimeError("Compiled kernel differs from the UB candidate selected by lowering")
        return kernel


def _interface(prim):
    # Tile sizes may change; the caller's global-memory contract may not.
    return tuple(
        (str(b.dtype), tuple(map(str, b.shape)), tuple(map(str, b.strides)))
        if (b := prim.buffer_map.get(p)) is not None
        else str(p.dtype)
        for p in prim.params
    )


def select_ub_tile(
    factory: Callable,
    candidates: Iterable[tuple],
    *,
    budget: int,
    pass_configs: dict | None = None,
) -> UBTile:
    """Lower legal argument tuples in caller preference order and stop at the first fit.

    The factory must be a TileLang JIT function producing one M300 AscendC kernel.
    Candidates must implement identical operations on the same inputs and outputs.
    The order is a cost model supplied by the caller, not a latency measurement.
    Only explicit UB budget failures advance the search. Other errors propagate.
    """
    if not isinstance(budget, int) or not 0 < budget <= M300_UB_BYTES or budget % 32:
        raise ValueError(f"UB budget must be a positive multiple of 32 up to {M300_UB_BYTES} bytes")
    jit = factory.__jit_impl__
    config = process_default_pass_config("ascendc", jit.pass_configs)
    config.update(pass_configs or {})
    config.setdefault("tl.ascend_ub_strategy", "compact")
    config["tl.ascend_ub_budget"] = budget
    rejected = []
    interface = None
    for args in candidates:
        args = tuple(args)
        prim = factory.__wrapped__(*args)
        current = _interface(prim)
        if interface is None:
            interface = current
        elif current != interface:
            raise ValueError(f"Tile candidate {args} changes the kernel interface")
        with tvm.transform.PassContext(opt_level=3, config=config):
            try:
                lowered = tilelang.lower(
                    prim, target="ascendc", target_host=jit.target_host, platform="M300"
                )
            except tvm.error.TVMError as exc:
                overflow = re.search(
                    r"UB layout exceeds budget: (\d+) bytes, lower bound (\d+), limit (\d+)",
                    str(exc),
                )
                if not overflow or int(overflow[3]) != budget:
                    raise
                rejected.append((args, int(overflow[1]), int(overflow[2])))
                continue
        ((_, func),) = lowered.device_mod.functions_items()
        attrs = func.attrs
        span = int(attrs["tl.ascend_ub_bytes"])
        live = int(attrs["tl.ascend_ub_live_bytes"])
        if not 0 <= live <= span <= budget:
            raise RuntimeError(f"Invalid UB plan for candidate {args}")
        digest = sha256(lowered.kernel_source.encode()).hexdigest()
        return UBTile(args, budget, span, live, tuple(rejected), digest, prim, jit, config)
    detail = ""
    if rejected:
        smallest = min(span for _, span, _ in rejected)
        lower = min(live for _, _, live in rejected)
        detail = f", smallest attempted span {smallest}, minimum live bound {lower}"
    raise ValueError(
        f"No candidate for {factory.__name__} fits {budget} UB bytes ({len(rejected)} tried{detail})"
    )
