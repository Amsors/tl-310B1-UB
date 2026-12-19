"""Shared, deterministic inputs for the M300 broadcast and pointwise experiments."""

from audit_round3 import BUDGET as BUDGET, DATA as R3, read
from common import EXPERIMENTS

DATA = EXPERIMENTS / "round4"
SPLIT = "tl.ascend_ub_live_range_split"
DMA = "tl.ascend_ub_split_dma"
VECTOR = "tl.ascend_ub_vector_broadcast"
KILL = "tl.ascend_ub_split_broadcast"
POINT = "tl.ascend_ub_split_elementwise"
FUSE = "tl.ascend_ub_fuse_broadcast_mul"
BASE = {SPLIT: True, DMA: True, VECTOR: True}
ARMS = {
    "r3": {},
    "broadcast": {KILL: True},
    "point": {POINT: True},
    "axis0": {KILL: True, FUSE: "axis0"},
    "axis1": {KILL: True, FUSE: "axis1"},
    "both": {KILL: True, POINT: True, FUSE: "both"},
    "fusion_only": {SPLIT: False, DMA: False, FUSE: "both"},
}


def quant_args(m: int, n: int, rows: int, width: int) -> tuple:
    padded_m = (m + rows - 1) // rows * rows
    padded_n = (n + width - 1) // width * width
    return m, n, padded_m, padded_n, rows, width, 1e-6, "float16"


def supports_int8_store(args):
    """Necessary guard from copy_ub_to_gm for the quantization Y tile.

    The UB pitch equals the column tile in bytes. A sub-block contains
    rows/2 records. Non-32-byte pitches require one fully packed burst.
    """
    _, n, _, _, rows, width = args[:6]
    return width % 32 == 0 or (n == width and rows // 2 * width <= 65535)


def lstm_args(h: int, dtype: str) -> tuple:
    return 16, h, h, h, h * 4, 0, 0, 2, dtype


# Compare twice as many independent rows at a fixed reduction width.
# Record every policy's placement even when it cannot be timed.
ROW_CASES = (
    (32, 2016, 32, 672),
    (64, 960, 64, 320),
    (128, 480, 128, 160),
    (128, 1280, 32, 640),
    (128, 1280, 64, 320),
    (128, 1280, 128, 160),
)


def survey():
    for row in read(R3 / "dma-scan.jsonl")[1:-1]:
        yield row["group"], row["family"], tuple(row["args"]), row["split"]
    # Every other survey is reported separately. Include both neighbours of
    # each expected capacity cliff and quantization tiles with one to three trips.
    for m, lo, hi in ((16, 1024, 1392), (32, 512, 704), (64, 256, 384)):
        for trips in (1, 2, 3):
            for width in range(lo, hi + 1, 16):
                yield (
                    "boundary",
                    "quant_norm",
                    quant_args(m, trips * width, m, width),
                    None,
                )
    for dtype in ("float16", "float"):
        for h in (4864, 5888, 6080, 6144, 6208):
            yield "hidden", "lstm", lstm_args(h, dtype), None
    for args in ROW_CASES:
        yield "rows", "quant_norm", quant_args(*args), None


def span(row):
    return row.get("peak", row.get("attempted"))


# Representative small, near-limit and recovered configurations. The
# reference uses the previous compiler policy on whole independent columns.
LSTM_SIZES = (512, 4096, 4864, 5120, 6080)


# m, n, row tile, column tile. The fixed-width reference changes only the
# number of independent rows when the old plan exceeds capacity.
QUANT_CASES = (
    (16, 1024, 16, 1024),
    (16, 2048, 16, 1024),
    (16, 3072, 16, 1024),
    (32, 1024, 32, 512),
    (64, 512, 64, 256),
    (16, 2176, 16, 1088),
    (32, 1152, 32, 576),
    (32, 640, 32, 640),
    (32, 1280, 32, 640),
    (64, 960, 64, 320),
    (16, 2688, 16, 1344),
    (32, 2016, 32, 672),
    (64, 336, 64, 336),
    (128, 480, 128, 160),
    (31, 1001, 16, 512),
)
QUANT_OFF = {(16, 2048), (16, 2688), (32, 2016), (64, 336)}


def rms_cases():
    for row in read(R3 / "dma-scan.jsonl")[1:-1]:
        if row["group"] == "examples" and row["family"] == "rms":
            yield tuple(row["args"])
