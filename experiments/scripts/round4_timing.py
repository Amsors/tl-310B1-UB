"""Fixed controls and disjoint calibration/validation shapes for 310B1 timings."""

from dataclasses import dataclass

from round4_cases import ROW_CASES, lstm_args, quant_args, rms_cases

# Predeclare the validation grid before fitting coefficients. Columns are
# multiples of 32 including for the INT8 writeback. The old 16-row policy
# chooses the largest dividing multiple of 64, capped at 1024.
CALIBRATION = (128, 4096)
VALIDATION = {
    (128, 1024): (64, 128, 256, 512, 1024),
    (128, 1920): (64, 96, 128, 160, 192, 320, 640, 960),
    (128, 8192): (64, 128, 256, 512, 1024),
    (64, 2560): (64, 128, 160, 256, 320, 512, 640, 1280),
    (32, 1152): (64, 96, 128, 192, 288, 384, 576),
    (16, 2176): (64, 128, 544, 1088),
}
# Follow-up after seeing the 128 x 1920 validation miss. Vary W at fixed
# R = M. Include a non-power-of-two multiple of 64, and a no-alternative
# control. No shape here is used for fitting or in the original validation.
ALIGNMENT = {
    (128, 1536): (64, 96, 128),
    (128, 2304): (64, 96, 128),
    (128, 3072): (64, 96, 128),
    (64, 1920): (64, 96, 128, 160, 192),
    (64, 3840): (64, 96, 128, 160, 192),
    (32, 2688): (64, 96, 128, 192),
    (64, 3360): (96, 160, 224),
    (64, 7680): (64, 96, 128, 160, 192, 256),
}
ROW_TILES = (128, 64, 32, 16)
SUITES = ("fixed", "calibration", "validation", "hidden", "alignment")
STAGES = ("prepare", "main", "repeat", "profile", "profile2")
OPS = {
    "quant_norm": "tilelang_add_rms_norm_dynamic_quant_kernel",
    "rms": "tilelang_rms_norm_kernel",
    "lstm": "main_kernel",
}


@dataclass(frozen=True)
class Variant:
    family: str
    arm: str
    args: tuple
    half: bool = False

    @property
    def kernel_args(self):
        if not self.half:
            return self.args
        assert self.family == "lstm" and self.args[0] == 16
        return (32, *lstm_args(self.args[1] // 2, self.args[-1])[1:])

    @property
    def name(self):
        if self.family == "quant_norm":
            return f"{self.arm}_{self.args[4]}x{self.args[5]}"
        return self.arm + ("_half" if self.half else "")

    @property
    def width(self):
        return self.args[5] if self.family == "quant_norm" else 0

    @property
    def blocks(self):
        if self.family == "quant_norm":
            return 2 * self.args[0] // self.args[4]
        if self.family == "lstm":
            return self.kernel_args[0]
        # For the selected RMSNorm cases _get_optimized_tiling uses 128 columns.
        return 2 * self.args[0] // self.args[2]


def tile(m, n, arm, rows, width):
    assert m % rows == 0 and n % width == 0 and width % 32 == 0
    return Variant("quant_norm", arm, quant_args(m, n, rows, width))


def controls():
    for m, n, rows, width in (
        (16, 2048, 16, 1024),
        (32, 1024, 32, 512),
        (64, 512, 64, 256),
        (128, 4096, 32, 512),
        (128, 4096, 128, 128),
    ):
        yield (
            f"fixed-{m}x{n}-{width}",
            [tile(m, n, arm, rows, width) for arm in ("r3", "broadcast", "axis0", "axis1", "both")],
        )
    # Same width, different count of independent rows. Both old and new
    # implementations can use vector broadcasts on the smaller row tile.
    for m, n, rows, width in ROW_CASES:
        yield (
            f"rows-{m}x{n}-{width}",
            [
                tile(m, n, "r3", rows // 2, width),
                tile(m, n, "axis0", rows // 2, width),
                tile(m, n, "axis0", rows, width),
            ],
        )
    for args in rms_cases():
        if args[1] in (256, 1024) and args[2] == 32:
            yield f"rms-{args[5]}-{args[1]}", [Variant("rms", a, args) for a in ("r3", "both")]
    for h in (512, 4096, 4864):
        for dt in ("float16", "float"):
            yield f"lstm-{dt}-{h}", [Variant("lstm", a, lstm_args(h, dt)) for a in ("r3", "point")]


def previous(m, n):
    width = next(w for w in range(1024, 63, -64) if n % w == 0)
    return tile(m, n, "r3", 16, width)


def choices(m, n, arm, widths):
    """All aligned choices, including overflows, for compiler-side ranking."""
    for width in widths:
        for rows in ROW_TILES:
            if m % rows == 0:
                yield tile(m, n, arm, rows, width)


def calibration():
    m, n = CALIBRATION
    return [
        t
        for a in ("r3", "axis0")
        for t in choices(m, n, a, (64, 128, 256, 512, 1024))
        if t.width * t.args[4] <= 16384
    ]


def validation(m, n, widths):
    # Measure the largest fitting row count per width. The cutoffs below
    # describe this finite grid only. Independently check them by lowering
    # each larger candidate in select_round4.py before reporting results.
    candidates = [previous(m, n)]
    for arm, limit in (("r3", 16384), ("axis0", 21504)):
        for w in widths:
            for t in choices(m, n, arm, (w,)):
                if t.args[4] * w <= limit:
                    if t not in candidates:
                        candidates.append(t)
                    break
    return candidates


def suite(tag):
    if tag == "fixed":
        return dict(controls())
    if tag == "calibration":
        return {"train-128x4096": calibration()}
    if tag == "alignment":
        return {
            f"align-{m}x{n}": [tile(m, n, arm, m, w) for arm in ("r3", "axis0") for w in widths]
            for (m, n), widths in ALIGNMENT.items()
        }
    if tag == "hidden":
        return {
            f"hidden-{dt}-{h}": [
                Variant("lstm", arm, lstm_args(h, dt), half=half)
                for arm, half in (("r3", True), ("point", True), ("point", False))
            ]
            for h in (5120, 6080)
            for dt in ("float16", "float")
        }
    assert tag == "validation"
    return {f"test-{m}x{n}": validation(m, n, widths) for (m, n), widths in VALIDATION.items()}


def settings(tag, stage):
    seed = 4100 + 10 * SUITES.index(tag) + STAGES.index(stage)
    profile = stage.startswith("profile")
    return dict(
        seed=seed,
        trials=101 if tag in ("hidden", "alignment") and stage == "prepare" else 7,
        warmup=2 if profile else 3,
        repeats=13 if profile else 19,
        batch=2 if profile else 3,
    )
