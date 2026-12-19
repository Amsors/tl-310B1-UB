"""Frozen M300 workload for the optional UB rewrite controller. No TileLang import."""

from round4_cases import ARMS, BUDGET as BUDGET, DATA as R4, lstm_args, read
from round4_timing import SUITES as OLD_SUITES, Variant, suite as old_suite, tile

DATA = R4.parent / "round5"
POLICY = "tl.ascend_ub_rewrite_policy"
AUTOMATIC = ("capacity", "balanced")
REFERENCES = tuple(ARMS)
LABELS = {"A": "r3", "B": "both", "C": "capacity", "D": "balanced"}
SUITES = ("fixed", "rows", "hidden", "width")
STAGES = ("prepare", "main", "repeat", "pilot", "profile", "profile2")

# M, R, W, column trips. Include both sides of each static screening threshold.
FIXED = (
    (128, 32, 64, 7),
    (128, 32, 128, 11),
    (128, 32, 192, 7),
    (128, 32, 224, 7),
    (128, 32, 256, 7),
    (128, 32, 288, 7),
    (128, 32, 320, 7),
    (128, 32, 512, 7),
    (64, 64, 128, 7),
    (64, 64, 224, 7),
    (64, 64, 256, 7),
    (128, 128, 64, 5),
    (128, 128, 128, 5),
    (16, 16, 224, 13),
    (16, 16, 320, 13),
    (16, 16, 512, 13),
    (96, 32, 128, 1),
    (96, 32, 128, 2),
)
# M, R, W, trips. Compare both row counts for each input at the same width.
ROWS = (
    (96, 32, 640, 7),
    (96, 32, 576, 7),
    (192, 64, 320, 7),
    (192, 64, 288, 7),
    (256, 128, 160, 7),
    (256, 128, 160, 12),
)
# M, N, row tiles, column widths. All legal Cartesian pairs are measured.
WIDTHS = (
    (96, 1344, (32, 16), (64, 96, 192)),
    (192, 2880, (64, 32), (64, 96, 192, 320)),
    (256, 4608, (128, 64), (64, 128, 192, 256)),
    (64, 6144, (64, 32), (96, 128, 192, 256)),
    (128, 10080, (128, 64), (96, 160, 224, 288)),
    (128, 12288, (128, 64), (128, 192, 256)),
)
LENGTHS = (4352, 4992, 5632, 6400)


def cases(tag):
    """The placeholder arm is replaced at lowering. Names encode public inputs."""
    if tag == "fixed":
        for m, r, w, t in FIXED:
            yield f"q-{m}x{w*t}", [tile(m, w * t, "r3", r, w)]
        for n in (768, 1536, 2048):
            for dt in ("float16", "float"):
                args = (64, n, 32, 64, 1e-5, dt, True)
                yield f"rms-{dt}-{n}", [Variant("rms", "r3", args)]
        for h in (1536, 4224):
            for dt in ("float16", "float"):
                yield f"lstm-{dt}-{h}", [Variant("lstm", "r3", lstm_args(h, dt))]
    elif tag == "rows":
        for m, r, w, t in ROWS:
            yield f"q-{m}x{w*t}", [tile(m, w * t, "r3", i, w) for i in (r, r // 2)]
    elif tag == "hidden":
        for h in LENGTHS:
            for dt in ("float16", "float"):
                yield (
                    f"lstm-{dt}-{h}",
                    [Variant("lstm", "r3", lstm_args(h, dt), half) for half in (False, True)],
                )
    elif tag == "width":
        for m, n, rows, widths in WIDTHS:
            yield f"q-{m}x{n}", [tile(m, n, "r3", r, w) for w in widths for r in rows]
    else:
        raise ValueError(tag)


def check_inputs():
    seen = set()
    old = {
        (v.family, *v.args[:2]) for tag in OLD_SUITES for vs in old_suite(tag).values() for v in vs
    }
    old.update((r["family"], *r["args"][:2]) for r in read(R4 / "scan.jsonl")[1:-1])
    old.update({("quant_norm", 96, 1536), ("quant_norm", 128, 896)})
    for tag in SUITES:
        for key, vs in cases(tag):
            assert key not in seen, key
            seen.add(key)
            for v in vs:
                assert (v.family, *v.args[:2]) not in old, (tag, key, v)
                if v.family == "quant_norm":
                    assert v.width >= 64 and v.width % 32 == 0 and v.args[4] in (16, 32, 64, 128)
    return len(seen)


def settings(tag, stage):
    device = stage in ("pilot", "profile", "profile2")
    return dict(
        seed=5100 + 10 * SUITES.index(tag) + STAGES.index(stage),
        trials=101 if stage == "prepare" else 7,
        warmup=2 if device else 3,
        repeats=13 if device else 19,
        batch=2 if device else 3,
    )
