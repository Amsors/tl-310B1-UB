"""Rebuild or verify the offline chart from the paired host and device measurements."""

import argparse
import json
from pathlib import Path

from audit_split_tiles import BUDGET, DATA, audit, check_run, evidence

PAGE = DATA / "latency.html"


def chart(folder: Path, axis: str) -> dict:
    files = evidence(folder)
    summary = audit(files)
    assert summary == json.loads((folder / "summary.json").read_text())
    rows = list(map(json.loads, files["tiles-main.jsonl"].splitlines()))
    assert rows[0]["axis"] == axis and rows[0]["broadcast"] is True
    binary, checks, _ = check_run(rows)
    result = {}
    for case in sorted(binary, key=lambda c: tuple(map(int, c.split("x")))):
        arms = {}
        for name, kernel in binary[case].items():
            args = kernel["args"]
            times = []
            for mode in ("profile", "main", "repeat"):
                t = summary["measurements"][mode][case][name]
                times.append(
                    {
                        "us": t["us"],
                        "layout": t.get("vs_vector_pct"),
                        "scalar": t.get("vs_scalar_pct"),
                        "fixed": t.get("vs_fixed_pct"),
                    }
                )
            arms[name] = dict(
                tile=[args[3] if axis == "rows" else 16, args[2]],
                peak=kernel["peak"],
                times=times,
            )
        c = checks[case]
        result[case] = dict(
            arms=arms,
            changed=c["changed"],
            scales=c["scale_changed"],
            seeds=c["seeds"],
        )
    return result


def verify_page(*, refresh=False) -> None:
    data = dict(budget=BUDGET)
    for axis in ("columns", "rows"):
        data[axis] = chart(DATA / f"vector-{axis}", axis)
    before, tag, rest = PAGE.read_text().partition('<script type="application/json" id="results">')
    old, close, after = rest.partition("</script>")
    assert tag and close
    new = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    if refresh:
        PAGE.write_text(before + tag + new + close + after)
    else:
        assert old == new, "The interactive chart differs from the paired measurements"
    print(
        "Verified device and host comparisons for",
        len(data["columns"]),
        "+",
        len(data["rows"]),
        "cases",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="Write back audited chart data")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Keep assertions enabled")
    verify_page(refresh=args.refresh)
