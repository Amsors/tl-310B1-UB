"""Read the existing C++ layout counters for A/B/C/D in an untimed diagnostic replay.

Use the current CMake Makefiles and object files. The source tree, normal libraries,
TIR bodies and layout algorithm are never edited. Load the private copy only here.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

from common import ROOT, Records
from round5_cases import LABELS, R4, read

TL = ROOT / "tilelang-ascend"
BUILD = TL / "build"
SOURCE = TL / "src/transform/ascend_memory_planning.cc"
SO = "libtilelang_module.so"
ANCHOR = "    auto fn_attr = f.CopyOnWrite()->attrs.CopyOnWrite();"
COUNTERS = """
    fn_attr->dict.Set("tl.experiment_total", Integer(plans));
    fn_attr->dict.Set("tl.experiment_base", Integer(baseline_plans));"""


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def instrumented(source):
    assert source.count(ANCHOR) == 1
    return source.replace(ANCHOR, ANCHOR + COUNTERS)


def build(folder):
    # Redirect both output paths and discard the linker's dependency output.
    # The alternative library has a private Python package and no lookup
    # priority in any other process, including normal benchmark processes.
    base = folder / "count-build"
    base.mkdir()
    original = digest(BUILD / SO)
    src = base / SOURCE.name
    obj = base / (src.name + ".o")
    target = base / "build" / SO
    target.parent.mkdir()
    src.write_text(instrumented(SOURCE.read_text()))
    flags = {}
    for line in (BUILD / "CMakeFiles/tilelang_objs.dir/flags.make").read_text().splitlines():
        if line.startswith(("CXX_DEFINES =", "CXX_INCLUDES =", "CXX_FLAGS =")):
            k, v = line.split(" = ", 1)
            flags[k] = shlex.split(v)
    command = shlex.split((BUILD / "CMakeFiles/tilelang_module.dir/link.txt").read_text())
    compile_cmd = [
        command[0],
        *flags["CXX_DEFINES"],
        *flags["CXX_INCLUDES"],
        *flags["CXX_FLAGS"],
        "-I",
        str(SOURCE.parent),
        "-o",
        str(obj),
        "-c",
        str(src),
    ]
    normal = "CMakeFiles/tilelang_objs.dir/src/transform/" + obj.name
    assert command.count(normal) == 1 and command.count("-o") == 1
    assert command[command.index("-o") + 1] == SO
    command[command.index("-o") + 1] = str(target)
    command[command.index(normal)] = str(obj)
    command = [arg for arg in command if not arg.startswith("-Wl,--dependency-file=")]
    print("Compiling isolated counter probe", flush=True)
    subprocess.run(compile_cmd, cwd=BUILD, check=True)
    subprocess.run(command, cwd=BUILD, check=True)
    assert digest(BUILD / SO) == original != digest(target)
    shutil.copytree(
        TL / "tilelang", base / "tilelang", ignore=shutil.ignore_patterns("__pycache__", "*.so")
    )
    shutil.copyfile(TL / "VERSION", base / "VERSION")
    for item in ("src", "3rdparty"):
        (base / item).symlink_to(TL / item, target_is_directory=True)
    (target.parent / "tvm").symlink_to(BUILD / "tvm", target_is_directory=True)
    print("Diagnostic library", digest(target), flush=True)


def replay(folder):
    base = folder / "count-build"
    assert "tilelang" not in sys.modules
    sys.path.insert(0, str(base))
    import tilelang
    from tilelang import tvm
    from scan_round5 import replay_inputs
    from plan_round5 import flags, layout

    so = Path(tilelang._LIB_PATH).resolve()
    assert so == base / "build" / SO, so
    modified = base / SOURCE.name
    assert modified.read_text() == instrumented(SOURCE.read_text())
    lib = digest(BUILD / SO)
    assert lib == read(folder / "grid.jsonl")[0]["library"]
    ref = R4 / "scan.jsonl"
    rows = [
        (i, r)
        for i, r in enumerate(read(ref)[1:-1])
        if r["group"] == "examples" and r["arms"]["r3"]["status"] == "fits"
    ]
    assert len(rows) == 227
    records = Records(folder / "counts.jsonl")
    records.add(
        "run",
        library=lib,
        diagnostic=digest(so),
        source=digest(SOURCE),
        counted_source=digest(modified),
        reference=digest(ref),
    )
    planner = tilelang.transform.AscendMemoryPlanning()
    for j, (index, row) in enumerate(rows):
        _, cfg, before = replay_inputs("examples", row["family"], tuple(row["args"]))
        info = {}
        for arm in LABELS.values():
            with tvm.transform.PassContext(opt_level=3, config=flags(cfg, arm)):
                planned = planner(before)
            ((_, f),) = planned.functions_items()
            attrs = f.attrs
            total = int(attrs["tl.experiment_total"])
            baseline = int(attrs["tl.experiment_base"])
            assert baseline >= 1 and total >= baseline
            if "tl.ascend_ub_extra_plans" in attrs:
                assert total - baseline == int(attrs["tl.ascend_ub_extra_plans"])
            info[arm] = dict(
                total=total,
                base=baseline,
                peak=int(attrs["tl.ascend_ub_bytes"]),
                live=int(attrs["tl.ascend_ub_live_bytes"]),
                layout=sha256(json.dumps(layout(f)).encode()).hexdigest(),
            )
        records.add("counts", index=index, plans=info)
        if j % 10 == 0:
            print(j, index, row["family"], [v["total"] for v in info.values()], flush=True)
    assert digest(BUILD / SO) == lib
    records.add("end")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--replay-only", action="store_true", help="Reuse an existing diagnostic build"
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Keep assertions enabled")
    out = args.folder.resolve()
    if not args.replay_only:
        build(out)
    replay(out)
