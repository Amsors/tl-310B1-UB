"""Run temporary single-vector ports of the dual-vector planner and alias tests on 310B1."""

from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from common import ROOT

UPSTREAM = ROOT / "tilelang-ascend/testing/python/language"


def port() -> str:
    """Keep the original tests intact. All references and input creation run on CPU."""
    text = (UPSTREAM / "test_ascend_memory_planning.py").read_text()
    tests = text[text.index("@pytest.mark.skipif(") : text.index("# 13. LetStmt")]
    assert tests.count("def test_npu") == 7 and tests.count("= kernel(") == 10
    tests = tests.replace("is_npu=True) as (cid, vid)", "threads=1, is_npu=True) as cid")
    tests = tests.replace("rb = cid * 128 + vid * 64", "rb = cid * 64")
    tests = tests.replace('device="npu"', 'device="cpu"')
    tests = tests.replace(
        'target="ascendc", out_idx=', 'target="ascendc", platform="M300", out_idx='
    )

    def transfer(match):
        inputs = ", ".join(k + ".npu()" for k in match[1].split(", "))
        return f"= kernel({inputs}).cpu()"

    tests = re.sub(r"= kernel\(([^)]+)\)", transfer, tests)
    prelude = """import torch, torch_npu, tilelang, pytest
from tilelang import language as T
torch.manual_seed(3103)
NPU_AVAILABLE = torch.npu.is_available()
assert NPU_AVAILABLE
PASS_AUTO = {"tl.ascend_auto_sync": True, "tl.ascend_memory_planning": True}
"""
    alias = (UPSTREAM / "test_ascend_sync_insert_zero_trip.py").read_text()
    assert 'platform="A3"' in alias and alias.count('device="npu"') == 3
    alias = alias.replace('platform="A3"', 'platform="M300"')
    alias = alias.replace(
        "T.Kernel(1, is_npu=True) as (cid, vid)", "T.Kernel(1, threads=1, is_npu=True) as cid"
    )
    alias = alias.replace("O[vid,", "O[0,").replace("(2, 2, 64)", "(1, 2, 64)")
    alias = alias.replace('device="npu")', 'device="cpu").npu()')
    return prelude + tests + alias


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        path = Path(directory) / "test_ported_m300.py"
        path.write_text(port())
        subprocess.run([sys.executable, "-m", "pytest", "-q", str(path)], check=True)
