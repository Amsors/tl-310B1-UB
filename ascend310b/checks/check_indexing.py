"""Check Gather and Transpose on the 310B1 against exact CPU references."""
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401

bench = Path(__file__).resolve().parents[2] / "tilelang-ascend" / "examples" / "cann-bench"
sys.path[:0] = [str(bench / "gather"), str(bench / "transpose")]
from gather import gather  # noqa: E402
from transpose import transpose  # noqa: E402


def main():
    torch.manual_seed(0)
    index = torch.randint(128, (64, 32), dtype=torch.int32)
    for dtype in (torch.float32, torch.float16):
        x = torch.randn(64, 128, dtype=dtype)
        actual = gather(x.npu(), index.npu(), dim=-1).cpu()
        expected = x.gather(-1, index.long())
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        print(f"gather {dtype} passed", flush=True)

    shape = (3, 19, 33)
    cases = (
        (torch.randn(shape), (0, 2, 1)),
        (torch.randint(-(1 << 45), 1 << 45, shape, dtype=torch.int64), (2, 0, 1)),
    )
    wide = torch.randint(-(1 << 62), 1 << 62, (3, 19, 33), dtype=torch.int64)
    cases += (
        (wide, (1, 0, 2)),
        (wide, (2, 1, 0)),
        (wide[:, :, :32].contiguous(), (1, 0, 2)),
    )
    for x, perm in cases:
        actual = transpose(x.npu(), list(perm)).cpu()
        torch.testing.assert_close(actual, x.permute(perm), rtol=0, atol=0)
        print(f"transpose {x.dtype} perm={perm} passed", flush=True)


if __name__ == "__main__":
    main()
