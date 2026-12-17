"""PyTorch adapter for Ascend Cube projections."""

import sys
from pathlib import Path

import torch

from .prefill_gemm import PREFILL_BLOCK_ROWS, prefill_gemm

vendor_examples = Path(__file__).resolve().parents[2] / "tilelang-ascend" / "examples"
sys.path.insert(0, str(vendor_examples / "gemv"))
from example_gemv_c import simple_gemv  # noqa: E402


class CubeLinear(torch.nn.Module):
    """Run a linear projection on Cube, sharing weights across prefill and decode."""

    tile = 128

    @classmethod
    def supports_shape(cls, n: int, k: int) -> bool:
        return n % cls.tile == 0 and k % cls.tile == 0

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None = None):
        super().__init__()
        n, k = weight.shape
        if not self.supports_shape(n, k):
            raise ValueError(f"Unsupported GEMV shape {(n, k)} for tile {self.tile}")
        self.kernel = simple_gemv(n, k, self.tile, self.tile)
        self.weight_npu = weight.detach().to(dtype=torch.float16).npu()
        self.bias = bias
        self.prefill_kernel = None

    @classmethod
    def pack(cls, *weights: torch.Tensor) -> "CubeLinear":
        """Pack projection weights directly into the device weight dtype."""
        sizes = [weight.shape[0] for weight in weights]
        weight = weights[0].new_empty((sum(sizes), weights[0].shape[1]), dtype=torch.float16)
        for dest, source in zip(weight.split(sizes), weights, strict=True):
            dest.copy_(source.detach())
        return cls(weight)

    def enable_prefill(self) -> None:
        self.prefill_kernel = prefill_gemm(*self.weight_npu.shape)

    def project_npu(self, vector: torch.Tensor, *, stream: int = -1) -> torch.Tensor:
        """Project an FP16 device vector and leave the result on NPU."""
        return self.kernel(vector, self.weight_npu, stream=stream)

    def project_rows(self, inputs: torch.Tensor, *, stream: int = -1) -> torch.Tensor:
        """Project contiguous, padded FP16 rows already on the device."""
        return self.prefill_kernel(inputs, self.weight_npu, stream=stream)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[0] != 1 or x.shape[-1] != self.weight_npu.shape[1]:
            raise ValueError(f"Expected batch size 1, got {tuple(x.shape)}")
        tokens = x.size(1)
        inputs = x.squeeze(0).half()
        if tokens == 1:
            result = self.project_npu(inputs.flatten().npu()).cpu().view(1, 1, -1)
        elif self.prefill_kernel is not None:
            padding = -tokens % PREFILL_BLOCK_ROWS
            inputs = torch.nn.functional.pad(inputs, (0, 0, 0, padding)) if padding else inputs
            result = self.project_rows(inputs.contiguous().npu())
            result = result[:tokens].cpu().unsqueeze(0)
        else:
            raise ValueError(f"Expected a single token, got {tokens}")
        result = result.to(x.dtype)
        if self.bias is not None:
            result += self.bias
        return result
