import pytest
import torch

from batch_gemm import batch_matmul


@pytest.mark.parametrize(
    "batch,m,n,k",
    [(8, 1024, 1024, 1024), (2, 128, 256, 96), (2, 128, 256, 95)],
)
def test_batch_gemm_accuracy(batch, m, n, k):
    kernel = batch_matmul(batch, m, n, k, block_M=128, block_N=256, K_L1=64)

    torch.manual_seed(0)
    lhs = torch.randn(batch, m, k, dtype=torch.float16)
    rhs = torch.randn(batch, k, n, dtype=torch.float16)

    actual = kernel(lhs.npu(), rhs.npu()).cpu()
    expected = (lhs.float() @ rhs.float()).half()

    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)
