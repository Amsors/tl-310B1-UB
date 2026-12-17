"""Lightning Indexer with runtime B, S1 and S2 and a bounded TopK workspace."""

import torch
import torch_npu  # noqa: F401

from example_lightning_indexer import count_mismatches_last_dim, indexer as _indexer


def indexer(N2, G, D, TOP_K, VECTOR_BASEN, VECTOR_BASEG, BLOCK_M, BLOCK_N, BLOCK_K, MAX_S2=4096, input_dtype="float16", calc_dtype="float"):
    """Build a kernel for tile-aligned S1 and S2, with TOP_K <= S2 <= MAX_S2."""
    if not 0 < TOP_K <= MAX_S2:
        raise ValueError("TOP_K must be in [1, MAX_S2]")
    kernel = _indexer(
        None, N2, G, None, None, D, TOP_K, VECTOR_BASEN, VECTOR_BASEG,
        BLOCK_M, BLOCK_N, BLOCK_K, input_dtype, calc_dtype, MAX_S2=MAX_S2,
    )

    def run(Query, KEY, WEIGHTS):
        batch, s1 = Query.shape[:2]
        s2 = KEY.shape[1]
        if batch <= 0 or s1 <= 0 or s1 % BLOCK_M:
            raise ValueError("B and S1 must be positive and S1 must align to BLOCK_M")
        if not TOP_K <= s2 <= MAX_S2 or s2 % BLOCK_N or s2 % VECTOR_BASEN:
            raise ValueError("S2 must be in [TOP_K, MAX_S2] and align to the key tiles")
        return kernel(Query, KEY, WEIGHTS)

    return run


N2 = 1
G = 32
D = 64
TOP_K = 1024


def check_case(func, batch, s1, s2, n2, groups, depth, top_k):
    q = torch.randn(batch, s1, n2, groups, depth).half()
    k = torch.randn(batch, s2, n2, depth).half()
    weights = torch.randn(batch, s1, n2, groups).float()

    scores = torch.einsum("bsmgd,btmd->bmsgt", q.float(), k.float()).relu()
    scores = (scores * weights.permute(0, 2, 1, 3).unsqueeze(-1)).sum(dim=3)
    expected = scores.topk(top_k, dim=-1).indices.to(torch.int32)
    actual = func(q.flatten(-2).npu(), k.npu(), weights.npu()).cpu()

    mismatches = count_mismatches_last_dim(expected, actual)
    print(f"B={batch} S1={s1} S2={s2} N2={n2} mismatches={mismatches}/{expected.numel()}", flush=True)
    assert mismatches == 0


def test_indexer():
    torch.manual_seed(2)
    kernel = indexer(N2, G, D, TOP_K, 256, 16, 64, 64, 64)
    check_case(kernel, 1, 512, 4096, N2, G, D, TOP_K)
    check_case(kernel, 2, 64, 1280, N2, G, D, TOP_K)

    # Oversized keys must be rejected before launching against the bounded UB.
    try:
        kernel(torch.empty(1, 64, N2, G * D), torch.empty(1, 4352, N2, D), None)
    except ValueError as error:
        assert "S2" in str(error)
    else:
        raise AssertionError("Oversized S2 was accepted")

    multi_head = indexer(2, G, D, 16, 64, 16, 64, 64, 64, MAX_S2=512)
    check_case(multi_head, 2, 64, 192, 2, G, D, 16)
    print("Test passed!")


if __name__ == "__main__":
    test_indexer()
