"""Check vocabulary records with a short final transfer on Ascend 310B1."""

import pytest
import torch

pytest.importorskip("torch_npu")

from decode_ops import vocab_max_tiles, vocab_select  # noqa: E402


@pytest.mark.parametrize("size", [0, 127, 129])
def test_reject_partial_logit_group(size):
    for factory in (vocab_select, vocab_max_tiles):
        with pytest.raises(ValueError, match="multiple of 128"):
            factory.__wrapped__(size)


@pytest.mark.parametrize("chunks,rows", [(2, 4), (1, 0), (1, -2), (1, 1188)])
def test_record_count_limits(chunks, rows):
    with pytest.raises(ValueError, match="rows_per_chunk"):
        vocab_select.__wrapped__(151936, chunks, rows)


@pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU required")
@pytest.mark.parametrize("count,rows", [(1187, 297), (1187, 396), (1187, 593), (1940, 512), (7, 1)])
@torch.inference_mode()
def test_select_short_chunk(count, rows):
    # Five padding lanes and one unused lane must never affect token selection.
    select = vocab_select(count * 128, 1, rows)
    data = torch.full((count, 8), float("nan"))
    data[:, 1] = torch.arange(count) * 128 + 127
    last = (count - 1) // rows * rows
    for indices in ([0], [count - 1], [rows - 1, rows], [last - 1, last], [1, count - 1]):
        data[:, 0] = -300
        data[indices, 0] = -2
        token = select(data.npu()).cpu()[0].item()
        assert token == data[data[:, 0].argmax(), 1].item()


@pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU required")
@torch.inference_mode()
def test_two_reductions_keep_the_last_token():
    n = 151936
    scores = torch.full((n,), -5.0, dtype=torch.float16)
    first = vocab_max_tiles(n)
    second = vocab_select(n, 1, 297)
    for winner in (n - 1, 297 * 128 - 1, 0):
        scores[winner] = -1
        assert second(first(scores.npu())).cpu()[0].item() == winner
