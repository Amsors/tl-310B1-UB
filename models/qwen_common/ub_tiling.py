"""UB candidates for the two-stage greedy vocabulary reduction."""

from tilelang.engine.ascend_ub import select_ub_tile


def record_rows(vocab: int):
    """Try the fewest DMA batches first, using balanced chunks and one short tail."""
    if vocab < 128 or vocab % 128:
        raise ValueError("Vocabulary size must be a positive multiple of 128")
    count = vocab // 128
    # For the same number of transfers, prefer the smallest peak. Skip
    # duplicates (the number of distinct ceil(count/n) values is O(sqrt(count))).
    parts = 1
    while True:
        rows = (count + parts - 1) // parts
        yield rows
        if rows == 1:
            break
        parts = (count - 1) // (rows - 1) + 1


def plan_vocabulary(factory, vocab: int, budget: int):
    return select_ub_tile(factory, ((vocab, 1, n) for n in record_rows(vocab)), budget=budget)
