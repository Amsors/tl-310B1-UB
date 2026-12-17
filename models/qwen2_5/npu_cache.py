"""Device-resident key and value storage for batch-one decoding."""

import torch
from transformers.cache_utils import Cache, DynamicCache


class NpuDecodeCache(Cache):
    """Store FP16 K/V as [position, KV head, head dimension] on NPU."""

    def __init__(
        self,
        prefix: DynamicCache | None,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        steps: int,
        *,
        device_prefix_length: int = 0,
        min_capacity: int = 0,
    ) -> None:
        super().__init__()
        length = prefix.get_seq_length() if prefix is not None else device_prefix_length
        self.capacity = max(length + steps, min_capacity)
        self.lengths = [length] * num_layers
        shape = (self.capacity, num_heads, head_dim)
        self.keys = [torch.empty(shape, device="npu", dtype=torch.float16)
                     for _ in range(num_layers)]
        self.values = [torch.empty_like(key) for key in self.keys]
        if prefix is not None and length:
            for layer in range(num_layers):
                for dest, source in (
                    (self.keys[layer], prefix.key_cache[layer]),
                    (self.values[layer], prefix.value_cache[layer]),
                ):
                    dest[:length].copy_(source[0].transpose(0, 1).to(torch.float16).contiguous())

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.lengths[layer_idx]

    def get_max_cache_shape(self) -> int:
        return self.capacity

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append one token in place and return the occupied prefix."""
        pos = self.lengths[layer_idx]
        if pos >= self.capacity:
            raise ValueError("NPU decode cache capacity exceeded")
        key, value = self.keys[layer_idx], self.values[layer_idx]
        key[pos:pos + 1].copy_(key_states.transpose(1, 2).squeeze(0))
        value[pos:pos + 1].copy_(value_states.transpose(1, 2).squeeze(0))
        self.lengths[layer_idx] = pos + 1
        return key[:pos + 1], value[:pos + 1]
