"""Export stateful Qwen3.5 text graphs for ATC (Transformers 5.3.0)."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import Qwen3_5ForConditionalGeneration
from transformers.models.qwen3_5.modeling_qwen3_5 import l2norm


class AttentionCache:
    """Expose the fixed past KV to attention and return only the new entries."""

    def __init__(self, past):
        self.past = past
        self.new = []

    def update(self, key, value, _layer_idx, _cache_kwargs):
        index = len(self.new)
        self.new.extend((key[0].transpose(0, 1), value[0].transpose(0, 1)))
        return tuple(
            torch.cat((self.past[index + offset].transpose(0, 1).unsqueeze(0), current), dim=2)
            for offset, current in enumerate((key, value))
        )


def delta_forward(layer, hidden, conv, state, width):
    mixed = layer.in_proj_qkv(hidden).transpose(1, 2)
    history = torch.cat((conv.unsqueeze(0), mixed), dim=-1)
    kernel_size = layer.conv_kernel_size
    weights = layer.conv1d.weight.squeeze(1).float()
    terms = [
        history[:, :, i + 1 : i + 1 + width].float() * weights[:, i].view(1, -1, 1)
        for i in range(kernel_size)
    ]
    filtered = F.silu(sum(terms)).to(mixed.dtype).transpose(1, 2)
    query, key, value = filtered.split((layer.key_dim, layer.key_dim, layer.value_dim), dim=-1)
    query = l2norm(query.reshape(width, layer.num_k_heads, layer.head_k_dim).float(), dim=-1)
    key = l2norm(key.reshape(width, layer.num_k_heads, layer.head_k_dim).float(), dim=-1)
    groups = layer.num_v_heads // layer.num_k_heads
    if groups > 1:
        query = query.repeat_interleave(groups, dim=1)
        key = key.repeat_interleave(groups, dim=1)
    query = query * (layer.head_k_dim**-0.5)
    value = value.reshape(width, layer.num_v_heads, layer.head_v_dim).float()
    beta = layer.in_proj_b(hidden).sigmoid()[0].float()
    a = layer.in_proj_a(hidden)[0].float() + layer.dt_bias
    # Lower softplus to arithmetic supported by the 310B1 compiler.
    softplus = a.clamp_min(0) + (1.0 + (-a.abs()).exp()).log()
    decay = (-layer.A_log.float().exp() * softplus).exp()

    outputs = []
    for i in range(width):
        k = key[i].unsqueeze(-1)
        state = state * decay[i].view(-1, 1, 1)
        remembered = (state * k).sum(dim=-2)
        delta = (value[i] - remembered) * beta[i].unsqueeze(-1)
        state = state + k * delta.unsqueeze(-2)
        outputs.append((state * query[i].unsqueeze(-1)).sum(dim=-2))

    core = torch.stack(outputs).to(mixed.dtype).reshape(-1, layer.head_v_dim)
    gate = layer.in_proj_z(hidden).reshape(-1, layer.head_v_dim)
    output = layer.out_proj(layer.norm(core, gate).reshape(1, width, layer.value_dim))
    return output, history[0, :, -kernel_size:], state


class TextForward(torch.nn.Module):
    def __init__(self, model, width):
        super().__init__()
        self.text = model.model.language_model
        self.head = model.lm_head
        self.width = width

    def forward(self, token_ids, positions, mask, past_kv, past_conv, past_recurrent):
        hidden = self.text.embed_tokens(token_ids)
        # The three mRoPE position axes are identical for text-only inputs.
        freq = positions.float().view(-1, 1) * self.text.rotary_emb.inv_freq.float().view(1, -1)
        phase = torch.cat((freq, freq), dim=-1).unsqueeze(0)
        rotary = phase.cos().to(hidden.dtype), phase.sin().to(hidden.dtype)
        kv = AttentionCache(past_kv)
        conv, recurrent = [], []
        for layer in self.text.layers:
            residual = hidden
            hidden = layer.input_layernorm(hidden)
            if layer.layer_type == "full_attention":
                hidden, _ = layer.self_attn(hidden, rotary, mask, past_key_values=kv)
            else:
                index = len(conv)
                hidden, conv_state, recurrent_state = delta_forward(
                    layer.linear_attn,
                    hidden,
                    past_conv[index],
                    past_recurrent[index],
                    self.width,
                )
                conv.append(conv_state)
                recurrent.append(recurrent_state)
            hidden = residual + hidden
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))

        logits = self.head(self.text.norm(hidden[:, -1:, :])).reshape(-1)
        return logits, torch.stack(kv.new), torch.stack(conv), torch.stack(recurrent)


INPUTS = ("token_ids", "positions", "attention_mask", "past_kv", "past_conv", "past_recurrent")
OUTPUTS = ("logits", "new_kv", "new_conv", "new_recurrent")


def example_inputs(config, width, capacity):
    full_layers = config.layer_types.count("full_attention")
    linear_layers = config.layer_types.count("linear_attention")
    channels = (
        2 * config.linear_num_key_heads * config.linear_key_head_dim
        + config.linear_num_value_heads * config.linear_value_head_dim
    )
    mask = torch.full((1, 1, width, capacity + width), -10_000, dtype=torch.float16)
    mask[..., capacity:] = mask[..., capacity:].triu(1)
    return (
        torch.zeros((1, width), dtype=torch.int32),
        torch.arange(width, dtype=torch.int32),
        mask,
        torch.zeros(
            (2 * full_layers, capacity, config.num_key_value_heads, config.head_dim),
            dtype=torch.float16,
        ),
        torch.zeros((linear_layers, channels, config.linear_conv_kernel_dim), dtype=torch.float16),
        torch.zeros(
            (
                linear_layers,
                config.linear_num_value_heads,
                config.linear_key_head_dim,
                config.linear_value_head_dim,
            ),
            dtype=torch.float32,
        ),
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--width", type=int, default=1)
    args = parser.parse_args()
    if not 1 <= args.width <= args.context:
        parser.error("Expected 1 <= width <= context")
    torch.set_num_threads(2)
    model = (
        Qwen3_5ForConditionalGeneration.from_pretrained(
            args.checkpoint,
            local_files_only=True,
            dtype=torch.float32,
            attn_implementation="eager",
        )
        .eval()
        .half()
    )
    inputs = example_inputs(model.config.text_config, args.width, args.context)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        TextForward(model, args.width),
        inputs,
        str(args.output),
        dynamo=False,
        opset_version=17,
        input_names=INPUTS,
        output_names=OUTPUTS,
    )
    print(f"Exported {args.output} (width {args.width}, context {args.context})", flush=True)


if __name__ == "__main__":
    main()
