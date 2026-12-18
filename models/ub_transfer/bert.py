"""Single-sequence masked language modeling on Ascend 310B1 with BERT-Tiny."""

import torch

from qwen2_5.prefill_attention import prefill_context, prefill_scores, prefill_softmax
from qwen3_5.tilelang_backend.device_ops import embedding_rows
from qwen_common.prefill_gemm import prefill_gemm

from .classifier import Classifier
from .ops import bias_gelu, layer_norm, residual_bias, split_qkv


def _norm_weights(module):
    return module.weight.detach().float().npu(), module.bias.detach().float().npu()


def _projection(*modules):
    return (
        torch.cat([m.weight.detach() for m in modules]).half().npu(),
        torch.cat([m.bias.detach() for m in modules]).float().npu(),
    )


class EncoderLayer:
    def __init__(self, layer):
        sa = layer.attention.self
        self.qkv, self.qkv_bias = _projection(sa.query, sa.key, sa.value)
        self.out, self.out_bias = _projection(layer.attention.output.dense)
        self.attn_norm = _norm_weights(layer.attention.output.LayerNorm)
        self.up, self.up_bias = _projection(layer.intermediate.dense)
        self.down, self.down_bias = _projection(layer.output.dense)
        self.ffn_norm = _norm_weights(layer.output.LayerNorm)


class BertTiny:
    """Two bidirectional encoder blocks and the MLM head at a single masked token."""

    def __init__(self, model, kernel, lengths):
        self.config = model.config
        cfg = self.config
        if (
            cfg.num_hidden_layers,
            cfg.num_attention_heads,
            cfg.hidden_size,
            cfg.intermediate_size,
            cfg.vocab_size,
            cfg.layer_norm_eps,
        ) != (2, 2, 128, 512, 30522, 1e-12):
            raise ValueError("Expected bert_uncased_L-2_H-128_A-2")
        if any(n < 32 or n % 32 or n > cfg.max_position_embeddings for n in lengths):
            raise ValueError("Expected positive multiples of 32 within the position table")
        emb = model.bert.embeddings
        self.words = emb.word_embeddings.weight.detach().half().npu()
        self.positions = emb.position_embeddings.weight.detach().float().npu()
        self.segment = emb.token_type_embeddings.weight[0].detach().float().npu()
        self.emb_norm = _norm_weights(emb.LayerNorm)
        self.layers = [EncoderLayer(layer) for layer in model.bert.encoder.layer]
        pred = model.cls.predictions
        self.dense, self.bias = _projection(pred.transform.dense)
        self.pred_norm = _norm_weights(pred.transform.LayerNorm)
        self.lookup = kernel(embedding_rows, cfg.vocab_size, 128)
        self.sum_embeddings = kernel(residual_bias, True)
        self.residual = kernel(residual_bias, False)
        self.norm = kernel(layer_norm)
        self.qkv = kernel(prefill_gemm, 384, 128)
        self.split = kernel(split_qkv)
        self.scores = kernel(prefill_scores, 2, 2, 64)
        self.softmax = {n: kernel(prefill_softmax, 2, n, 64) for n in sorted(set(lengths))}
        self.context = kernel(prefill_context, 2, 2, 64, False)
        self.project = kernel(prefill_gemm, 128, 128)
        self.up = kernel(prefill_gemm, 512, 128)
        self.gelu = kernel(bias_gelu, 512, "float16", tiles=(512, 256, 128, 64))
        self.down = kernel(prefill_gemm, 128, 512)
        self.mlm_gelu = kernel(bias_gelu, 128, "float32", tiles=(128, 64))
        self.classifier = Classifier(kernel, pred.decoder)

    @staticmethod
    def prepare(ids, position, rows):
        """Use segment zero, right padding and an additive key mask for every query."""
        if not 0 <= position < len(ids) <= rows or min(ids) < 0 or max(ids) >= 30522:
            raise ValueError("Invalid mask position, token id or sequence length")
        tokens = torch.zeros(rows, 8, dtype=torch.int32)
        tokens[: len(ids), 0] = torch.tensor(ids)
        mask = torch.zeros(rows, rows, dtype=torch.float32)
        mask[:, len(ids) :] = -10000.0
        return tokens.npu(), mask.npu(), position

    def __call__(self, tokens, mask, position):
        rows = tokens.shape[0]
        word = self.lookup(tokens, self.words)
        x = self.norm(
            self.sum_embeddings(word, self.segment, self.positions[:rows]), *self.emb_norm
        )
        for layer in self.layers:
            q, k, v = self.split(self.qkv(x, layer.qkv), layer.qkv_bias)
            attention = self.context(self.softmax[rows](self.scores(q, k), mask), v)
            update = self.residual(self.project(attention, layer.out), layer.out_bias, x)
            x = self.norm(update, *layer.attn_norm)
            hidden = self.gelu(self.up(x, layer.up), layer.up_bias)
            update = self.residual(self.down(hidden, layer.down), layer.down_bias, x)
            x = self.norm(update, *layer.ffn_norm)
        # The pointwise MLM transform commutes with selecting the masked row.
        features = self.mlm_gelu(self.project(x, self.dense)[position : position + 1], self.bias)
        return self.classifier(self.norm(features, *self.pred_norm))
