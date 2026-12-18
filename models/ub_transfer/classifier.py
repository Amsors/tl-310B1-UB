"""Shared final linear projection with an unpadded host view of the logits."""

import torch.nn.functional as F

from qwen_common.cube_linear import simple_gemv

from .ops import logits_bias


class Classifier:
    def __init__(self, kernel, linear):
        size, width = linear.weight.shape
        pad = -size % 128
        self.size = size
        self.weight = F.pad(linear.weight.detach().half(), (0, 0, 0, pad)).npu()
        self.bias = F.pad(linear.bias.detach().float(), (0, pad)).npu()
        self.gemv = kernel(simple_gemv, size + pad, width, 128, 128)
        self.add = kernel(logits_bias, size + pad)

    def __call__(self, vector):
        projected = self.gemv(vector.view(-1), self.weight)
        return self.add(projected, self.bias)[: self.size]
