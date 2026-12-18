"""Batch-one ResNet-18 inference using only TileLang kernels after preprocessing."""

import torch
from torch.nn.functional import pad

from qwen_common.prefill_gemm import prefill_gemm

from .classifier import Classifier
from .conv_ops import batch_norm, global_mean, max_pool, patches, stem_patches


class ConvBN:
    def __init__(self, kernel, conv, bn, side, mode, tiles):
        # The reduction axis is (ky, kx, input channel), including alignment padding.
        weight = conv.weight.detach().permute(0, 2, 3, 1)
        n, k, _, channels = weight.shape
        if k == 7:
            self.unfold = kernel(stem_patches)
            weight = pad(pad(weight, (0, 13)).flatten(1), (0, 112))
        else:
            locations = ((), 3, 1) if k == 3 else ((),)
            self.unfold = kernel(patches, side, channels, k, conv.stride[0], tiles=locations)
            weight = weight.flatten(1)
        self.weight = weight.contiguous().half().npu()
        self.project = kernel(prefill_gemm, n, weight.size(1))
        # Inference-mode batch normalization is an affine map per channel.
        scale = bn.weight.detach() * torch.rsqrt(bn.running_var + bn.eps)
        self.scale = scale.npu()
        self.offset = (bn.bias.detach() - bn.running_mean * scale).npu()
        # Exhaust whole-row candidates before splitting a row by channel.
        slices = tuple((1, width) for width in (256, 128, 64) if width < n)
        self.activate = kernel(batch_norm, n, mode, tiles=tiles + slices)

    def __call__(self, x, skip=None):
        data = self.project(self.unfold(x), self.weight)
        return self.activate(data, self.scale, self.offset, data if skip is None else skip)


class BasicBlock:
    def __init__(self, kernel, block, side, tiles):
        self.shortcut = None
        if block.downsample is not None:
            conv, bn = block.downsample
            self.shortcut = ConvBN(kernel, conv, bn, side, "shortcut", tiles)
        self.first = ConvBN(kernel, block.conv1, block.bn1, side, "relu", tiles)
        self.side = side // block.stride
        self.last = ConvBN(kernel, block.conv2, block.bn2, self.side, "add_relu", tiles)

    def __call__(self, x):
        skip = self.shortcut(x) if self.shortcut else x
        return self.last(self.first(x), skip)


class ResNet18:
    """Padded NHWC inputs, all 20 convolutions, the 8 residual blocks and the head."""

    def __init__(self, model, kernel, *, max_bn_rows=8):
        tiles = tuple(t for t in (32, 16, 8, 4, 2, 1) if t <= max_bn_rows)
        if not tiles or tiles[0] != max_bn_rows:
            raise ValueError("BN tile must divide the 32-row Cube tile")
        self.stem = ConvBN(kernel, model.conv1, model.bn1, 224, "relu", tiles)
        self.pool = kernel(max_pool)
        self.blocks = []
        side = 56
        for stage in (model.layer1, model.layer2, model.layer3, model.layer4):
            for block in stage:
                self.blocks.append(BasicBlock(kernel, block, side, tiles))
                side = self.blocks[-1].side
        self.avg = kernel(global_mean, tiles=((), 256, 128, 64))
        self.classifier = Classifier(kernel, model.fc)

    @staticmethod
    def prepare(image):
        if image.shape != (3, 224, 224):
            raise ValueError("Expected a normalized 224x224 RGB input")
        padded = pad(image.permute(1, 2, 0), (0, 13, 3, 3, 3, 3))
        return padded.contiguous().view(230, 230 * 16).half().npu()

    def __call__(self, image):
        x = self.pool(self.stem(image))
        for block in self.blocks:
            x = block(x)
        return self.classifier(self.avg(x))
