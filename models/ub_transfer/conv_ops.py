"""NHWC convolutions lower to patch extraction followed by the shared Cube GEMM."""

import tilelang
import tilelang.language as T

from qwen_common.prefill_gemm import PREFILL_BLOCK_ROWS


def padded_rows(side: int) -> int:
    count = side * side
    return count + (-count % PREFILL_BLOCK_ROWS)


@tilelang.jit(out_idx=[-1])
def stem_patches():
    """A 7x7, stride-2 convolution on an RGB image padded to 230x230x16."""

    @T.prim_func
    def main(
        image: T.Tensor((230, 230 * 16), "float16"),
        output: T.Tensor((112 * 112, 896), "float16"),
    ):
        with T.Kernel(112 * 112, threads=1, is_npu=True) as block:
            row, col = block // 112 * 2, block % 112 * 2
            patch = T.alloc_ub((896,), "float16")
            with T.Scope("V"):
                T.tile.fill(patch, 0.0)
                T.barrier_all()
                for i in T.serial(7):
                    T.copy(image[row + i, col * 16], patch[i * 112 : (i + 1) * 112])
                T.barrier_all()
                T.copy(patch, output[block, 0])

    return main


@tilelang.jit(out_idx=[-1])
def patches(side: int, channels: int, kernel: int, stride: int, positions: int | None = None):
    """Lay out one patch in disjoint contiguous groups of kernel positions."""
    if kernel not in (1, 3) or stride not in (1, 2) or side <= 0 or side % stride:
        raise ValueError("Expected 1x1 or 3x3 convolution with integral output side")
    if channels <= 0 or channels % 64:
        raise ValueError("Expected complete Cube tiles")
    size = side // stride
    src_rows, dst_rows = padded_rows(side), padded_rows(size)
    items = kernel * kernel
    if positions is None:
        positions = items
    if positions < 1 or items % positions:
        raise ValueError("A patch group must divide the number of spatial positions")
    groups = items // positions
    width = items * channels
    pad = kernel // 2

    @T.prim_func
    def main(
        x: T.Tensor((src_rows, channels), "float16"),
        output: T.Tensor((dst_rows, width), "float16"),
    ):
        with T.Kernel(dst_rows * groups, threads=1, is_npu=True) as pixel:
            spatial = pixel // groups
            start = pixel % groups * positions
            patch = T.alloc_ub((positions * channels,), "float16")
            with T.Scope("V"):
                T.tile.fill(patch, 0.0)
                T.barrier_all()
                if spatial < size * size:
                    for i in T.serial(positions):
                        y = spatial // size * stride + (start + i) // kernel - pad
                        z = spatial % size * stride + (start + i) % kernel - pad
                        if y >= 0 and y < side and z >= 0 and z < side:
                            T.copy(x[y * side + z, 0], patch[i * channels : (i + 1) * channels])
                T.barrier_all()
                T.copy(patch, output[spatial, start * channels])

    return main


@tilelang.jit(out_idx=[-1])
def batch_norm(channels: int, mode: str, tile: int, width: int | None = None):
    """Inference BN with optional residual and ReLU. The shortcut uses plain BN."""
    if channels not in (64, 128, 256, 512) or mode not in ("relu", "add_relu", "shortcut"):
        raise ValueError("Unsupported ResNet-18 channel count or activation")
    if tile <= 0 or PREFILL_BLOCK_ROWS % tile:
        raise ValueError("BN tile must divide the Cube row stride")
    if width is None:
        width = channels
    # Each copy is contiguous. Slicing channels across multiple rows would
    # require a strided DMA and a different layout in UB.
    if width <= 0 or width % 64 or channels % width or (width != channels and tile != 1):
        raise ValueError("BN requires complete rows or one aligned channel slice")
    groups = channels // width
    rows = T.symbolic("rows")
    count = tile * width

    @T.prim_func
    def main(
        input_data: T.Tensor((rows, channels), "float16"),
        scale: T.Tensor((channels,), "float32"),
        offset: T.Tensor((channels,), "float32"),
        skip: T.Tensor((rows, channels), "float16"),
        output: T.Tensor((rows, channels), "float16"),
    ):
        with T.Kernel(rows // tile * groups, threads=1, is_npu=True) as block:
            row = block // groups * tile
            col = block % groups * width
            raw = T.alloc_ub((tile, width), "float16")
            weight = T.alloc_ub((width,), "float32")
            bias = T.alloc_ub((width,), "float32")
            x = T.alloc_ub((tile, width), "float32")
            affine = T.alloc_ub((tile, width), "float32")
            out = T.alloc_ub((tile, width), "float16")
            with T.Scope("V"):
                T.copy(input_data[row, col], raw)
                T.copy(scale[col], weight)
                T.copy(offset[col], bias)
                T.barrier_all()
                T.tile.cast(x, raw, "CAST_NONE", count)
                T.barrier_all()
                for i in T.serial(tile):
                    T.tile.mul(affine[i, :], x[i, :], weight)
                    T.tile.add(affine[i, :], affine[i, :], bias)
                T.barrier_all()
                if mode == "shortcut":
                    T.tile.cast(out, affine, "CAST_RINT", count)
                else:
                    active = T.alloc_ub((tile, width), "float32")
                    if mode == "add_relu":
                        h = T.alloc_ub((tile, width), "float16")
                        residual = T.alloc_ub((tile, width), "float32")
                        summed = T.alloc_ub((tile, width), "float32")
                        T.copy(skip[row, col], h)
                        T.barrier_all()
                        T.tile.cast(residual, h, "CAST_NONE", count)
                        T.barrier_all()
                        T.tile.add(summed, affine, residual)
                        T.barrier_all()
                        T.tile.relu(active, summed)
                    else:
                        T.tile.relu(active, affine)
                    T.barrier_all()
                    T.tile.cast(out, active, "CAST_RINT", count)
                T.barrier_all()
                T.copy(out, output[row, col])

    return main


@tilelang.jit(out_idx=[-1])
def max_pool():
    """All real values are nonnegative after the stem ReLU."""

    @T.prim_func
    def main(
        data: T.Tensor((112 * 112, 64), "float16"),
        output: T.Tensor((56 * 56, 64), "float16"),
    ):
        with T.Kernel(56 * 56, threads=1, is_npu=True) as pixel:
            value = T.alloc_ub((64,), "float16")
            acc = T.alloc_ub((64,), "float16")
            with T.Scope("V"):
                T.tile.fill(acc, 0.0)
                T.barrier_all()
                for i in T.serial(9):
                    y = pixel // 56 * 2 + i // 3 - 1
                    z = pixel % 56 * 2 + i % 3 - 1
                    if y >= 0 and y < 112 and z >= 0 and z < 112:
                        T.copy(data[y * 112 + z, 0], value)
                        T.barrier_all()
                        T.tile.max(acc, acc, value)
                        T.barrier_all()
                T.copy(acc, output[pixel, 0])

    return main


@tilelang.jit(out_idx=[-1])
def global_mean(width: int = 512):
    """Reduce only the 49 spatial pixels, excluding Cube row padding."""
    if width <= 0 or width % 64 or 512 % width:
        raise ValueError("Pool width must divide 512 in complete channel groups")

    @T.prim_func
    def main(
        data: T.Tensor((64, 512), "float16"),
        output: T.Tensor((512,), "float16"),
    ):
        with T.Kernel(512 // width, threads=1, is_npu=True) as cid:
            start = cid * width
            pixel = T.alloc_ub((width,), "float16")
            value = T.alloc_ub((width,), "float32")
            acc = T.alloc_ub((width,), "float32")
            out = T.alloc_ub((width,), "float16")
            with T.Scope("V"):
                T.tile.fill(acc, 0.0)
                T.barrier_all()
                for i in T.serial(49):
                    T.copy(data[i, start], pixel)
                    T.barrier_all()
                    T.tile.cast(value, pixel, "CAST_NONE", width)
                    T.tile.add(acc, acc, value)
                    T.barrier_all()
                T.tile.mul(acc, acc, 1.0 / 49)
                T.tile.cast(out, acc, "CAST_RINT", width)
                T.barrier_all()
                T.copy(out, output[start])

    return main
