"""Check 310B1 row/column reductions and resident-UB broadcast against CPU."""
import tilelang
import tilelang.language as T
import torch
import torch_npu  # noqa: F401


@tilelang.jit(out_idx=[-1], target="ascendc")
def reduce_tile(rows, cols, axis, op):
    out_size = cols if axis == 0 else rows

    @T.prim_func
    def main(A: T.Tensor((rows, cols), "float32"), B: T.Tensor((out_size,), "float32")):
        with T.Kernel(1, threads=1, is_npu=True):
            a = T.alloc_ub((rows, cols), "float32")
            b = T.alloc_ub((out_size,), "float32")
            T.copy(A, a)
            T.barrier_all()
            if op == "max":
                T.reduce_max(a, b, dim=axis)
            elif op == "min":
                T.reduce_min(a, b, dim=axis)
            else:
                T.reduce_sum(a, b, dim=axis)
            T.barrier_all()
            T.copy(b, B)

    return main


@tilelang.jit(out_idx=[-1], target="ascendc")
def broadcast_tile(rows, cols, axis):
    length = cols if axis == 0 else rows

    @T.prim_func
    def main(A: T.Tensor((length,), "float32"), B: T.Tensor((rows, cols), "float32")):
        with T.Kernel(1, threads=1, is_npu=True):
            a = T.alloc_ub((length,), "float32")
            b = T.alloc_ub((rows, cols), "float32")
            T.copy(A, a)
            T.barrier_all()
            T.tile.broadcast(b, a, axis=axis)
            T.barrier_all()
            T.copy(b, B)

    return main


def main():
    torch.manual_seed(0)
    rows, cols = 32, 96
    a = torch.randn(rows, cols)
    for op, axis, reference in (
        ("max", 1, torch.amax),
        ("sum", 0, torch.sum),
        ("max", 0, torch.amax),
        ("min", 0, torch.amin),
        ("min", 1, torch.amin),
    ):
        actual = reduce_tile(rows, cols, axis, op)(a.npu()).cpu()
        expected = reference(a, dim=axis)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
        print(f"reduce {op} axis={axis} passed", flush=True)

    for axis in (0, 1):
        src = torch.randn(cols if axis == 0 else rows)
        actual = broadcast_tile(rows, cols, axis)(src.npu()).cpu()
        expected = src.unsqueeze(axis).expand(rows, cols)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        print(f"broadcast axis={axis} passed", flush=True)


if __name__ == "__main__":
    main()
