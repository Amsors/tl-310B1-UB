"""Check 310B1 elementwise kernels against CPU references."""
import tilelang
import tilelang.language as T
import torch
import torch_npu  # noqa: F401


@tilelang.jit(out_idx=[-1], target="ascendc")
def vector_op(op, dtype, n, block):
    @T.prim_func
    def main(A: T.Tensor((n,), dtype), B: T.Tensor((n,), dtype), C: T.Tensor((n,), dtype)):
        with T.Kernel(T.ceildiv(n, block), threads=1, is_npu=True) as cid:
            start = cid * block
            a = T.alloc_ub((block,), dtype)
            b = T.alloc_ub((block,), dtype)
            c = T.alloc_ub((block,), dtype)
            T.copy(A[start : start + block], a)
            T.copy(B[start : start + block], b)
            T.barrier_all()
            if op == "abs":
                T.tile.abs(c, a)
            elif op == "sqrt":
                T.tile.sqrt(c, a)
            elif op == "leaky_relu":
                T.tile.leaky_relu(c, a, 0.25)
            elif op == "bitwise_and":
                T.tile.bitwise_and(c, a, b)
            elif op == "div":
                T.tile.div(c, a, b)
            else:
                T.tile.add(c, a, b)
            T.barrier_all()
            T.copy(c, C[start : start + block])

    return main


def main():
    torch.manual_seed(0)
    cases = (
        ("abs", torch.float32, 2048, torch.abs),
        ("sqrt", torch.float32, 1035, lambda a: a.abs().sqrt()),
        ("leaky_relu", torch.float32, 2048, lambda a: torch.nn.functional.leaky_relu(a, 0.25)),
        ("bitwise_and", torch.int16, 2048, torch.bitwise_and),
        ("div", torch.float32, 2048, torch.div),
        ("add", torch.float16, 1035, torch.add),
    )
    for op, dtype, n, reference in cases:
        if dtype == torch.int16:
            a = torch.randint(-32768, 32768, (n,), dtype=dtype)
            b = torch.randint(-32768, 32768, (n,), dtype=dtype)
        else:
            a = torch.randn(n, dtype=dtype)
            b = torch.randn(n, dtype=dtype)
        if op == "sqrt":
            a = a.abs()
        if op == "div":
            b = b.abs() + 0.25
        expected = reference(a, b) if op in ("bitwise_and", "div", "add") else reference(a)
        actual = vector_op(op, str(dtype).removeprefix("torch."), n, 1024)(a.npu(), b.npu()).cpu()
        rtol, atol = (1e-3, 1e-4) if op in ("sqrt", "div") else (0, 0)
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
        print(f"{op} {dtype} n={n} passed", flush=True)


if __name__ == "__main__":
    main()
