"""A same-interface, single-launch control for the existing LSTM vector stage."""

from collections import Counter

from tilelang import tvm

from round4_cases import lstm_args

tir = tvm.tir


def half_row_kernel(prim, args):
    """Use 32 half rows to process 16 rows without packing or moving GM data.

    All gate, cell and output tensors are already flat. The two biases
    are shared across rows. They need their full external size and must
    select the appropriate column half for each logical row.
    """
    from scan_ub import example

    rows, half = args[:2]
    assert args == (32, *lstm_args(half, args[-1])[1:]) and half % 32 == 0
    full, _ = example("lstm", lstm_args(half * 2, args[-1]))
    assert len(prim.params) == len(full.params) == 13
    mapping = dict(prim.buffer_map)
    names = ("B_ih", "B_hh")
    replacements = {}
    for param in prim.params[1:3]:
        old = mapping[param]
        assert old.name in names and list(map(int, old.shape)) == [4 * half]
        new = tir.decl_buffer(
            (8 * half,),
            old.dtype,
            old.name,
            data=old.data,
            elem_offset=old.elem_offset,
            scope=old.scope(),
            data_alignment=old.data_alignment,
            offset_factor=old.offset_factor,
        )
        replacements[old.data] = mapping[param] = new

    blocks = []

    def find_index(node):
        if isinstance(node, tir.AttrStmt) and node.attr_key == "thread_extent":
            if node.node.thread_tag == "blockIdx.x":
                assert int(node.value) == rows
                blocks.append(node.node.var)

    tir.stmt_functor.post_order_visit(prim.body, find_index)
    (cid,) = blocks
    seen = Counter()

    def reindex(load):
        if isinstance(load, tir.Block):
            # Keep region metadata consistent with the rewritten loads.
            block = load
            reads = []
            for region in block.reads:
                buf = replacements.get(region.buffer.data)
                if buf is not None:
                    region = tir.BufferRegion(buf, [tvm.ir.Range(0, 8 * half)])
                reads.append(region)
            assert not any(w.buffer.data in replacements for w in block.writes)
            return tir.Block(
                block.iter_vars,
                reads,
                block.writes,
                block.name_hint,
                block.body,
                block.init,
                block.alloc_buffers,
                block.match_buffers,
                block.annotations,
                getattr(block, "span", None),
            )
        if load.buffer.data not in replacements:
            return load
        buf = replacements[load.buffer.data]
        (base,) = load.indices
        assert isinstance(base, tir.IntImm) and int(base) % half == 0
        gate = int(base) // half
        seen[buf.name, gate] += 1
        return tir.BufferLoad(buf, [(2 * gate + cid % 2) * half])

    body = tir.stmt_functor.ir_transform(prim.body, None, reindex, ["tir.BufferLoad", "tir.Block"])
    assert seen == {(name, gate): 2 for name in names for gate in range(4)}
    result = tir.PrimFunc(prim.params, body, prim.ret_type, mapping, prim.attrs, prim.span)

    for p, q in zip(result.params, full.params):
        buf, ref = result.buffer_map[p], full.buffer_map[q]
        assert buf.name == ref.name and not buf.strides
        tvm.ir.assert_structural_equal(buf, ref, map_free_vars=True)
    return result
