"""Device-resident Qwen3.5 prefill and single-token decode with PyACL."""

from time import perf_counter
from typing import NamedTuple

import acl
import numpy as np


HOST_TO_DEVICE = 1
DEVICE_TO_HOST = 2
DEVICE_TO_DEVICE = 3
ACL_DTYPES = {0: np.float32, 1: np.float16, 3: np.int32}


def check(status, operation):
    if status:
        raise RuntimeError(f"{operation} failed ({status})\n{acl.get_recent_err_msg()}")


def get(result, operation):
    value, status = result
    check(status, operation)
    return value


def allocated(value, operation):
    if not value:
        raise RuntimeError(f"{operation} failed\n{acl.get_recent_err_msg()}")
    return value


def init_device(cleanup):
    check(acl.init(), "acl.init")
    cleanup.callback(acl.finalize)
    check(acl.rt.set_device(0), "acl.rt.set_device")
    cleanup.callback(acl.rt.reset_device, 0)


class TensorSpec(NamedTuple):
    shape: tuple
    dtype: type
    size: int


class DeviceBuffer(NamedTuple):
    ptr: int
    size: int

    def put(self, value):
        if value.nbytes != self.size or not value.flags.c_contiguous:
            raise ValueError("Host tensor does not match the OM buffer")
        check(
            acl.rt.memcpy(self.ptr, self.size, value.ctypes.data, self.size, HOST_TO_DEVICE),
            "acl.rt.memcpy host to device",
        )

    def read(self, value):
        if value.nbytes != self.size or not value.flags.c_contiguous:
            raise ValueError("Host tensor does not match the OM buffer")
        check(
            acl.rt.memcpy(value.ctypes.data, self.size, self.ptr, self.size, DEVICE_TO_HOST),
            "acl.rt.memcpy device to host",
        )

    def clear(self):
        check(acl.rt.memset(self.ptr, self.size, 0, self.size), "acl.rt.memset")


def device_buffer(size, cleanup):
    ptr = get(acl.rt.malloc(size, 0), "acl.rt.malloc")
    cleanup.callback(acl.rt.free, ptr)
    return DeviceBuffer(ptr, size)


def dataset(buffers, cleanup):
    handle = allocated(acl.mdl.create_dataset(), "acl.mdl.create_dataset")
    cleanup.callback(acl.mdl.destroy_dataset, handle)
    for ptr, size in buffers:
        buffer = allocated(acl.create_data_buffer(ptr, size), "acl.create_data_buffer")
        cleanup.callback(acl.destroy_data_buffer, buffer)
        get(acl.mdl.add_dataset_buffer(handle, buffer), "acl.mdl.add_dataset_buffer")
    return handle


class OmGraph:
    def __init__(self, path, cleanup):
        self.model = get(acl.mdl.load_from_file(str(path)), f"load OM {path}")
        cleanup.callback(acl.mdl.unload, self.model)
        desc = allocated(acl.mdl.create_desc(), "acl.mdl.create_desc")
        cleanup.callback(acl.mdl.destroy_desc, desc)
        check(acl.mdl.get_desc(desc, self.model), "acl.mdl.get_desc")
        self.inputs = self.specs(desc, output=False)
        self.outputs = self.specs(desc, output=True)

    @staticmethod
    def specs(desc, *, output):
        if output:
            count = acl.mdl.get_num_outputs(desc)
            dims = acl.mdl.get_output_dims
            dtype_at = acl.mdl.get_output_data_type
            size_at = acl.mdl.get_output_size_by_index
        else:
            count = acl.mdl.get_num_inputs(desc)
            dims = acl.mdl.get_input_dims
            dtype_at = acl.mdl.get_input_data_type
            size_at = acl.mdl.get_input_size_by_index
        specs = []
        for index in range(count):
            shape = tuple(get(dims(desc, index), "get OM tensor shape")["dims"])
            dtype = ACL_DTYPES.get(dtype_at(desc, index))
            size = size_at(desc, index)
            if (
                dtype is None
                or any(dim < 1 for dim in shape)
                or size != np.prod(shape, dtype=np.int64) * np.dtype(dtype).itemsize
            ):
                raise ValueError(
                    f"Unsupported OM tensor at index {index}: {shape}, {dtype}, {size}"
                )
            specs.append(TensorSpec(shape, dtype, size))
        return tuple(specs)

    def execute(self, inputs, outputs):
        check(acl.mdl.execute(self.model, inputs, outputs), "acl.mdl.execute")


class StatefulStep:
    def __init__(self, graph, cleanup):
        self.graph = graph
        if len(graph.inputs) != 6 or len(graph.outputs) != 4:
            raise ValueError("Expected a stateful Qwen OM with six inputs and four outputs")
        tokens, positions, mask, kv, conv, recurrent = graph.inputs
        logits, new_kv, new_conv, new_recurrent = graph.outputs
        if len(tokens.shape) != 2 or len(kv.shape) != 4:
            raise ValueError("Unexpected stateful OM token or KV shape")
        self.width = tokens.shape[1]
        self.capacity = kv.shape[1]
        self.vocab_size = logits.shape[-1]
        width, capacity = self.width, self.capacity
        if (
            capacity < 2
            or not 1 <= width <= capacity
            or tokens.shape != (1, width)
            or positions.shape != (width,)
            or tokens.dtype != np.int32
            or positions.dtype != np.int32
            or mask.shape != (1, 1, width, capacity + width)
            or mask.dtype != np.float16
            or kv.dtype != np.float16
            or new_kv.dtype != kv.dtype
            or new_kv.shape != (kv.shape[0], width, *kv.shape[2:])
            or conv != new_conv
            or recurrent != new_recurrent
            or conv.dtype != np.float16
            or recurrent.dtype != np.float32
            or logits.shape not in {(self.vocab_size,), (1, self.vocab_size)}
            or logits.dtype not in (np.float16, np.float32)
        ):
            raise ValueError("Unexpected stateful Qwen OM tensor interface")
        self.token_device, self.position_device, self.mask_device = (
            device_buffer(spec.size, cleanup) for spec in (tokens, positions, mask)
        )
        self.logits_device = device_buffer(logits.size, cleanup)
        self.kv_output = device_buffer(new_kv.size, cleanup)
        self.logits = np.empty(self.vocab_size, dtype=logits.dtype)
        self.mask = np.empty(mask.shape, dtype=mask.dtype)
        self.chunk_mask = np.triu(np.full((width, width), -10_000, dtype=mask.dtype), k=1)
        self.positions = np.arange(width, dtype=np.int32)
        self.kv_rows = kv.shape[0]
        self.kv_token_bytes = new_kv.size // (self.kv_rows * width)

    def bind(self, kv, states, cleanup):
        self.calls = tuple(
            (
                dataset(
                    (self.token_device, self.position_device, self.mask_device, kv, *states[index]),
                    cleanup,
                ),
                dataset((self.logits_device, self.kv_output, *states[1 - index]), cleanup),
            )
            for index in range(2)
        )
        self.kv = kv

    def run(self, tokens, position, state_index, *, need_logits):
        self.token_device.put(np.asarray([tokens], dtype=np.int32))
        self.position_device.put(self.positions + position)
        self.mask[..., :position] = 0
        self.mask[..., position : self.capacity] = -10_000
        self.mask[..., self.capacity :] = self.chunk_mask
        self.mask_device.put(self.mask)
        start = perf_counter()
        self.graph.execute(*self.calls[state_index])
        execute_ms = (perf_counter() - start) * 1000

        # New KV occupies contiguous token rows per key/value plane. Append it
        # directly on device, with no copy of the accumulated cache to the host.
        source_stride = self.width * self.kv_token_bytes
        target_stride = self.capacity * self.kv_token_bytes
        for row in range(self.kv_rows):
            target = row * target_stride + position * self.kv_token_bytes
            check(
                acl.rt.memcpy(
                    self.kv.ptr + target,
                    target_stride - position * self.kv_token_bytes,
                    self.kv_output.ptr + row * source_stride,
                    source_stride,
                    DEVICE_TO_DEVICE,
                ),
                "append KV on device",
            )
        if not need_logits:
            return None, execute_ms
        self.logits_device.read(self.logits)
        if not np.isfinite(self.logits).all():
            raise RuntimeError("OM returned non-finite logits")
        return int(self.logits.argmax()), execute_ms


class StatefulOm:
    def __init__(self, decode_path, prefill_path, cleanup):
        init_device(cleanup)
        self.decode = StatefulStep(OmGraph(decode_path, cleanup), cleanup)
        if self.decode.width != 1:
            raise ValueError("The decode OM must accept one token per call")
        self.prefill = self.decode
        if prefill_path is not None:
            self.prefill = StatefulStep(OmGraph(prefill_path, cleanup), cleanup)
            if (
                self.prefill.graph.inputs[3:] != self.decode.graph.inputs[3:]
                or self.prefill.graph.outputs[0] != self.decode.graph.outputs[0]
            ):
                raise ValueError("Prefill and decode OM cache and logits interfaces must match")

        kv, conv, recurrent = self.decode.graph.inputs[3:]
        self.kv = device_buffer(kv.size, cleanup)
        self.states = tuple(
            (device_buffer(conv.size, cleanup), device_buffer(recurrent.size, cleanup))
            for _ in range(2)
        )
        for step in {self.decode, self.prefill}:
            step.bind(self.kv, self.states, cleanup)
        self.capacity = self.decode.capacity
        self.vocab_size = self.decode.vocab_size

    def generate(self, input_ids, max_new_tokens, eos_ids):
        if not input_ids or max_new_tokens < 1 or len(input_ids) + max_new_tokens > self.capacity:
            raise ValueError(f"Input and requested output must fit in {self.capacity} tokens")
        start = perf_counter()
        self.kv.clear()
        for buffer in self.states[0]:
            buffer.clear()
        position, state_index, execute_ms = 0, 0, 0.0
        while position < len(input_ids):
            remaining = len(input_ids) - position
            step = self.prefill if remaining >= self.prefill.width else self.decode
            end = position + step.width
            next_token, device_ms = step.run(
                input_ids[position:end], position, state_index, need_logits=end == len(input_ids)
            )
            execute_ms += device_ms
            position, state_index = end, 1 - state_index
        prefill_ms = (perf_counter() - start) * 1000
        generated = [next_token]
        decode_ms = []
        while len(generated) < max_new_tokens and next_token not in eos_ids:
            step_start = perf_counter()
            next_token, device_ms = self.decode.run(
                [next_token], position, state_index, need_logits=True
            )
            execute_ms += device_ms
            generated.append(next_token)
            position, state_index = position + 1, 1 - state_index
            decode_ms.append((perf_counter() - step_start) * 1000)
        return {
            "generated_token_ids": generated,
            "prefill_ms": prefill_ms,
            "decode_ms": decode_ms,
            "execute_ms": execute_ms,
            "elapsed_ms": (perf_counter() - start) * 1000,
        }
