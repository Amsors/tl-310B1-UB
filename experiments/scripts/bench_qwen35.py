"""Time CPU FP32, TileLang resident/hybrid and OM on the same Qwen3.5 IDs."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
from time import perf_counter

from common import QWEN35, ROOT, Records, board, measure, save_request

SHORT_IDS = json.loads(Path(__file__).with_name("qwen35_input20.json").read_text())
EOS = {248044}
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"


def input_ids(length):
    return (SHORT_IDS * ((length + len(SHORT_IDS) - 1) // len(SHORT_IDS)))[:length]


def make_om(args, records, cleanup):
    sys.path.insert(0, str(ROOT / "models/qwen3_5/om"))
    import numpy
    from qwen_om_runtime import StatefulOm

    start = perf_counter()
    engine = StatefulOm(args.om / "decode.om", args.om / "prefill.om", cleanup)
    if args.capacity != engine.capacity:
        raise ValueError(f"Expected OM capacity {args.capacity}, got {engine.capacity}")
    records.add("setup", graph_load_s=perf_counter() - start, numpy=numpy.__version__,
                capacity=engine.capacity, graph_dir=str(args.om), prefill_width=engine.prefill.width)

    def request(ids, _block, _rows):
        row = engine.generate(ids, args.steps, EOS)
        return dict(generated_ids=row["generated_token_ids"], prefill_ms=None,
                    ttft_ms=row["prefill_ms"], step_ms=[row["prefill_ms"], *row["decode_ms"]],
                    total_ms=row["elapsed_ms"], graph_execute_ms=row["execute_ms"])

    return request


def load_cpu(path):
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    start = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        path, local_files_only=True, dtype=torch.float32, attn_implementation="eager",
    ).eval()
    return model, tokenizer, perf_counter() - start


def cpu_prefill(model, ids):
    return model.model.language_model(ids[:, :-1], use_cache=True).past_key_values


def cpu_step(model, token, cache):
    output = model.model.language_model(token, past_key_values=cache, use_cache=True)
    return model.lm_head(output.last_hidden_state)[0, -1], output.past_key_values


def cpu_decode(model, token, cache, steps, eos, forced=None, collect=False):
    import torch

    ids, times, scores = [], [], []
    for index in range(steps):
        start = perf_counter()
        logits, cache = cpu_step(model, token, cache)
        token = logits.argmax().view(1, 1)
        token_id = token.item()
        times.append(perf_counter() - start)
        ids.append(token_id)
        if collect:
            scores.append(logits)
        if forced is None:
            if token_id in eos:
                break
        else:
            token = torch.tensor([[forced[index]]])
    return ids, scores, times, cache


def make_torch(args, records, cleanup):
    import torch
    from transformers import __version__ as transformers_version

    cleanup.enter_context(torch.inference_mode())
    model, _, load_s = load_cpu(args.weights)
    model_eos = model.generation_config.eos_token_id
    actual_eos = set(model_eos if isinstance(model_eos, list) else [model_eos])
    if actual_eos != EOS:
        raise ValueError(f"Unexpected model EOS {actual_eos}; expected {EOS}")
    metadata = dict(torch=torch.__version__, transformers=transformers_version,
                    cpu_threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
                    attention=model.config.text_config._attn_implementation, model_load_s=load_s)
    device = None
    if args.backend != "cpu":
        import torch_npu

        sys.path.insert(0, str(ROOT / "models/qwen3_5/tilelang_backend"))
        start = perf_counter()
        if args.backend == "tilelang":
            from device_decoder import DeltaLayer, DeviceDecoder

            device = DeviceDecoder(
                model, args.capacity, ub_chunks=args.ub_chunks, delta_rows=args.delta_rows[0],
            )
            mixers = [mixer for mixer, *_ in device.layers if isinstance(mixer, DeltaLayer)]
            del model
        else:
            from run_qwen import prepare_projections

            prepare_projections(model, keep_cpu_prefill=True)
        torch.npu.synchronize()
        metadata.update(prepare_s=perf_counter() - start, torch_npu=torch_npu.__version__)
    records.add("setup", **metadata)
    print(f"{args.backend} ready", flush=True)

    def request(ids, block, rows):
        tensor = torch.tensor([ids])
        if device is None:
            def decode(cache):
                tokens, _, times, _ = cpu_decode(model, tensor[:, -1:], cache, args.steps, EOS)
                return tokens, times

            return measure(lambda: cpu_prefill(model, tensor), decode)

        # Keep model weights resident. Change the launch configuration before
        # timing a fresh cache, prefill and decode on the same device.
        if len(args.delta_rows) > 1:
            for mixer in mixers:
                mixer.set_rows(rows)
        torch.npu.reset_peak_memory_stats()
        before = torch.npu.memory_allocated()

        def prepare():
            cache = device.new_cache()
            device.append(tensor[:, :-1], cache, delta_block_steps=block)
            return cache

        def decode(cache):
            ids_out, _, times = device.generate(tensor[:, -1:], cache, args.steps, EOS)
            assert cache.position == len(ids) + len(ids_out) - 1
            return ids_out, times

        row = measure(prepare, decode)
        row.update(npu_allocated_before_bytes=before,
                   npu_peak_allocated_bytes=torch.npu.max_memory_allocated(),
                   npu_peak_reserved_bytes=torch.npu.max_memory_reserved())
        return row

    return request


def request_order(blocks, row_counts, rep):
    """Alternate block order and balance the position of each row count."""
    shift = (max(0, rep) // 2) % len(row_counts)
    order = row_counts[shift:] + row_counts[:shift]
    pairs = [(block, rows) for block in blocks for rows in order]
    return pairs if rep % 2 == 0 else pairs[::-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["cpu", "tilelang", "hybrid", "om"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, default=QWEN35 / "weights")
    parser.add_argument("--om", type=Path, default=QWEN35 / "om/stateful-512")
    parser.add_argument("--lengths", type=int, nargs="+", default=[20, 128, 256])
    parser.add_argument("--blocks", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--capacity", type=int, default=512)
    parser.add_argument("--ub-chunks", type=int, default=1, help="Cache and vocabulary UB tiles")
    parser.add_argument("--delta-rows", type=int, nargs="+", choices=(8, 16, 32, 64),
                        default=[16], help="Interleave these row counts within the same model")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--extra-repeats", type=int, default=0,
                        help="Extend a complete length group to ten pairs")
    args = parser.parse_args()
    if min(args.lengths) < 2 or args.steps < 1 or args.repeats < 1:
        parser.error("Need at least two input tokens and positive steps/repeats")
    if args.ub_chunks < 1:
        parser.error("--ub-chunks must be positive")
    if len(set(args.delta_rows)) != len(args.delta_rows):
        parser.error("--delta-rows must contain distinct sizes")
    if args.backend != "tilelang" and (args.ub_chunks != 1 or args.delta_rows != [16]):
        parser.error("--ub-chunks and --delta-rows require the tilelang backend")
    if args.backend in {"tilelang", "om"} and max(args.lengths) + args.steps > args.capacity:
        parser.error("Request exceeds cache capacity")
    records = Records(args.output)
    records.add("metadata", model="qwen35", backend=args.backend, revision=REVISION,
                ub_chunks=args.ub_chunks,
                delta_rows=args.delta_rows[0] if len(args.delta_rows) == 1 else args.delta_rows,
                ub_strategy=os.getenv("TL_ASCEND_UB_STRATEGY", ""),
                eos=sorted(EOS), **board())
    with ExitStack() as cleanup:
        request = (make_om if args.backend == "om" else make_torch)(args, records, cleanup)
        for length in args.lengths:
            case = f"q35-{length}"
            ids = input_ids(length)
            records.add("input", case=case, input_ids=ids)
            blocks = args.blocks if args.backend == "tilelang" else [None]
            settings = request_order(blocks, args.delta_rows, 0)
            samples = []
            for rep in range(-1, args.repeats + args.extra_repeats):
                if rep == args.repeats:
                    # Extend a group if either the TTFT or per-request steady spread reaches 10%.
                    from statistics import median, quantiles

                    def spread(values):
                        if len(values) < 2:
                            return 0.0
                        q1, _, q3 = quantiles(values, method="inclusive")
                        return (q3 - q1) / median(values)

                    if not any(
                        spread([r["ttft_ms"] for key, r in samples if key == setting]) >= .10
                        or (args.steps > 1 and spread([
                            sum(r["step_ms"][1:]) / (len(r["step_ms"]) - 1)
                            for key, r in samples if key == setting and len(r["step_ms"]) > 1
                        ]) >= .10)
                        for setting in settings
                    ):
                        break
                for block, rows in request_order(blocks, args.delta_rows, rep):
                    row = request(ids, block, rows)
                    save_request(records, rep, case, args.backend, args.steps, EOS, row,
                                 delta_rows=rows if args.backend == "tilelang" else None,
                                 block=block, capacity=args.capacity if args.backend in
                                 {"tilelang", "om"} else None)
                    if rep >= 0:
                        samples.append(((block, rows), row))
                    detail = f" rows={rows}" if len(args.delta_rows) > 1 else ""
                    print(case, rep + 1, block, f'TTFT {row["ttft_ms"]:.1f} ms{detail}', flush=True)
            records.add("board", case=case, **board())


if __name__ == "__main__":
    main()
