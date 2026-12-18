"""Compare greedy IDs and aligned logits, inspect request cache and capacity."""

import argparse
from copy import deepcopy
from hashlib import sha256
import os
from pathlib import Path
import sys
from time import perf_counter

import torch
import torch_npu  # noqa: F401

from bench_qwen35 import EOS, cpu_decode, cpu_prefill, cpu_step, input_ids, load_cpu
from common import QWEN35, ROOT, Records, board

sys.path.insert(0, str(ROOT / "models/qwen3_5/tilelang_backend"))
from device_decoder import DeviceDecoder
from run_qwen import encode_prompt

CASES = [
    ("long-en", "List the numbers from 1 to 40 in order, separated by commas. "
     "Write every number and nothing else.", 36),
    ("eos-en", "What is 2 + 2? Answer in one short sentence.", 20),
    ("real-zh", "请用一句话回答：一年有几个月？", 12),
]


def differences(a, b):
    delta = (a.float() - b.float())
    return {"exact": torch.equal(a, b), "max_abs": delta.abs().max().item(),
            "rms": delta.square().mean().sqrt().item()}


def tensor_digest(tensors):
    """Compare the actual CPU-side bytes across separate compiler and JIT runs."""
    digest = sha256()
    for tensor in tensors:
        digest.update(tensor.contiguous().view(torch.uint8).numpy())
    return digest.hexdigest()


def compare_cache(a, b):
    assert a.position == b.position
    fields = ("history", "recurrent", "keys", "values")
    results = {}
    for name in fields:
        ref, candidate = getattr(a, name).cpu(), getattr(b, name).cpu()
        if name in {"keys", "values"}:
            ref, candidate = ref[:, :a.position], candidate[:, :b.position]
        results[name] = {"shape": list(ref.shape), "dtype": str(ref.dtype),
                         "block8_sha256": tensor_digest([candidate]),
                         **differences(ref, candidate)}
    return results


def first_difference(a, b):
    for index, (x, y) in enumerate(zip(a, b), 1):
        if x != y:
            return index
    return None if len(a) == len(b) else min(len(a), len(b)) + 1


def same_input_logits(device, ids, candidate, block):
    cache = device.new_cache()
    device.append(ids[:, :-1], cache, delta_block_steps=block)
    token = ids[:, -1:]
    scores = []
    for token_id in candidate:
        _, logits = device.step(device.input_tokens(token)[0], cache)
        scores.append(logits.cpu().float())
        token = torch.tensor([[token_id]])
    return scores


def cpu_reference(model, ids, candidate, scores, budget):
    """Reuse the shared CPU prefix and fork its cache on the first greedy divergence."""
    cache = cpu_prefill(model, ids)
    token = ids[:, -1:]
    cpu_ids, aligned = [], []
    divergent = None
    for index, (token_id, npu_logits) in enumerate(zip(candidate, scores, strict=True), 1):
        logits, cache = cpu_step(model, token, cache)
        values, top_ids = logits.topk(2)
        top_id = top_ids[0].item()
        aligned.append({"step": index, "candidate_id": token_id, "cpu_top1": top_id,
                        "cpu_top2": top_ids[1].item(), "cpu_top_margin": (values[0] - values[1]).item(),
                        **differences(npu_logits, logits)})
        if divergent is None:
            cpu_ids.append(top_id)
            if token_id != top_id:
                divergent = deepcopy(cache)
        token = torch.tensor([[token_id]])

    if cpu_ids[-1] not in EOS and len(cpu_ids) < budget:
        later, _, _, _ = cpu_decode(
            model, torch.tensor([[cpu_ids[-1]]]), divergent if divergent is not None else cache,
            budget - len(cpu_ids), EOS,
        )
        cpu_ids.extend(later)
    return cpu_ids, aligned


def run_case(device, model, tokenizer, records, name, ids, text, budget, cpu_check):
    out1, out8 = device.new_cache(), device.new_cache()
    device.append(ids[:, :-1], out1, delta_block_steps=1)
    device.append(ids[:, :-1], out8, delta_block_steps=8)
    prefix_cache = compare_cache(out1, out8)
    a, scores_a, _ = device.generate(ids[:, -1:], out1, budget, EOS, True)
    b, scores_b, _ = device.generate(ids[:, -1:], out8, budget, EOS, True)
    assert out1.position == ids.numel() + len(a) - 1
    assert out8.position == ids.numel() + len(b) - 1
    final_cache = compare_cache(out1, out8) if out1.position == out8.position else None
    if a != b:
        scores_a = same_input_logits(device, ids, b, 1)
    assert all(bool(x.isfinite().all()) for x in scores_a + scores_b)
    logits = [differences(x, y) for x, y in zip(scores_a, scores_b, strict=True)]
    cpu_ids, cpu_logits = (cpu_reference(model, ids, b, scores_b, budget)
                           if cpu_check else (None, None))
    records.add("correctness", case=name, prompt=text, input_ids=ids[0].tolist(),
                planned_tokens=budget, ids_block1=a, ids_block8=b, ids_cpu=cpu_ids,
                text_block8=tokenizer.decode(b, skip_special_tokens=True),
                block8_stop="eos" if b[-1] in EOS else "limit", cache_position=out8.position,
                block_first_difference=first_difference(a, b),
                cpu_first_difference=first_difference(b, cpu_ids) if cpu_check else None,
                logits_block8_sha256=tensor_digest(scores_b),
                logits_block1_vs_block8=logits, logits_block8_vs_cpu_aligned=cpu_logits,
                cache_after_prefill=prefix_cache, cache_after_decode=final_cache)
    if name == "capacity-504" and len(b) == budget:
        device.append(torch.tensor([b[-1]]), out8, delta_block_steps=8)
        assert out8.position == 512
        try:
            device.append(torch.tensor([b[-1]]), out8, delta_block_steps=8)
        except ValueError as error:
            records.add("capacity", case=name, full_position=out8.position,
                        overflow_rejected=True, error=str(error))
        else:
            raise AssertionError("513th cache position was accepted")
    print(name, f"block1={len(a)} block8={len(b)} cpu={len(cpu_ids) if cpu_check else '-'}",
          flush=True)


def append_boundaries(device, records):
    for length in (31, 32, 33):
        ids = torch.tensor([input_ids(length + 1)])
        ref = device.new_cache()
        device.append(ids[:, :-1], ref)
        a, _, _ = device.generate(ids[:, -1:], ref, 1, set())
        forced_eos = {a[0]}
        for pieces in ((length,), (7, length - 7)):
            results = []
            for block in (1, 8):
                cache = device.new_cache()
                for part in ids[:, :-1].split(pieces, dim=1):
                    device.append(part.contiguous(), cache, delta_block_steps=block)
                assert cache.position == length
                first, logits, _ = device.generate(ids[:, -1:], cache, 8, forced_eos, True)
                assert first == a and cache.position == length + 1
                resumed, later, _ = device.generate(torch.tensor([[first[-1]]]), cache, 2, set(), True)
                assert cache.position == length + 3
                results.append((first + resumed, logits + later, cache))
            a_ids, a_logits, a_cache = results[0]
            b_ids, b_logits, b_cache = results[1]
            records.add("split_boundary", prefix_tokens=length, chunk_tokens=pieces,
                        forced_stop_id=a[0], resumed_ids=b_ids[1:], ids_equal=a_ids == b_ids,
                        logits=[differences(x, y) for x, y in zip(a_logits, b_logits, strict=True)],
                        cache=compare_cache(a_cache, b_cache))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, default=QWEN35 / "weights")
    parser.add_argument("--mode", choices=("real", "boundaries", "legacy"), default="real")
    parser.add_argument("--ub-chunks", type=int, default=1, help="Cache and vocabulary UB tiles")
    parser.add_argument("--delta-rows", type=int, choices=(8, 16, 32, 64), default=16)
    parser.add_argument("--tile-ub-bytes", type=int, help="Select DeltaNet, cache and vocabulary tiles")
    args = parser.parse_args()
    if args.ub_chunks < 1:
        parser.error("--ub-chunks must be positive")
    records = Records(args.output)
    records.add("metadata", mode=args.mode, capacity=512, eos=sorted(EOS), tile_ub_bytes=args.tile_ub_bytes,
                ub_chunks=args.ub_chunks, delta_rows=args.delta_rows,
                ub_strategy=os.getenv("TL_ASCEND_UB_STRATEGY", ""), **board())
    model, tokenizer, load_s = load_cpu(args.weights)
    start = perf_counter()
    device = DeviceDecoder(model, 512, ub_chunks=args.ub_chunks, delta_rows=args.delta_rows,
                           tile_ub_bytes=args.tile_ub_bytes)
    records.add("setup", model_load_s=load_s, prepare_s=perf_counter() - start)
    if args.mode == "real":
        for name, text, budget in CASES:
            run_case(device, model, tokenizer, records, name, encode_prompt(tokenizer, text),
                     text, budget, True)
    elif args.mode == "boundaries":
        tail = encode_prompt(tokenizer, "What is 2 + 2? Answer in one short sentence.")
        filler = tokenizer.encode("The reference manual has several chapters. " * 100,
                                  add_special_tokens=False)
        ids = torch.tensor([[*tail[0, :3].tolist(), *filler[:504 - tail.numel()],
                             *tail[0, 3:].tolist()]])
        assert ids.numel() == 504
        run_case(device, model, tokenizer, records, "capacity-504", ids,
                 tokenizer.decode(ids[0], skip_special_tokens=False), 8, False)
        append_boundaries(device, records)
    else:
        for length in (20, 32, 128, 256):
            run_case(device, model, tokenizer, records, f"synthetic-{length}",
                     torch.tensor([input_ids(length)]), None, 8, False)
    if device.tiling is not None:
        for (factory, _), plan in device.tiling.plans.items():
            records.add("tile", factory=factory.__name__, args=plan.args, peak=plan.peak,
                        live=plan.live, rejected=plan.rejected, source_sha256=plan.source_sha256)
    records.add("board", **board())


if __name__ == "__main__":
    main()
