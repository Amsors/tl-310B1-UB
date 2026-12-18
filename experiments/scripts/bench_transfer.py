"""Cross-architecture UB measurements with paired CPU references and M300 requests."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import random
import sys
from time import perf_counter_ns

import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401
import tilelang
from tilelang.engine.ascend_ub import select_ub_tile
from tilelang.transform.pass_config import process_default_pass_config

from common import ROOT, Records, board
from inspect_ub import inspect_kernel

sys.path.insert(0, str(ROOT / "models"))

NATIVE = 196352
STRATEGIES = ("linear", "auto", "reuse", "compact", "search", "inplace")
ASSETS = Path.home() / ".cache/tilelang-ub02"


@dataclass
class Case:
    name: str
    inputs: tuple
    expected: torch.Tensor
    details: dict


class Program:
    """Select and record one kernel per specialization, caching identical device code."""

    def __init__(self, records, policy, compiled):
        self.name = policy
        strategy, _, cap = policy.partition("@")
        self.strategy = strategy
        self.budget = int(cap) if cap else NATIVE
        if strategy not in STRATEGIES or (cap and strategy in ("linear", "auto")):
            raise ValueError(f"Unknown policy {policy} or unsupported budget for a legacy policy")
        self.records = records
        self.compiled = compiled
        self.kernels = {}

    def __call__(self, factory, *args, tiles=None):
        key = (factory, args, tiles)
        if key in self.kernels:
            return self.kernels[key]
        jit = factory.__jit_impl__
        options = process_default_pass_config("ascendc", jit.pass_configs)
        choices = [
            args + (tile if isinstance(tile, tuple) else (tile,)) for tile in (tiles or [()])
        ]
        print(self.name, factory.__name__, args, flush=True)
        if self.strategy in ("linear", "auto"):
            options.update(
                {"tl.ascend_ub_strategy": "", "tl.ascend_memory_planning": self.strategy == "auto"}
            )
            selected = choices[0]
            prim = factory.__wrapped__(*selected)
            with tilelang.tvm.transform.PassContext(opt_level=3, config=options):
                lowered = tilelang.lower(prim, target="ascendc", platform="M300")
            digest = sha256(lowered.kernel_source.encode()).hexdigest()
            live, rejected = None, ()

            def build():
                return tilelang.compile(
                    prim,
                    target="ascendc",
                    platform="M300",
                    pass_configs=options,
                    out_idx=jit.out_idx,
                    workspace_idx=jit.workspace_idx,
                )
        else:
            options["tl.ascend_ub_strategy"] = self.strategy
            plan = select_ub_tile(factory, choices, budget=self.budget, pass_configs=options)
            selected, live, rejected = plan.args, plan.live, plan.rejected
            digest, build = plan.source_sha256, plan.compile

        # Same factory, dimensions, public ABI and generated source are all required.
        # The only varying compiler flags here affect UB placement before codegen.
        variant = (factory, selected, digest)
        if variant not in self.compiled:
            self.compiled[variant] = (self.name, build())
        origin, kernel = self.compiled[variant]
        stats = inspect_kernel(kernel.get_kernel_source())
        if stats["source_sha256"] != digest or stats["peak"] > self.budget:
            raise RuntimeError(f"Unexpected compiled code for {factory.__name__}{selected}")
        if live is not None and not live <= stats["peak"] == stats["requested"] == plan.peak:
            raise RuntimeError(f"Unexpected UB allocation for {factory.__name__}{selected}")
        self.records.add(
            "kernel",
            policy=self.name,
            factory=factory.__name__,
            args=args,
            selected=selected,
            budget=self.budget,
            live=live,
            rejected=rejected,
            compiled_as=origin,
            **stats,
        )
        self.kernels[key] = kernel
        return kernel


def load_bert(assets):
    from transformers import BertForMaskedLM, BertTokenizerFast

    path = assets / "bert_uncased_L-2_H-128_A-2"
    model = BertForMaskedLM.from_pretrained(
        path, local_files_only=True, attn_implementation="eager"
    ).eval()
    tokenizer = BertTokenizerFast.from_pretrained(path, local_files_only=True)
    return model, tokenizer


def bert_cases(assets):
    from ub_transfer.bert import BertTiny

    model, tokenizer = load_bert(assets)
    city = "Paris is the capital of [MASK]."
    passage = "The museum is close to the river and the old railway station. "
    examples = [
        ("city", city, 32),
        ("city_padded", city, 128),
        ("verb", "The students [MASK] reading books in the library.", 32),
        ("number", "One, two, three, four, [MASK], six.", 32),
        ("subject", "The [MASK] rises in the east and sets in the west.", 32),
        ("early", "In [MASK], " + passage * 3 + "we visited Paris.", 64),
        ("late", passage * 3 + city, 64),
        ("middle", passage * 4 + city + " " + passage * 4, 128),
        ("long", passage * 15 + city, 256),
        ("full", "A " * 508 + "[MASK].", 512),
    ]
    cases = []
    for name, text, rows in examples:
        ids = tokenizer.encode(text)
        assert ids.count(tokenizer.mask_token_id) == 1
        position = ids.index(tokenizer.mask_token_id)
        inputs = BertTiny.prepare(ids, position, rows)
        ref = model(torch.tensor([ids])).logits[0, position].clone()
        details = dict(tokens=len(ids), rows=rows, position=position)
        cases.append(Case(name, inputs, ref, details))

    def build(kernel):
        return BertTiny(model, kernel, [case.details["rows"] for case in cases])

    return cases, build, tokenizer.convert_ids_to_tokens


def load_resnet(assets):
    from safetensors.torch import load_file
    from torchvision.models import resnet18, ResNet18_Weights

    model = resnet18().eval()
    model.load_state_dict(load_file(assets / "resnet18.tv_in1k/model.safetensors"), strict=True)
    weights = ResNet18_Weights.IMAGENET1K_V1
    return model, weights


def resnet_cases(assets, max_bn_rows):
    from PIL import Image
    from ub_transfer.resnet import ResNet18

    model, weights = load_resnet(assets)
    preprocess = weights.transforms()
    cases = []
    for name in ("dog1", "dog2", "astronaut"):
        with Image.open(assets / f"samples/{name}.jpg") as original:
            x = preprocess(original.convert("RGB"))
        for case, image in ((name, x), (name + "_flip", x.flip(2))):
            ref = model(image.unsqueeze(0))[0]
            cases.append(Case(case, (ResNet18.prepare(image),), ref, dict(image=name)))

    def build(kernel):
        # Keep fixed-shape controls at eight rows when testing larger tiles.
        return ResNet18(model, kernel, max_bn_rows=max_bn_rows if "@" in kernel.name else 8)

    def label(indices):
        return [weights.meta["categories"][i] for i in indices]

    return cases, build, label


def evaluate(records, policy, case, output, label, baseline, *, verbose=True):
    reference = case.expected
    values = output.cpu()
    if values.shape != reference.shape or not torch.isfinite(values).all():
        raise ArithmeticError(f"Invalid output for {policy}/{case.name}")
    if case.name in baseline and not torch.equal(
        baseline[case.name].view(torch.int32), values.view(torch.int32)
    ):
        error = (baseline[case.name] - values).abs().max().item()
        raise ArithmeticError(f"Device logits changed on {policy}/{case.name} by {error}")
    baseline.setdefault(case.name, values)
    error = (values - reference).abs()
    top_scores, top_idx = values.topk(5)
    cpu_scores, cpu_idx = reference.topk(5)
    top, expected = top_idx.tolist(), cpu_idx.tolist()
    cosine = F.cosine_similarity(values, reference, dim=0).item()
    records.add(
        "accuracy",
        policy=policy,
        case=case.name,
        size=values.numel(),
        cpu=expected,
        npu=top,
        top1=top[0] == expected[0],
        cpu_margin=(cpu_scores[0] - cpu_scores[1]).item(),
        npu_margin=(top_scores[0] - top_scores[1]).item(),
        top5_overlap=len(set(expected) & set(top)),
        npu_names=label(top),
        cpu_names=label(expected),
        max_error=error.max().item(),
        mean_error=error.mean().item(),
        cosine=cosine,
        sha256=sha256(values.numpy().tobytes()).hexdigest(),
        **case.details,
    )
    if verbose:
        print(policy, case.name, label(top[:1]), label(expected[:1]), cosine, error.max().item())
    if cosine < 0.999:
        raise ArithmeticError(f"Unexpectedly low cosine for {policy}/{case.name}")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("bert", "resnet"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--assets", type=Path, default=ASSETS)
    parser.add_argument("--policies", nargs="+", default=list(STRATEGIES))
    parser.add_argument(
        "--max-bn-rows",
        type=int,
        default=8,
        choices=(8, 16, 32),
        help="Maximum ResNet BN tile for explicit budgets (policy@bytes)",
    )
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--seed", type=int, default=310)
    args = parser.parse_args()
    if len(set(args.policies)) != len(args.policies) or min(args.repeats, args.warmups) < 0:
        parser.error("Policies must be unique and counts nonnegative")
    records = Records(args.output)
    records.add(
        "run",
        model=args.model,
        policies=args.policies,
        repeats=args.repeats,
        max_bn_rows=args.max_bn_rows,
        warmups=args.warmups,
        seed=args.seed,
        **board(),
    )
    if args.model == "bert":
        cases, build, label = bert_cases(args.assets)
    else:
        cases, build, label = resnet_cases(args.assets, args.max_bn_rows)
    compiled, models, baseline = {}, {}, {}
    for policy in args.policies:
        models[policy] = build(Program(records, policy, compiled))
        for case in cases:
            evaluate(records, policy, case, models[policy](*case.inputs), label, baseline)
    rng = random.Random(args.seed)
    for repeat in range(-args.warmups, args.repeats):
        indices = list(range(len(cases)))
        rng.shuffle(indices)
        for i in indices:
            case = cases[i]
            order = args.policies.copy()
            rng.shuffle(order)
            for policy in order:
                torch.npu.synchronize()
                start = perf_counter_ns()
                logits = models[policy](*case.inputs)
                torch.npu.synchronize()
                ms = (perf_counter_ns() - start) * 1e-6
                if not torch.equal(logits.cpu(), baseline[case.name]):
                    raise ArithmeticError(f"Unstable output for {policy}/{case.name}/{repeat}")
                records.add(
                    "warmup" if repeat < 0 else "request",
                    case=case.name,
                    policy=policy,
                    repeat=repeat + 1,
                    ms=ms,
                )
    records.add("end", **board())


if __name__ == "__main__":
    main()
