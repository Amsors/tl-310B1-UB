"""Stream labeled validation inputs, comparing the complete logits across UB policies."""

import argparse
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from itertools import islice
import json
from pathlib import Path
import tarfile
from time import perf_counter

import torch

from bench_transfer import ASSETS, Case, Program, evaluate, load_bert, load_resnet
from common import Records, board


def masked_paragraphs(assets, model, tokenizer):
    """Mask one alphabetic whole word represented by a single WordPiece per context."""
    from ub_transfer.bert import BertTiny

    # Keep the official CPU reference intact. Change just the activation
    # formula in a second FP32 reference to isolate the tanh approximation.
    if model.config.hidden_act != "gelu":
        raise ValueError("Expected the original BERT GELU")
    approx = deepcopy(model)
    for layer in approx.bert.encoder.layer:
        layer.intermediate.intermediate_act_fn = torch.nn.GELU(approximate="tanh")
    approx.cls.predictions.transform.transform_act_fn = torch.nn.GELU(approximate="tanh")
    paragraphs = json.loads((assets / "dev-v1.1.json").read_text())["data"]
    for article_id, article in enumerate(paragraphs):
        for index, paragraph in enumerate(article["paragraphs"]):
            name = f"{article_id}/{index}"
            ids = tokenizer.encode(paragraph["context"], truncation=True, max_length=512)
            words = tokenizer.convert_ids_to_tokens(ids)
            eligible = [
                i
                for i, word in enumerate(words[1:-1], 1)
                if word.isalpha() and not words[i + 1].startswith("##")
            ]
            if not eligible:
                raise ValueError(f"No eligible word in paragraph {name}")
            digest = sha256(f"310/{name}".encode()).digest()
            position = eligible[int.from_bytes(digest[:8], "big") % len(eligible)]
            target = ids[position]
            ids[position] = tokenizer.mask_token_id
            rows = next(k for k in (32, 64, 128, 256, 512) if k >= len(ids))
            # Both encoders run the full sequence. Only the MLM head is restricted.
            tokens = torch.tensor([ids])
            ref = model.cls(model.bert(tokens).last_hidden_state[0, position])
            alternate = approx.cls(approx.bert(tokens).last_hidden_state[0, position])
            yield Case(
                name,
                BertTiny.prepare(ids, position, rows),
                ref,
                dict(
                    target=target,
                    tokens=len(ids),
                    rows=rows,
                    position=position,
                    tanh_top1=alternate.argmax().item(),
                    tanh_error=(ref - alternate).abs().max().item(),
                ),
            )


def validation_images(assets, model, preprocess):
    from PIL import Image
    from ub_transfer.resnet import ResNet18

    data = json.loads((assets / "imagenet_class_index.json").read_text())
    labels = {wnid: int(i) for i, (wnid, _) in data.items()}
    # Read only regular JPEG entries directly. No archive paths are extracted.
    with tarfile.open(assets / "imagenette2-160.tgz", "r|gz") as archive:
        for item in archive:
            parts = item.name.split("/")
            if (
                not item.isfile()
                or len(parts) != 4
                or parts[:2] != ["imagenette2-160", "val"]
                or parts[-1].startswith(".")
                or not parts[-1].endswith(".JPEG")
            ):
                continue
            with archive.extractfile(item) as handle, Image.open(BytesIO(handle.read())) as image:
                x = preprocess(image.convert("RGB"))
            ref = model(x.unsqueeze(0))[0]
            yield Case(
                "/".join(parts[-2:]), (ResNet18.prepare(x),), ref, dict(target=labels[parts[-2]])
            )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("bert", "resnet"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--assets", type=Path, default=ASSETS)
    parser.add_argument("--policies", nargs="+")
    parser.add_argument("--max-bn-rows", type=int, default=8, choices=(1, 2, 4, 8, 16, 32))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.model == "bert":
        from ub_transfer.bert import BertTiny

        model, tokenizer = load_bert(args.assets)
        cases = masked_paragraphs(args.assets, model, tokenizer)
        size, budget = 2067, 5120
        label = tokenizer.convert_ids_to_tokens

        def build(kernel):
            return BertTiny(model, kernel, [32, 64, 128, 256, 512])
    else:
        from ub_transfer.resnet import ResNet18

        model, weights = load_resnet(args.assets)
        cases = validation_images(args.assets, model, weights.transforms())
        size, budget = 3925, 12288

        def label(ids):
            return [weights.meta["categories"][i] for i in ids]

        def build(kernel):
            return ResNet18(
                model, kernel, max_bn_rows=args.max_bn_rows if "@" in kernel.name else 8
            )

    policies = args.policies or ["linear", "inplace", f"inplace@{budget}"]
    if len(set(policies)) != len(policies):
        parser.error("Expected unique policies")
    records = Records(args.output)
    records.add(
        "run",
        model=args.model,
        policies=policies,
        limit=args.limit,
        max_bn_rows=args.max_bn_rows,
        **board(),
    )
    compiled = {}
    models = {p: build(Program(records, p, compiled)) for p in policies}
    start = perf_counter()
    seen = set()
    for case in islice(cases, args.limit):
        if case.name in seen:
            raise ValueError(f"Duplicate input {case.name}")
        seen.add(case.name)
        baseline = {}
        for policy, forward in models.items():
            evaluate(records, policy, case, forward(*case.inputs), label, baseline, verbose=False)
        if len(seen) % 100 == 0 or len(seen) == 1:
            print(args.model, len(seen), f"{perf_counter() - start:.1f}s", flush=True)
    expected = min(size, args.limit or size)
    if len(seen) != expected:
        raise RuntimeError(f"Expected {expected} inputs, saw {len(seen)}")
    records.add("end", cases=len(seen), seconds=perf_counter() - start, **board())


if __name__ == "__main__":
    main()
