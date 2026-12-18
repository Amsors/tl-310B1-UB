"""Download pinned model weights and public evaluation inputs outside the repository."""

import argparse
from hashlib import file_digest
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

DEFAULT_ROOT = Path.home() / ".cache/tilelang-ub02"
BERT = "bert_uncased_L-2_H-128_A-2"
RESNET = "resnet18.tv_in1k"
VISION = "https://raw.githubusercontent.com/pytorch/vision/v0.21.0/gallery/assets"
HF = "https://huggingface.co"
FILES = {
    f"{BERT}/config.json": (
        f"{HF}/google/{BERT}/resolve/30b0a37ccaaa32f332884b96992754e246e48c5f/config.json",
        "508e1f01aae55d73355cbdd82609be2f43ba5a0d3428837adbe56cf8391f8b39",
    ),
    f"{BERT}/vocab.txt": (
        f"{HF}/google/{BERT}/resolve/30b0a37ccaaa32f332884b96992754e246e48c5f/vocab.txt",
        "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
    ),
    f"{BERT}/model.safetensors": (
        f"{HF}/google/{BERT}/resolve/30b0a37ccaaa32f332884b96992754e246e48c5f/model.safetensors",
        "7fb69ad9f6866d8983183c930e33828f326470bf6ad8bbb2ad4ed957a92e9414",
    ),
    f"{RESNET}/config.json": (
        f"{HF}/timm/{RESNET}/resolve/bbd144b3e5565108aad885f145491d11bc6ce807/config.json",
        "98e8e96252378bde6af8489d77afc329340f119f96d942667ed01a3cfab9f396",
    ),
    f"{RESNET}/model.safetensors": (
        f"{HF}/timm/{RESNET}/resolve/bbd144b3e5565108aad885f145491d11bc6ce807/model.safetensors",
        "694f673df6520a3158624e8a89af086f59923ee4cd7436fe5bc3bc71d295ad81",
    ),
    "samples/dog1.jpg": (
        f"{VISION}/dog1.jpg",
        "828986ba0cdd909e3f6029d357938efba67d236350f724224b2e45cf0af0841f",
    ),
    "samples/dog2.jpg": (
        f"{VISION}/dog2.jpg",
        "91c383f13fe7baf1c5306def5f50cc5bb0241e64065c081ad57671d33c503891",
    ),
    "samples/astronaut.jpg": (
        f"{VISION}/astronaut.jpg",
        "874dba0332a5a9a6a9268e732745f57c7ba21bc733867463daaae4a766f0a03f",
    ),
}
VALIDATION = {
    "imagenette2-160.tgz": (
        "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz",
        "64d0c4859f35a461889e0147755a999a48b49bf38a7e0f9bd27003f10db02fe5",
    ),
    "imagenet_class_index.json": (
        f"{VISION}/imagenet_class_index.json",
        "b090d218c425be1c056c8cb9dae307b70e349714712013b5b11265bd2cb9d80a",
    ),
    "dev-v1.1.json": (
        "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json",
        "95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9",
    ),
}


def verify(path, expected):
    with path.open("rb") as handle:
        digest = file_digest(handle, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"Unexpected SHA256 for {path} ({digest})")


def fetch(root, validation, offline):
    for name, (url, digest) in (FILES | (VALIDATION if validation else {})).items():
        path = root / name
        if not path.exists() and not offline:
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
                partial = Path(handle.name)
            try:
                subprocess.run(
                    [
                        "curl",
                        "--fail",
                        "--location",
                        "--silent",
                        "--show-error",
                        "--max-time",
                        "600",
                        "--retry",
                        "3",
                        "--retry-all-errors",
                        "--output",
                        str(partial),
                        url,
                    ],
                    check=True,
                )
                verify(partial, digest)
                partial.replace(path)
            finally:
                partial.unlink(missing_ok=True)
        verify(path, digest)
        print(digest, name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--validation", action="store_true", help="Include the full validation sets"
    )
    parser.add_argument("--offline", action="store_true", help="Verify existing files only")
    args = parser.parse_args()
    fetch(args.assets, args.validation, args.offline)
