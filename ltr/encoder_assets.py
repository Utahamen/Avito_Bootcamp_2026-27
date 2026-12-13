"""Fetch only public pinned encoder files. No project data enters HTTP requests."""

import os
import subprocess
from pathlib import Path

import yaml

from .runtime import digest

ROOT = Path("artifacts/encoder-assets")
CONFIG = Path("configs/features-01/encoders.yaml")


def assets(name, fetch=False):
    spec = yaml.safe_load(CONFIG.read_text())[name]
    root = Path(os.environ.get("LTR_ENCODER_ASSETS", ROOT)) / spec["revision"]
    root.mkdir(exist_ok=True, parents=True)
    for filename in ("onnx/model.onnx", "tokenizer.json"):
        path = root / Path(filename).name
        if not path.exists() and fetch:
            temp = path.with_suffix(".partial")
            url = f"https://huggingface.co/{spec['model']}/resolve/{spec['revision']}/{filename}"
            subprocess.run(["curl.exe", "-fsSL", "--retry", "3", "-o", str(temp), url], check=True)
            if filename.startswith("onnx") and digest(temp) != spec["sha256"]:
                raise ValueError("Encoder checksum mismatch")
            temp.replace(path)
        if not path.is_file():
            raise FileNotFoundError(path)
    if digest(root / "model.onnx") != spec["sha256"]:
        raise ValueError("Encoder checksum mismatch")
    if digest(root / "tokenizer.json") != spec["tokenizer_sha256"]:
        raise ValueError("Pinned tokenizer checksum mismatch")
    return root, spec


if __name__ == "__main__":
    for name in yaml.safe_load(CONFIG.read_text()):
        print(assets(name, fetch=True), flush=True)
