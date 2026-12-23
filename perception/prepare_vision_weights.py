"""Download pinned ImageNet initialization and verify candidate loading paths."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from perception.train_vision import environment, write_json
from perception.vision_models import CANDIDATES, build_model


def prepare(cache_dir="models/perception/pretrained", models=CANDIDATES):
    cache = Path(cache_dir)
    torch.set_num_threads(2)
    checks, paths = [], []
    for name in models:
        model = build_model(name, pretrained=True, cache_dir=cache).eval()
        with torch.no_grad():
            output = model(torch.zeros(2, 3, 64, 64))
        check = {"model": name, "initialization": model.metadata,
                 "output_shapes": {key: list(value.shape) if value is not None else None for key, value in output.items()}}
        checks.append(check)
        print(json.dumps(check), flush=True)
        source = model.metadata["initialization_source"]
        if "url" in source:
            paths.append(cache / Path(source["url"]).name)
        else:
            from huggingface_hub import try_to_load_from_cache

            for filename in ("config.json", source.get("file", "model.safetensors")):
                path = try_to_load_from_cache(source["repo"], filename, revision=source["revision"], cache_dir=cache)
                if not isinstance(path, str):
                    raise RuntimeError(f"Pinned source was not cached: {source['repo']}/{filename}")
                paths.append(Path(path))
    files, seen = [], set()
    for path in paths:
        actual = path.resolve()
        if actual in seen:
            continue
        seen.add(actual)
        digest = hashlib.sha256()
        with path.open("rb") as file:
            for block in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(block)
        files.append({"path": path.relative_to(cache).as_posix(), "bytes": path.stat().st_size,
                      "sha256": digest.hexdigest()})
    report = {"environment": environment(), "checks": checks, "cached_files": files,
              "training_started": False, "note": "Recorded hashes; HF sources pinned by revision, torchvision hash checked by prefix"}
    cache.mkdir(parents=True, exist_ok=True)
    write_json(cache / "verification.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", default="models/perception/pretrained")
    parser.add_argument("--models", nargs="+", choices=CANDIDATES, default=CANDIDATES)
    args = parser.parse_args()
    prepare(args.cache_dir, args.models)


if __name__ == "__main__":
    main()
