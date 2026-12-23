"""Train the original SegFormer ROI recipe at B1/B2 and compare with the saved B0."""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import gc
import json
from pathlib import Path

import torch

from perception.train_vision import (
    benchmark, environment, load_config, run_training, setup_runtime, write_json,
)
from perception.vision_cache import sha256
from perception.vision_models import build_model


ORIGINAL = Path("results/perception_vision/full_seed0_20261120/segformer_b0_joint_seed0")
RESULTS = Path("results/perception_vision/segformer_sizes_seed0")
WEIGHTS = Path("models/perception/segformer_scale_pretrained")
CACHE = Path("data/dsad/vision_cache/512_full_frame_roi")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compare(original, out, weights, cache):
    baseline = load_config(original / "config.yaml")
    baseline_metadata = read_json(original / "metadata.json")
    fingerprints = dict(baseline_metadata["manifest_sha256"])
    for split in ("train", "validation"):
        original_cache = Path(baseline.data_cache) / split / "cache.json"
        current_cache = cache / split / "cache.json"
        if (sha256(original_cache) != fingerprints[f"{split}_cache"]
                or sha256(Path(baseline.root) / "prepared" / f"{split}.jsonl") != fingerprints[split]):
            raise ValueError(f"Original DSAD manifest or cache metadata changed: {split}")
        for filename, entry in read_json(original_cache)["files"].items():
            if sha256(current_cache.parent / filename) != entry["sha256"]:
                raise ValueError(f"Training cache data differs from original: {split}/{filename}")
        fingerprints[f"{split}_cache"] = sha256(current_cache)
    configs = [
        baseline,
        *(replace(baseline, model=model, out=str(out / model), cache_dir=str(weights),
                  data_cache=str(cache))
          for model in ("segformer_b1", "segformer_b2")),
    ]
    directories = [original, *(Path(config.out) for config in configs[1:])]
    out.mkdir(parents=True, exist_ok=True)
    runtime = environment()
    for key in ("torch", "torchvision", "transformers", "timm", "numpy", "Pillow",
                "gpu", "cuda_runtime"):
        if runtime[key] != baseline_metadata["environment"][key]:
            raise ValueError(f"Baseline and current environment differ for {key}")
    for config, directory in zip(configs[1:], directories[1:]):
        summary_path = directory / "summary.json"
        if summary_path.is_file() and read_json(summary_path)["eligible_for_comparison"]:
            continue
        resume = directory / "last.pt"
        print(f"Training {config.model} ({'resume' if resume.exists() else 'new run'})", flush=True)
        run_training(config, resume=resume if resume.exists() else None)
        gc.collect()
        torch.cuda.empty_cache()

    rows = []
    for config, directory in zip(configs, directories):
        summary = read_json(directory / "summary.json")
        metadata = read_json(directory / "metadata.json")
        expected_data = baseline_metadata["manifest_sha256"] if config == baseline else fingerprints
        if (not summary["eligible_for_comparison"]
                or metadata["manifest_sha256"] != expected_data
                or load_config(directory / "config.yaml") != config):
            raise ValueError(f"Run does not match the original DSAD protocol: {directory}")
        device = setup_runtime(config)
        saved = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
        if (saved["epoch"] != summary["best_epoch"]
                or saved["history"][-1]["validation"] != summary["best_validation"]):
            raise ValueError(f"Best checkpoint and metrics disagree: {directory}")
        model = build_model(config.model, task=config.task, dropout=config.dropout)
        model.load_state_dict(saved["model_state"], strict=True)
        del saved
        model.to(device)
        timing = benchmark(model, config.image_size, device, warmup=10, iterations=50)
        metrics = summary["best_validation"]
        rows.append({
            "model": config.model,
            "best_epoch": summary["best_epoch"],
            "epochs_completed": summary["epochs_completed"],
            "mask_dice_macro_class": metrics["dice_macro_class"],
            "classification_macro_f1": metrics["macro_f1"],
            "parameter_count": summary["parameter_count"],
            "forward_median_ms": timing["median_ms"],
        })
        del model
        torch.cuda.empty_cache()
    with (out / "comparison.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(out / "comparison.json", {
        "split": "DSAD validation", "roi_gt_assisted": True, "test_accessed": False,
        "original": str(original), "baseline_manifest_sha256": baseline_metadata["manifest_sha256"],
        "new_run_manifest_sha256": fingerprints,
        "runtime": runtime, "benchmark": {k: v for k, v in timing.items() if k != "median_ms"},
        "rows": rows,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=ORIGINAL)
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--cache", type=Path, default=CACHE)
    args = parser.parse_args()
    compare(args.original, args.out, args.weights, args.cache)
