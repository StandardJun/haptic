"""Collect completed validation runs; diagnostic runs cannot become winners."""

from __future__ import annotations

import argparse
import csv
from dataclasses import fields
import json
from pathlib import Path

import yaml

from perception.train_vision import TrainConfig, write_json

TRAINING_SOURCE_FILES = {"train_vision.py", "vision_models.py", "vision_data.py", "vision_metrics.py",
                         "vision_cache.py", "dsad_data.py", "camera.py"}


def training_source(metadata, compatibility=None):
    hashes = {key: value for key, value in metadata.get("source_sha256", {}).items() if key in TRAINING_SOURCE_FILES}
    if compatibility:
        if compatibility.get("schema_version") != 1 or not compatibility.get("reason"):
            raise ValueError("Invalid explicit source compatibility record")
        for name, entry in compatibility["files"].items():
            if name not in TRAINING_SOURCE_FILES or entry["canonical"] not in entry["accepted"]:
                raise ValueError("Invalid compatible training source entry")
            if hashes.get(name) in entry["accepted"]:
                hashes[name] = entry["canonical"]
    return hashes


def collect_runs(paths, *, source_compatibility=None):
    rows, protocol, seen = [], None, set()
    excluded_fields = {"model", "task", "out", "cache_dir", "seed"}
    recipe_fields = {field.name for field in fields(TrainConfig)} - excluded_fields
    for directory in paths:
        directory = Path(directory)
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        if not summary.get("eligible_for_comparison") or summary.get("run_kind") != "training":
            raise ValueError(f"{directory}: incomplete/diagnostic run is not eligible for comparison")
        config = yaml.safe_load((directory / "config.yaml").read_text(encoding="utf-8"))
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        current = {"recipe": {key: config[key] for key in sorted(recipe_fields)},
                   "manifest_sha256": metadata["manifest_sha256"],
                   "code_sha256": training_source(metadata, source_compatibility),
                   "runtime": {key: metadata.get("environment", {}).get(key)
                               for key in ("torch", "torchvision", "timm", "transformers", "numpy", "Pillow", "gpu", "cuda_runtime")}}
        if protocol is None:
            protocol = current
        elif current != protocol:
            raise ValueError("Runs use different datasets or common training recipes; compare them separately")
        key = summary["model"], summary["task"], summary["seed"]
        if key in seen:
            raise ValueError(f"Duplicate model/task/seed: {key}")
        seen.add(key)
        metrics = summary["best_validation"]
        rows.append({"model": summary["model"], "task": summary["task"], "seed": summary["seed"],
                     "best_epoch": summary["best_epoch"], "macro_f1": metrics["macro_f1"],
                     "balanced_accuracy": metrics["balanced_accuracy"], "accuracy": metrics["accuracy"],
                     "dice_macro_class": metrics.get("dice_macro_class"), "iou_macro_class": metrics.get("iou_macro_class"),
                     "parameters": summary["parameter_count"],
                     "forward_median_ms": summary["forward_benchmark"]["median_ms"], "run": str(directory)})
    if not rows:
        raise ValueError("Provide at least one completed training run")
    if source_compatibility:
        protocol["explicit_source_compatibility"] = source_compatibility
    return rows, protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--out", default="results/perception_vision/comparison")
    parser.add_argument("--source-compatibility", help="Explicit, audited hash allowlist for a finite-path-preserving fix")
    args = parser.parse_args()
    compatibility = json.loads(Path(args.source_compatibility).read_text(encoding="utf-8")) if args.source_compatibility else None
    rows, protocol = collect_runs(args.runs, source_compatibility=compatibility)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "validation.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(out / "protocol.json", {"protocol": protocol, "test_accessed": False,
                                        "note": "Compare classification and joint tasks separately; no automatic deployment winner"})
    print(out / "validation.csv")


if __name__ == "__main__":
    main()
