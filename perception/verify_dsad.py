"""Audit published DSAD manifests/assets and load real batches without training."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import platform

import numpy as np

from perception.dsad_data import DSADROIDataset, LABELS, SURGERY_SPLITS, audit_records, safe_path
from perception.dsad_source import EXPECTED_ROWS, sha256_file
from perception.prepare_dsad import _atomic_text


def verify(root=Path("data/dsad"), *, require_official_counts=True, hash_assets=True, torch_batch=False):
    root = Path(root)
    records = []
    for split in SURGERY_SPLITS:
        with (root / "prepared" / f"{split}.jsonl").open(encoding="utf-8") as file:
            records.extend(json.loads(line) for line in file if line.strip())
    summary = json.loads((root / "prepared/summary.json").read_text(encoding="utf-8"))
    if summary.get("status") != "ready":
        raise ValueError("Prepared dataset is not ready")
    audit = audit_records(records)
    if summary["rows"] != audit["rows"] or summary["class_counts"] != audit["class_counts"]:
        raise ValueError("Published manifests disagree with their preparation summary")
    if require_official_counts and summary["source_rows"] != EXPECTED_ROWS:
        raise ValueError("This is not the full official single_organ source")
    assets = {}
    for row in records:
        for kind in ("image", "mask"):
            path = safe_path(root, row[f"{kind}_path"])
            if not path.is_file():
                raise FileNotFoundError(path)
            assets[path] = row[f"{kind}_sha256"]
    if hash_assets:
        for index, (path, expected) in enumerate(assets.items(), 1):
            if sha256_file(path) != expected:
                raise ValueError(f"Materialized asset SHA-256 mismatch: {path}")
            if index % 2000 == 0:
                print(f"Verified {index}/{len(assets)} materialized assets", flush=True)
    samples = []
    for split in SURGERY_SPLITS:
        data = DSADROIDataset(root, split, image_size=512)
        for label in LABELS:
            index = next(i for i, row in enumerate(data.records) if row["label"] == label)
            sample = data[index]
            if sample["image"].shape != (3, 512, 512) or sample["mask"].shape != (1, 512, 512):
                raise ValueError("Prepared loader returned wrong shapes")
            if sample["image"].dtype != np.float32 or not np.isfinite(sample["image"]).all():
                raise ValueError("Prepared loader returned invalid image values")
            if not np.all((sample["mask"] == 0) | (sample["mask"] == 1)) or not sample["mask"].any():
                raise ValueError("Prepared loader returned an invalid target mask")
            samples.append({"split": split, "label": label, "sample_id": sample["sample_id"]})
    runtime = {"python": platform.python_version(), "numpy": np.__version__}
    for package in ("Pillow", "pyarrow"):
        try:
            runtime[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            runtime[package] = None
    batch_shapes = None
    if torch_batch:
        import torch
        data = DSADROIDataset(root, "train", image_size=512)
        batch = next(iter(torch.utils.data.DataLoader(data, batch_size=4, num_workers=0)))
        batch_shapes = {key: list(batch[key].shape) for key in ("image", "mask", "label")}
        runtime["torch"] = str(torch.__version__)
    report = {"status": "verified", "rows": audit["rows"], "class_counts": audit["class_counts"],
              "full_official_source": summary["source_rows"] == EXPECTED_ROWS,
              "observed_surgery_ids": audit["observed_surgery_ids"],
              "surgery_overlap": audit["surgery_overlap"],
              "cross_split_exact_image_duplicates": audit["cross_split_exact_image_duplicates"],
              "unique_materialized_assets": len(assets), "asset_hashes_checked": len(assets) if hash_assets else 0,
              "loader_samples_checked": len(samples), "loader_samples": samples,
              "torch_batch_shapes": batch_shapes, "runtime": runtime, "training_started": False}
    _atomic_text(root / "prepared/verification.json", json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("data/dsad"))
    parser.add_argument("--skip-asset-hashes", action="store_true")
    parser.add_argument("--torch-batch", action="store_true")
    args = parser.parse_args()
    report = verify(args.root, hash_assets=not args.skip_asset_hashes, torch_batch=args.torch_batch)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
