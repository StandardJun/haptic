"""Materialize DSAD images/masks, GT-assisted ROIs, and fixed surgery manifests.

Run after perception.dsad_source finishes. Optional pyarrow is imported lazily;
the simulation-only install remains independent of the data preparation extras.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
from pathlib import Path
import time
import threading

import numpy as np
from PIL import Image

from perception.dsad_data import (DSADROIDataset, LABELS, SOURCE_ORGANS, SURGERY_SPLITS,
                                  audit_records, decode_target_mask, expand_roi, official_split, surgery_id, target_bbox, target_label)
from perception.dsad_source import EXPECTED_ROWS, REVISION, SPLITS, sha256_file

_ASSET_LOCK = threading.Lock()


def _atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _asset(root, content, kind, extension, written):
    digest = hashlib.sha256(content).hexdigest()
    relative = Path("raw") / kind / digest[:2] / f"{digest}{extension}"
    path = root / relative
    key = (kind, digest, extension)
    with _ASSET_LOCK:
        if key not in written:
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                if sha256_file(path) != digest:
                    raise ValueError(f"Existing materialized asset is corrupt: {path}")
            else:
                tmp = path.with_suffix(path.suffix + ".partial")
                tmp.write_bytes(content)
                tmp.replace(path)
            written.add(key)
    return relative.as_posix(), digest


def iter_parquet_rows(path, batch_size=8):
    try:
        import pyarrow.parquet as pq
    except ImportError as error:
        raise RuntimeError("Install requirements/perception-data.txt in the data environment first") from error
    parquet = pq.ParquetFile(path, memory_map=True, pre_buffer=False, page_checksum_verification=True)
    needed = {"surgery_id", "frame_id", "organ", "image", "mask"}
    if not needed.issubset(parquet.schema_arrow.names):
        raise ValueError("Source parquet is missing required DSAD columns")
    columns = ["surgery_id", "frame_id", "organ", "image", "mask"] + [name for name in SOURCE_ORGANS if name in parquet.schema_arrow.names]
    index = 0
    for batch in parquet.iter_batches(batch_size=batch_size, columns=columns):
        for row in batch.to_pylist():
            yield index, row
            index += 1


def materialize_row(root, split, index, source, margin, written):
    sid = surgery_id(source["surgery_id"])
    if official_split(sid) != split:
        raise ValueError(f"Official source assigned surgery {sid} to wrong split {split}")
    organ, frame = source["organ"], str(source["frame_id"])
    if not frame or any(char in frame for char in "/\\\x00"):
        raise ValueError("Invalid frame_id")
    label = target_label(organ)
    sample_id = f"{sid}/{organ}/{frame}"
    image_bytes, mask_bytes = source["image"].get("bytes"), source["mask"].get("bytes")
    if not isinstance(image_bytes, bytes) or not isinstance(mask_bytes, bytes):
        raise ValueError(f"Source contains image paths instead of embedded bytes: {sample_id}")
    with Image.open(BytesIO(image_bytes)) as original:
        image = original.convert("RGB")
        width, height = image.size
        extension = {"PNG": ".png", "JPEG": ".jpg"}.get(original.format)
    if extension is None:
        raise ValueError("Unexpected image encoding")
    pixel_digest = hashlib.sha256(f"RGB:{width}x{height}:".encode() + np.asarray(image).tobytes()).hexdigest()
    with Image.open(BytesIO(mask_bytes)) as original:
        if original.format != "PNG":
            raise ValueError(f"Unexpected target mask encoding: {sample_id}")
        if original.size != (width, height):
            raise ValueError(f"Image and mask size mismatch: {sample_id}")
        mask, mask_info = decode_target_mask(original)
    box = target_bbox(mask)
    if box is None:
        return None, {"sample_id": sample_id, "split": split, "source_row": index, "reason": "empty_target_mask"}
    image_path, image_digest = _asset(root, image_bytes, "images", extension, written)
    mask_path, mask_digest = _asset(root, mask_bytes, "masks", ".png", written)
    return {
        "sample_id": sample_id, "split": split, "surgery_id": sid, "frame_id": frame,
        "organ": organ, "label": label, "label_id": LABELS.index(label),
        "image_path": image_path, "mask_path": mask_path, "width": width, "height": height,
        "target_bbox_xyxy": list(box), "roi_xyxy": list(expand_roi(box, width, height, margin)),
        "roi_origin": "ground_truth_target_bbox_with_context", "roi_gt_assisted": True,
        "mask_foreground_pixels": int(mask.sum()), "mask_fraction": float(mask.mean()),
        **mask_info,
        "image_sha256": image_digest, "image_pixel_sha256": pixel_digest, "mask_sha256": mask_digest,
        "frame_group_id": f"{sid}/{pixel_digest}",
        "visible_structures": [name for name in SOURCE_ORGANS if source.get(name) is True],
        "source_parquet": f"single_organ/{split}.parquet", "source_row": index,
    }, None


def _materialized_rows(root, split, source, margin, written, batch_size, workers):
    """Bound the queue by batch_size so encoded images never fill RAM."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = []
        for index, row in iter_parquet_rows(source, batch_size):
            pending.append(pool.submit(materialize_row, root, split, index, row, margin, written))
            if len(pending) >= batch_size:
                for future in pending:
                    yield future.result()
                pending.clear()
        for future in pending:
            yield future.result()


def _preview(root, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = DSADROIDataset(root, "train", image_size=384)
    chosen = {label: next(i for i, row in enumerate(data.records) if row["label"] == label) for label in LABELS}
    fig, axes = plt.subplots(2, 4, figsize=(13, 7), layout="constrained")
    for col, label in enumerate(LABELS):
        sample = data[chosen[label]]
        axes[0, col].imshow(sample["image"].transpose(1, 2, 0))
        axes[0, col].contour(sample["mask"][0], levels=[0.5], colors="lime", linewidths=0.8)
        axes[0, col].set_title(f"{label} / {sample['organ']}\nsurgery {sample['surgery_id']}", fontsize=10)
        axes[1, col].imshow(sample["mask"][0], cmap="gray", vmin=0, vmax=1)
        for ax in axes[:, col]:
            ax.set_xlabel("ROI u [px]")
            ax.set_ylabel("ROI v [px]")
    fig.suptitle("DSAD TRAINING samples only: GT-assisted target ROIs; original RGB is not masked", fontsize=11)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _card(summary):
    lines = ["# DSAD preparation and fixed surgery splits", "",
             "Source: official nct-tso/dsad single_organ mirror; CC BY 4.0.",
             f"Revision: {summary['source_revision']}",
             "Original dataset DOI: 10.6084/m9.figshare.21702600; paper DOI: 10.1038/s41597-022-01719-2.", "",
             "## Task definition", "",
             "Target-ROI classification (liver/spleen/pancreas/other) and binary segmentation of the designated target.",
             "Other comprises the remaining eight annotated structures, not an open-set detector.",
             "ROIs use the annotated target bbox plus context. This is GT-assisted target localization.",
             "ROI benchmark scores must not be reported as automatic full-frame localization scores.",
             "Original full-frame images and target masks are preserved for future full-frame evaluation.",
             "Single-organ masks annotate one target; they are not complete multi-organ semantic labels.", "",
             "## Counts", "", "| split | samples | surgeries | liver | spleen | pancreas | other |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for split in SPLITS:
        counts = summary["class_counts"][split]
        lines.append(f"| {split} | {sum(counts.values())} | {len(summary['observed_surgery_ids'][split])} | "
                     + " | ".join(str(counts[label]) for label in LABELS) + " |")
    lines += ["", "## Audit", "", f"Excluded rows: {summary['excluded_rows']} (see excluded.jsonl).",
              f"Unique decoded images: {summary['unique_decoded_images']}.",
              f"Masks with intermediate grayscale values: {summary['masks_with_intermediate_pixels']}; intermediate pixels: {summary['intermediate_mask_pixels']}.",
              "Palette/transparency is decoded explicitly; 8-bit masks use fixed >=128 binarization, and 0/1 masks retain foreground value 1. Original PNG bytes are preserved.",
              "Surgery overlap: 0. Cross-split identical decoded images: 0. Duplicate sample IDs: 0.",
              "Surgery IDs follow the published official split; separate patient IDs are not supplied here.",
              "No random frame split, augmentation, resampling, model training or test-based tuning was performed.",
              "All class and source-structure counts are retained in summary.json.", "",
              "## Source credit", "",
              "Carstens et al. (2023), The Dresden Surgical Anatomy Dataset for Abdominal Organ Segmentation in Surgical Data Science, Scientific Data 10, 3.",
              "License: https://creativecommons.org/licenses/by/4.0/", ""]
    return "\n".join(lines)


def prepare(root=Path("data/dsad"), *, margin=0.25, batch_size=8, require_official_counts=True, preview=True, wait_source_seconds=0, workers=4):
    if not np.isfinite(margin) or margin < 0 or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("Need a nonnegative finite margin and positive integer batch_size")
    if not isinstance(workers, int) or not 1 <= workers <= 16:
        raise ValueError("workers must be an integer in [1,16]")
    root = Path(root)
    lock = json.loads((root / "source/source.lock.json").read_text(encoding="utf-8"))
    if require_official_counts and lock["revision"] != REVISION:
        raise ValueError("Review changed source revisions before using the official count protocol")
    records, excluded, written = [], [], set()
    raw_counts = {}
    start = time.monotonic()
    prepared = root / "prepared"
    prepared.mkdir(parents=True, exist_ok=True)
    # A final .parquet name is published only after the downloader checks SHA-256.
    # Optionally process already-ready splits while the remaining download runs.
    order = sorted(SPLITS, key=lambda split: not (root / "source/single_organ" / f"{split}.parquet").exists())
    for split in order:
        source = root / "source/single_organ" / f"{split}.parquet"
        deadline = time.monotonic() + max(0, wait_source_seconds)
        while not source.exists() and time.monotonic() < deadline:
            print(f"Waiting for verified source: {split}", flush=True)
            time.sleep(min(10, max(0, deadline - time.monotonic())))
        entry = next(item for item in lock["files"] if item["path"] == f"single_organ/{split}.parquet")
        if source.stat().st_size != entry["bytes"] or sha256_file(source) != entry["sha256"]:
            raise ValueError(f"Source integrity check failed: {source}")
        count = 0
        for record, rejection in _materialized_rows(root, split, source, margin, written, batch_size, workers):
            count += 1
            if record is not None:
                records.append(record)
            else:
                excluded.append(rejection)
            if count % 100 == 0:
                print(f"{split}: {count} rows decoded; {len(records)} valid total", flush=True)
                _atomic_text(prepared / "progress.json", json.dumps({"status": "preparing", "split": split, "source_rows_in_split": count, "valid_rows": len(records)}))
        raw_counts[split] = count
        if require_official_counts and count != EXPECTED_ROWS[split]:
            raise ValueError(f"Source row count differs from the pinned official dataset: {split}={count}")
    audit = audit_records(records)
    summary = {**audit, "status": "ready", "source_revision": lock["revision"],
               "source_rows": raw_counts, "excluded_rows": len(excluded), "roi_margin_per_side": margin,
               "masks_with_intermediate_pixels": sum(row["mask_intermediate_pixels"] > 0 for row in records),
               "intermediate_mask_pixels": sum(row["mask_intermediate_pixels"] for row in records),
               "roi_gt_assisted": True, "label_order": LABELS, "elapsed_seconds": round(time.monotonic() - start, 2)}
    for split in SPLITS:
        _atomic_text(prepared / f"{split}.jsonl", "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records if row["split"] == split))
    _atomic_text(prepared / "excluded.jsonl", "".join(json.dumps(row) + "\n" for row in excluded))
    _atomic_text(prepared / "splits.json", json.dumps({"surgery_ids": SURGERY_SPLITS, "label_order": LABELS,
                 "source_revision": lock["revision"], "random_frame_split": False}, indent=2))
    _atomic_text(prepared / "config.json", json.dumps({"seed": 0, "source_revision": lock["revision"],
                 "roi_margin_per_side": margin, "mask_uint8_threshold": 128,
                 "workers": workers, "augmentation": False, "training_started": False}, indent=2))
    _atomic_text(prepared / "summary.json", json.dumps(summary, indent=2))
    _atomic_text(prepared / "dataset_card.md", _card(summary))
    if preview:
        _preview(root, prepared / "preview.png")
    _atomic_text(prepared / "progress.json", json.dumps({"status": "ready", "valid_rows": len(records)}))
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("data/dsad"))
    parser.add_argument("--margin", type=float, default=0.25)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--wait-source-seconds", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    prepare(args.root, margin=args.margin, batch_size=args.batch_size, wait_source_seconds=args.wait_source_seconds, workers=args.workers)


if __name__ == "__main__":
    main()
