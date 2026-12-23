"""DSAD fixed surgery splits, ROI preparation, and a NumPy/Pillow dataset.

ROI coordinates derived from annotations are explicitly GT-assisted. They are
appropriate for target-ROI classification/segmentation, not evidence of automatic
organ localization in a full image. Pixel masks are never multiplied into RGB.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from perception.camera import MaskTransform

LABELS = ("liver", "spleen", "pancreas", "other")
SOURCE_ORGANS = ("abdominal_wall", "colon", "inferior_mesenteric_artery", "intestinal_veins",
                 "liver", "pancreas", "small_intestine", "spleen", "stomach", "ureter", "vesicular_glands")
SURGERY_SPLITS = {
    "train": (1, 4, 5, 6, 8, 9, 10, 12, 15, 16, 17, 19, 22, 23, 24, 25, 27, 28, 29, 30, 31),
    "validation": (3, 21, 26),
    "test": (2, 7, 11, 13, 14, 18, 20, 32),
}


def surgery_id(value):
    text = str(value).strip()
    if not text.isdecimal() or not 1 <= int(text) <= 32:
        raise ValueError(f"Invalid surgery_id: {value!r}")
    return f"{int(text):02d}"


def official_split(value):
    value = int(surgery_id(value))
    return next(name for name, ids in SURGERY_SPLITS.items() if value in ids)


def target_label(organ):
    if organ not in SOURCE_ORGANS:
        raise ValueError(f"Unknown DSAD target structure: {organ!r}")
    return organ if organ in LABELS[:3] else "other"


def target_bbox(mask):
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError("Target mask must be 2D")
    ys, xs = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    if not len(xs):
        return None
    return int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1


def decode_target_mask(image):
    """Decode grayscale/palette PNG without discarding palette transparency.

    Preserve 0/1 masks; normalize 8-bit masks with the fixed >=128 rule. Source
    masks are retained verbatim, and intermediate pixels are counted separately.
    Reject coloured or unsupported intensity scales instead of guessing labels.
    """
    rgba = np.asarray(image.convert("RGBA"))
    if np.any(rgba[:, :, 0] != rgba[:, :, 1]) or np.any(rgba[:, :, 1] != rgba[:, :, 2]):
        raise ValueError("Target mask contains non-grayscale labels")
    # Transparent pixels are background; composite onto black before binarizing.
    values = ((rgba[:, :, 0].astype(np.uint16) * rgba[:, :, 3].astype(np.uint16) + 127) // 255).astype(np.uint8)
    if int(values.max()) <= 1:
        threshold, intermediate = 1, 0
    elif int(values.max()) == 255:
        threshold = 128
        intermediate = int(((values != 0) & (values != 255)).sum())
    else:
        raise ValueError("Target mask does not contain a supported binary intensity scale")
    return values >= threshold, {"source_mask_mode": image.mode, "mask_threshold": threshold,
                                 "mask_intermediate_pixels": intermediate}


def expand_roi(box, width, height, margin=0.25):
    """Half-open integer bbox with context on each side; no fixed input resize."""
    if not np.isfinite(margin) or margin < 0:
        raise ValueError("ROI margin must be finite and nonnegative")
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError("BBox is outside the image")
    dx, dy = int(np.ceil((x1 - x0) * margin)), int(np.ceil((y1 - y0) * margin))
    return max(0, x0 - dx), max(0, y0 - dy), min(width, x1 + dx), min(height, y1 + dy)


def safe_path(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    try:
        path.relative_to(root)
    except ValueError as error:
        raise ValueError("Dataset asset path escapes its root") from error
    return path


def audit_records(records, *, require_all_classes=True):
    """Reject surgery leakage and exact decoded-image leakage across splits."""
    seen_ids, images = set(), {}
    surgeries = {split: set() for split in SURGERY_SPLITS}
    counts = {split: {label: 0 for label in LABELS} for split in SURGERY_SPLITS}
    source_counts = {split: {organ: 0 for organ in SOURCE_ORGANS} for split in SURGERY_SPLITS}
    for row in records:
        split = row["split"]
        if split not in SURGERY_SPLITS or official_split(row["surgery_id"]) != split:
            raise ValueError(f"Surgery split leakage or wrong assignment: {row['sample_id']}")
        if row["sample_id"] in seen_ids:
            raise ValueError(f"Duplicate sample_id: {row['sample_id']}")
        seen_ids.add(row["sample_id"])
        if row["label"] != target_label(row["organ"]) or row["label_id"] != LABELS.index(row["label"]):
            raise ValueError("Class mapping is inconsistent")
        digest = row["image_pixel_sha256"]
        if digest in images and images[digest][0] != split:
            raise ValueError(f"Identical decoded image crosses splits: {images[digest][1]} / {row['sample_id']}")
        images[digest] = split, row["sample_id"]
        surgeries[split].add(surgery_id(row["surgery_id"]))
        counts[split][row["label"]] += 1
        source_counts[split][row["organ"]] += 1
        box = row["roi_xyxy"]
        if not (0 <= box[0] < box[2] <= row["width"] and 0 <= box[1] < box[3] <= row["height"]):
            raise ValueError("Invalid ROI in manifest")
    if require_all_classes:
        for split, classes in counts.items():
            if not all(classes.values()):
                raise ValueError(f"Some classes are absent from {split}: {classes}")
    return {"surgery_overlap": [], "cross_split_exact_image_duplicates": 0,
            "sample_id_duplicates": 0, "unique_decoded_images": len(images),
            "rows": len(records), "class_counts": counts, "source_organ_counts": source_counts,
            "observed_surgery_ids": {split: sorted(ids) for split, ids in surgeries.items()}}


class DSADROIDataset:
    """Array dataset compatible with torch DataLoader without importing torch.

    Returns image float32 (3,S,S) in [0,1], binary mask float32 (1,S,S), integer
    class label, and the exact original-image crop/resize/padding metadata.
    No augmentation or model-specific normalization is applied in this stage.
    """

    def __init__(self, root="data/dsad", split="train", image_size=512):
        if split not in SURGERY_SPLITS:
            raise ValueError("split must be train, validation or test")
        if not isinstance(image_size, int) or isinstance(image_size, bool) or image_size <= 0:
            raise ValueError("image_size must be a positive integer")
        self.root, self.split, self.image_size = Path(root), split, image_size
        manifest = self.root / "prepared" / f"{split}.jsonl"
        with manifest.open(encoding="utf-8") as file:
            self.records = [json.loads(line) for line in file if line.strip()]
        if any(row["split"] != split or official_split(row["surgery_id"]) != split for row in self.records):
            raise ValueError("Manifest contains a wrong surgery split")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        with Image.open(safe_path(self.root, row["image_path"])) as original:
            image = original.convert("RGB")
        with Image.open(safe_path(self.root, row["mask_path"])) as original:
            mask, _ = decode_target_mask(original)
        if image.size != (row["width"], row["height"]) or mask.shape != (row["height"], row["width"]):
            raise ValueError("Image/mask dimensions differ from the manifest")
        if not row.get("roi_gt_assisted"):
            raise ValueError("This target-ROI dataset requires an explicitly declared ROI source")
        canvas, transformed_mask, transform = prepare_roi(image, mask, row["roi_xyxy"], self.image_size)
        if not transformed_mask.any():
            raise ValueError(f"Target disappeared during resize: {row['sample_id']}")
        return {
            "image": np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1).copy() / 255.0,
            "mask": transformed_mask.astype(np.float32)[None], "label": row["label_id"],
            "sample_id": row["sample_id"], "surgery_id": row["surgery_id"], "organ": row["organ"],
            "roi_xyxy": np.asarray(row["roi_xyxy"], dtype=np.int64),
            "source_shape": np.asarray(mask.shape, dtype=np.int64),
            "resized_shape": np.asarray(transform.resized_shape, dtype=np.int64),
            "padding_ltrb": np.asarray(transform.padding, dtype=np.int64),
        }


def prepare_rgb_roi(image, roi_xyxy, image_size):
    """Crop and letterbox RGB using only image dimensions and the supplied box."""
    cropped = image.crop(tuple(roi_xyxy))
    scale = min(image_size / cropped.width, image_size / cropped.height)
    w = max(1, min(image_size, int(round(cropped.width * scale))))
    h = max(1, min(image_size, int(round(cropped.height * scale))))
    left, top = (image_size - w) // 2, (image_size - h) // 2
    padding = (left, top, image_size - w - left, image_size - h - top)
    transform = MaskTransform((image.height, image.width), tuple(roi_xyxy), (h, w), padding)
    canvas = Image.new("RGB", (image_size, image_size))
    canvas.paste(cropped.resize((w, h), Image.Resampling.BILINEAR), (left, top))
    return canvas, transform


def prepare_roi(image, mask, roi_xyxy, image_size):
    """Identical RGB interpolation, pixel centres and letterbox for both domains."""
    canvas, transform = prepare_rgb_roi(image, roi_xyxy, image_size)
    return canvas, transform.apply_nearest(mask), transform
