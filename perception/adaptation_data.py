"""Class-balanced AMOS training frames and held-out backgrounds for paired RGB evaluation."""

from collections import Counter
from itertools import product
import json

import numpy as np
from PIL import Image
import torch

from perception.diagnose_tissue_context import LUMA, interior_patch, sim_frame, soft_edge, valid_area
from perception.dsad_data import LABELS, target_label
from perception.render_organ_rgb import LIGHTS, ORGANS, VIEWS
from perception.vision_data import normalize_image


def verify_sim_splits(train, validation, *, evaluation_split="validation"):
    if evaluation_split not in ("validation", "test"):
        raise ValueError("Expected an independent evaluation partition")
    plan = train["source"]["splits"]
    ids = [s for subjects in plan.values() for s in subjects]
    if plan != validation["source"]["splits"] or len(set(ids)) != len(ids):
        raise ValueError("AMOS partitions differ or contain overlapping patients")
    for manifest, split in ((train, "train"), (validation, evaluation_split)):
        expected = Counter(product(plan[split], ORGANS, range(len(VIEWS)), LIGHTS, (False, True)))
        rows = [r for r in manifest["rows"] if r["split"] == split]
        observed = Counter((r["subject"], r["organ"], r["view"], r["light"], r["occluded"]) for r in rows)
        if (not rows or observed != expected or len({r["sample"] for r in rows}) != len(rows)
                or any(r["label"] != target_label(r["organ"]) for r in rows)):
            raise ValueError(f"Incomplete, duplicated or mislabeled AMOS {split} scenes")
        if split in ("train", "test") and len(rows) != len(manifest["rows"]):
            raise ValueError(f"Unexpected scene in {split} manifest")


def backgrounds(dataset, per_organ, seed):
    """Select distinct surgery donors per organ, without model outputs or any opposite-split images."""
    rng = np.random.default_rng(seed)
    patches = []
    for organ in ORGANS:
        records = dataset.base.records
        candidates = [i for i, r in enumerate(records) if r["organ"] == organ]
        subjects = set()
        for i in rng.permutation(candidates):
            r = records[i]
            if r["surgery_id"] in subjects:
                continue
            row = dataset.cache.get(i, r) if dataset.cache else dataset.base[i]
            rgb = np.rint(row["image"].transpose(1, 2, 0) * 255).astype(np.uint8)
            box = interior_patch(valid_area(row["padding_ltrb"]) & ~row["mask"][0].astype(bool) & (rgb @ LUMA > 15))
            if box is None:
                continue
            left, top, right, bottom = box
            patch = Image.fromarray(rgb[top:bottom, left:right]).resize((512, 512), Image.Resampling.BILINEAR)
            patches.append(({"sample": r["sample_id"], "organ": organ, "subject": r["surgery_id"],
                             "image_pixel_sha256": r["image_pixel_sha256"], "box": box}, np.array(patch)))
            subjects.add(r["surgery_id"])
            if len(subjects) == per_organ:
                break
        if len(subjects) != per_organ:
            raise ValueError(f"Missing independent background donors for {organ}")
    return patches


class RenderedROIs:
    def __init__(self, path, manifest, split):
        self.rows = [r for r in manifest["rows"] if r["split"] == split]
        self.frames = []
        for row in self.rows:
            rgb, mask, valid, backdrop = sim_frame(path, row)
            if (mask & ~valid).any() or not mask.any() or (backdrop & (mask | ~valid)).any():
                raise ValueError("Target, background or padding mismatch")
            # Store integral feather weights compactly; distance blending is only used on the backdrop.
            alpha = np.rint(255 * soft_edge(backdrop)).astype(np.uint8)
            self.frames.append((rgb, mask, valid, alpha))

    def sample(self, index, patch=None):
        rgb, mask, valid, alpha = self.frames[index]
        if patch is not None:
            rgb = np.rint(rgb + (patch.astype(np.float32) - rgb) * (alpha.astype(np.float32)/255)).astype(np.uint8)
        r = self.rows[index]
        return {"image": normalize_image(torch.from_numpy(rgb).permute(2, 0, 1).float()/255),
                "label": torch.tensor(LABELS.index(r["label"])), "mask": torch.from_numpy(mask)[None].float(),
                "valid_pixels": torch.from_numpy(valid)[None].float(), "sample_id": r["sample"],
                "surgery_id": r["subject"]}


def read_manifest(path):
    return json.loads((path / "manifest.json").read_text(encoding="utf-8"))
