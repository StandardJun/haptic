"""Torch adapter, train-only augmentation, and deterministic diagnostic subsets."""

from __future__ import annotations

import random

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

from perception.dsad_data import DSADROIDataset, LABELS
from perception.vision_models import IMAGENET_MEAN, IMAGENET_STD


def seed_worker(_worker_id):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def normalize_image(image):
    return TF.normalize(image, IMAGENET_MEAN, IMAGENET_STD)


def balanced_indices(records, limit, seed):
    """Use all records in real runs; class-balanced subsets are diagnostic only."""
    if limit is None:
        return list(range(len(records)))
    if isinstance(limit, bool) or limit < len(LABELS):
        raise ValueError("A diagnostic subset needs at least four samples")
    generator = np.random.default_rng(seed)
    groups = [[i for i, row in enumerate(records) if row["label_id"] == label]
              for label in range(len(LABELS))]
    if any(not group for group in groups):
        raise ValueError("Every class is needed in a diagnostic subset")
    for group in groups:
        generator.shuffle(group)
    indices = []
    while any(groups) and len(indices) < limit:
        for group in groups:
            if group and len(indices) < limit:
                indices.append(group.pop())
    generator.shuffle(indices)
    return indices


class VisionDataset(Dataset):
    def __init__(self, root, split, image_size, *, augment=False, limit=None, seed=0, data_cache=None):
        if augment and split != "train":
            raise ValueError("Augmentation is only permitted for train")
        self.base = DSADROIDataset(root, split, image_size)
        self.cache = None
        if data_cache:
            from perception.vision_cache import ROICache
            self.cache = ROICache(data_cache, self.base)
        self.indices = balanced_indices(self.base.records, limit, seed)
        self.augment = augment

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        actual = self.indices[index]
        row = self.base[actual] if self.cache is None else self.cache.get(actual, self.base.records[actual])
        image, mask = torch.from_numpy(row["image"]), torch.from_numpy(row["mask"])
        valid = torch.zeros_like(mask)
        left, top, right, bottom = row["padding_ltrb"].tolist()
        valid[:, top:image.shape[1] - bottom, left:image.shape[2] - right] = 1
        flipped = False
        if self.augment:
            flipped = bool(torch.rand(()) < 0.5)
            if flipped:
                image, mask, valid = (value.flip(-1) for value in (image, mask, valid))
            # Photometric transforms never touch either target or valid-pixel mask.
            image = TF.adjust_brightness(image, float(0.85 + torch.rand(()) * 0.30))
            image = TF.adjust_contrast(image, float(0.85 + torch.rand(()) * 0.30))
            image = image * valid  # retain black letterbox padding after color jitter
        return {"image": normalize_image(image), "mask": mask, "valid_pixels": valid,
                "label": torch.tensor(row["label"], dtype=torch.long),
                "sample_id": row["sample_id"], "surgery_id": row["surgery_id"],
                "augmentation_hflip": flipped}

    def class_counts(self):
        return [sum(self.base.records[i]["label_id"] == label for i in self.indices)
                for label in range(len(LABELS))]


def class_weights(counts, mode="inverse_frequency"):
    counts = torch.as_tensor(counts, dtype=torch.float32)
    if counts.shape != (len(LABELS),) or not torch.all(counts > 0):
        raise ValueError("Training data must contain all four classes")
    if mode == "none":
        return torch.ones_like(counts)
    if mode != "inverse_frequency":
        raise ValueError("class_weighting must be inverse_frequency or none")
    weights = counts.reciprocal()
    return weights / weights.mean()
