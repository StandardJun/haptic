"""Frozen ureter-channel proposal search on a whole frame or overlapping native RGB tiles."""

from math import ceil

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torchvision.ops import nms

from perception.dense_locator import SIZE, mask_proposals
from perception.dsad_data import SOURCE_ORGANS
from perception.evaluate_organ_detector import box_iou
from perception.organ_detector import SCORE_THRESHOLD

OVERLAP = 0.25
BATCH = 8
URETER = SOURCE_ORGANS.index("ureter")


def axis_starts(length, tile):
    if length <= tile:
        return [0]
    steps = ceil((length - tile) / (tile * (1 - OVERLAP)))
    return [round(i * (length - tile) / steps) for i in range(steps + 1)]


def windows(size):
    w, h = size
    tw, th = SIZE
    return [(x, y, min(x + tw, w), min(y + th, h))
            for y in axis_starts(h, th) for x in axis_starts(w, tw)]


def canvas(image, window):
    crop = np.asarray(image.crop(window))
    h, w = crop.shape[:2]
    return np.pad(crop, ((0, SIZE[1]-h), (0, SIZE[0]-w), (0, 0)), mode="edge")


def suppress(proposals):
    if not proposals:
        return []
    boxes = torch.tensor([p["box"] for p in proposals], dtype=torch.float32)
    scores = torch.tensor([p["score"] for p in proposals], dtype=torch.float32)
    return [proposals[i] for i in nms(boxes, scores, .5).tolist()]


@torch.inference_mode()
def find_ureters(model, image, device, *, tiled):
    """Return all distinct accepted ureter proposals, scored without access to annotations."""
    image = image.convert("RGB")
    grid = windows(image.size) if tiled else [(0, 0, image.width, image.height)]
    proposals = []
    for start in range(0, len(grid), BATCH):
        chunk = grid[start:start + BATCH]
        patches = ([canvas(image, rect) for rect in chunk] if tiled else
                   [np.asarray(image.resize(SIZE, Image.Resampling.BILINEAR))])
        pixels = torch.from_numpy(np.stack(patches)).permute(0, 3, 1, 2).to(device).float().div_(255)
        logits, masks = model(pixels)
        posterior = logits.softmax(1)[:, URETER:URETER+1]
        maps = F.interpolate(masks[:, URETER:URETER+1], (SIZE[1], SIZE[0]),
                             mode="bilinear", align_corners=False).sigmoid()
        if not (torch.isfinite(posterior).all() and torch.isfinite(maps).all()):
            raise ValueError("Nonfinite ureter predictions")
        for rect, probs, prior in zip(chunk, maps.cpu().numpy(), posterior.cpu().numpy(), strict=True):
            x, y, right, bottom = rect
            size = (right - x, bottom - y)
            if tiled:
                probs = probs[:, :size[1], :size[0]]
            boxes, scores = mask_proposals(probs, prior, size, SCORE_THRESHOLD, probs.size, grouping="hybrid")
            for (left, top, r, b), score in zip(boxes, scores, strict=True):
                proposals.append(dict(box=(x+left, y+top, x+r, y+b), score=score))
    return suppress(proposals)


def review_boxes(baseline, proposals):
    """Offer one ureter box for review; never supply or replace the automatic contact target."""
    if not baseline:
        return [], None
    kept = baseline[:2]
    for proposal in proposals:
        if all(box_iou(proposal["box"], box) <= .5 for box in kept):
            return [*kept, proposal["box"]], proposal
    return baseline, None
