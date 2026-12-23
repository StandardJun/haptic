"""Score the frozen RGB review boxes without changing their geometry or using target metadata."""

import numpy as np

from perception.dense_locator import mask_proposals, review_boxes
from perception.dsad_data import target_bbox
from perception.evaluate_organ_detector import box_iou
from perception.organ_detector import MAX_BOXES, SCORE_THRESHOLD, segment_boxes

FEATURES = ("proposal", "class_agreement", "box_mask_iou", "mask_fill", "area_fraction",
            "roi_confidence", "frame_confidence", "primary", "centre_x", "centre_y",
            "p_liver", "p_spleen", "p_pancreas", "p_other")
RULES = ("baseline", "agreement", "agreement_geometry", "quality", "guarded_quality")
GUARD_IOU = .75


def review_predictions(pipeline, image):
    """One backbone pass, one ROI batch for the same boxes returned by review_boxes."""
    image = image.convert("RGB")
    maps, posterior = pipeline.detector.probability_maps(image, pipeline.device)
    def proposals(group):
        return mask_proposals(maps, posterior, image.size, SCORE_THRESHOLD, MAX_BOXES,
                              with_evidence=True, grouping=group)
    union, hybrid = proposals("union"), proposals("hybrid")
    boxes = review_boxes(union[0], hybrid[0], MAX_BOXES)
    evidence = {box: (score, p) for box, score, p in zip(*hybrid, strict=True)}
    evidence.update({box: (score, p) for box, score, p in zip(*union, strict=True)})
    segs = segment_boxes(pipeline.segmenter, image, boxes, pipeline.device)
    return pipeline.label_candidates(segs, [evidence[b][0] for b in boxes], [evidence[b][1] for b in boxes])


def features(predictions, size):
    w, h = size
    rows = []
    for i, pred in enumerate(predictions):
        box = pred["box"]
        x, y, right, bottom = box
        area = (right-x)*(bottom-y)
        mask = pred["mask"]
        tight = target_bbox(mask)
        p, q = pred["roi_probabilities"], pred["full_frame_probabilities"]
        rows.append([pred["score"], float(np.dot(p, q)), box_iou(box, tight) if tight else 0.,
                     float(mask[y:bottom,x:right].sum()/area), area/(w*h), max(p), max(q),
                     float(i == 0), (x+right)/(2*w), (y+bottom)/(2*h), *pred["probabilities"]])
    return rows


def rank_indices(rows, rule, model=None):
    if rule not in RULES:
        raise ValueError(f"Unknown rule: {rule}")
    if len(rows) < 2 or rule == "baseline":
        return list(range(len(rows)))
    values = np.asarray(rows, dtype=float)
    if rule == "guarded_quality" and values[0, 2] >= GUARD_IOU:
        return list(range(len(rows)))
    if rule in ("quality", "guarded_quality"):
        if not model or model["features"] != list(FEATURES):
            raise ValueError("Expected a compatible fitted candidate ranker")
        scores = ((values - model["mean"]) / model["scale"]) @ np.asarray(model["coef"])
    else:
        scores = values[:, 0] * values[:, 1]
        if rule == "agreement_geometry":
            scores *= values[:, 2]
    return np.argsort(-scores, kind="stable").tolist()
