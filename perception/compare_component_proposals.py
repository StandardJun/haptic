"""Fixed-weight paired validation of union, separate and pooled component proposals."""

import argparse
from ast import literal_eval
from itertools import chain
import json
from pathlib import Path

import numpy as np
import torch

from perception.adaptation_data import backgrounds
from perception.dense_locator import mask_proposals
from perception.diagnose_dsad_proposals import area, reason
from perception.diagnose_liver_rgb import write_csv
from perception.dsad_data import DSADROIDataset
from perception.evaluate_offset_organs import offset_frames
from perception.evaluate_organ_detector import DSAD, SEED, box_iou, matched_ranks, native_dice, real_frames, sim_frames
from perception.organ_detector import FullFrameOrgans, MAX_BOXES, SCORE_THRESHOLD, segment_boxes
from perception.report_organ_detector import read_csv
from perception.train_vision import write_json
from perception.validate_rgb_surface import LOCK, ROOT, frozen_validation
from perception.vision_cache import sha256
from perception.vision_data import VisionDataset

OUT = Path("results/perception_component_validation")
GROUPS = ("union", "split", "hybrid")
RULE = ("Require higher real overall and smallest-quartile top-1 hits than union, no lower top-1 hits on each "
        "generated panel, no lower canonical area IoU, and no higher automatic outside-GT contact rate. "
        "Order eligible methods by real overall hits, then smallest-quartile hits. Descriptive validation rule.")


@torch.inference_mode()
def predict_groups(pipeline, image):
    # One backbone pass. Reuse segmenter outputs only for the exact same ordered batch of boxes.
    maps, posterior = pipeline.detector.probability_maps(image, pipeline.device)
    segments = {}
    outputs = {}
    for grouping in GROUPS:
        boxes, scores, evidence = mask_proposals(maps, posterior, image.size, SCORE_THRESHOLD, MAX_BOXES,
                                                grouping=grouping, with_evidence=True)
        key = tuple(boxes)
        if key not in segments:
            segments[key] = segment_boxes(pipeline.segmenter, image, boxes, pipeline.device)
        outputs[grouping] = pipeline.label_candidates(segments[key], scores, evidence)
    return outputs


def compare(out):
    lock, selected, archive, protocol = frozen_validation()
    paired_files = [archive / "paired.csv", archive.parent / "offset/paired.csv"]
    paths = [ROOT, ROOT.with_name("rendered_novel_views")]
    if (sha256(selected["detector"]) != selected["sha256"] or
            sha256(DSAD / "prepared/validation.jsonl") != protocol["real_manifest_sha256"] or
            any(sha256(p / "manifest.json") != protocol["sim_manifests_sha256"][p.name] for p in paths)):
        raise ValueError("Weights or validation manifests differ from the frozen comparison")
    ds = DSADROIDataset(DSAD, "validation")
    donors = backgrounds(VisionDataset(DSAD, "validation", 512), 2, SEED)
    if json.loads(json.dumps([d for d, _ in donors])) != protocol["backgrounds"]:
        raise ValueError("Background donors differ from the original validation")
    reference = {(r["panel"], r["sample"], r["background"]): r for p in paired_files for r in read_csv(p)}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    pipeline = FullFrameOrgans(selected["detector"], lock["fixed_segmenter"], device, combine_class_evidence=True)
    if pipeline.segmenter_sha != lock["fixed_segmenter_sha256"] or not selected["fused"]:
        raise ValueError("Invalid segmenter or fusion configuration")
    out.mkdir(parents=True, exist_ok=True)
    plan = {"frozen_sha256": sha256(LOCK), "detector_sha256": selected["sha256"], "segmenter_sha256": pipeline.segmenter_sha,
            "seed": SEED, "device": device, "groups": list(GROUPS), "selection_rule": RULE,
            "real_manifest": protocol["real_manifest_sha256"], "sim_manifests": protocol["sim_manifests_sha256"],
            "backgrounds": protocol["backgrounds"], "score_threshold": SCORE_THRESHOLD, "nms_iou": .5,
            "match_iou": lock["box_iou"], "candidate_limit": MAX_BOXES, "test_accessed": False,
            "reference_sha256": [sha256(p) for p in paired_files]}
    write_json(out / "protocol.json", plan)
    records, seen = [], set()
    streams = (real_frames(ds), sim_frames(paths[0], "sim", donors), sim_frames(paths[1], "novel"),
               offset_frames(donors=donors))
    for i, (image, annotations, frame) in enumerate(chain.from_iterable(streams), 1):
        predictions = predict_groups(pipeline, image)
        for grouping, preds in predictions.items():
            overlap = np.array([[box_iou(ann["box"], p["box"]) for p in preds] for ann, _ in annotations])
            assigned = matched_ranks(overlap)
            top = preds[0] if preds else None
            for j, (ann, truth) in enumerate(annotations):
                key = frame["panel"], ann["sample"], frame["background"]
                ious = overlap[j].tolist()
                best = int(np.argmax(ious)) if ious else None
                top_iou = ious[0] if ious else 0.
                label = top["label"] if top else "missing"
                dice = native_dice(top["mask"], truth) if top else 0.
                if grouping == "union":
                    ref = reference[key]
                    if (key in seen or label != ref["auto_label"] or abs(dice - float(ref["auto_dice"])) > 1e-6
                            or (tuple(top["box"]) if top else None) != literal_eval(ref["auto_box"] or "None")
                            or abs(top_iou - float(ref["auto_box_iou"])) > 1e-7
                            or assigned[j] != int(ref["matched_rank_at_3"])):
                        raise ValueError(f"Frozen baseline replay differs at {key}")
                    seen.add(key)
                records.append({
                    "panel": frame["panel"], "sample": ann["sample"], "background": frame["background"],
                    "subject": frame["subject"], "organ": ann["organ"], "target": ann["target"], "grouping": grouping,
                    "gt_area": area(ann["box"]), "top_box": top["box"] if top else None,
                    "candidate_boxes": [p["box"] for p in preds], "top_iou": top_iou, "best_iou": max(ious, default=0.),
                    "best_area_ratio": area(preds[best]["box"])/area(ann["box"]) if best is not None else None,
                    "rank": int(assigned[j]), "label": label, "dice": dice, "reason": reason(ious, lock["box_iou"]),
                })
        if i % 250 == 0:
            print(f"Paired RGB frames {i}", flush=True)
    if seen != set(reference):
        raise ValueError("Missing validation samples")
    write_csv(out / "paired.csv", records)
    print(f"Validated {len(seen)} targets for each grouping", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    compare(parser.parse_args().out)
