"""Attribute frozen top-1 localization failures using ranked DSAD validation proposals."""

import argparse
from ast import literal_eval
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from perception.diagnose_liver_rgb import write_csv
from perception.evaluate_organ_detector import box_iou
from perception.report_organ_detector import read_csv
from perception.train_vision import write_json
from perception.validate_rgb_surface import OUT, frozen_validation
from perception.vision_cache import sha256


def reason(ious, threshold):
    if not ious:
        return "no_proposal"
    if ious[0] >= threshold:
        return "top1_hit"
    if max(ious) >= threshold:
        return "target_at_rank_2_or_3"
    if max(ious) == 0:
        return "all_disjoint"
    return "partial_overlap_below_iou"


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def run(out):
    lock, _, archive, protocol = frozen_validation()
    manifest = Path("data/dsad/prepared/validation.jsonl")
    if sha256(manifest) != protocol["real_manifest_sha256"]:
        raise ValueError("DSAD validation manifest mismatch")
    annotations = {r["sample_id"]: r for r in map(json.loads, manifest.read_text().splitlines())}
    pairs = [r for r in read_csv(archive / "paired.csv") if r["panel"] == "real"]
    frames = {r["frame"]: r["proposals"] for r in json.loads((archive / "proposals.json").read_text()) if r["panel"] == "real"}
    if len(pairs) != len(annotations) or set(annotations) != {r["sample"] for r in pairs}:
        raise ValueError("Incomplete DSAD validation pairs")
    cases = []
    for r in pairs:
        sample = r["sample"]
        ann = annotations[sample]
        gt = tuple(ann["target_bbox_xyxy"])
        if gt != literal_eval(r["box"]) or ann["frame_group_id"] != r["frame"] or ann["split"] != "validation":
            raise ValueError(f"Annotation mismatch for {sample}")
        proposals = frames[r["frame"]]
        if [p["rank"] for p in proposals] != list(range(1, len(proposals) + 1)) or len(proposals) != int(r["candidates"]):
            raise ValueError(f"Invalid candidate ranks for {sample}")
        overlaps = [box_iou(gt, p["box"]) for p in proposals]
        best = int(np.argmax(overlaps)) if overlaps else None
        category = reason(overlaps, lock["box_iou"])
        if (category == "top1_hit") != (r["located"] == "True") or not np.isclose((overlaps or [0])[0], float(r["auto_box_iou"])):
            raise ValueError(f"Replay top-1 differs for {sample}")
        cases.append({
            "sample": sample, "frame": r["frame"], "subject": r["subject"], "organ": r["organ"], "label": r["target"],
            "gt_box_area_px2": area(gt), "gt_box_fraction": area(gt)/(ann["width"]*ann["height"]),
            "candidates": len(proposals), "top1_iou": (overlaps or [0])[0], "best_iou": max(overlaps, default=0),
            "best_rank": best + 1 if best is not None else None,
            "best_box_to_gt_area": area(proposals[best]["box"]) / area(gt) if best is not None else None,
            "one_to_one_matched_rank": int(r["matched_rank_at_3"]), "reason": category,
        })
    # Identical area ordering and tie break to compare_dense_locators on this single panel.
    ordered = sorted(cases, key=lambda r: (r["gt_box_area_px2"], r["sample"]))
    for quartile, indices in enumerate(np.array_split(np.arange(len(cases)), 4), 1):
        for i in indices:
            ordered[i]["quartile"] = quartile
    reasons = ("top1_hit", "target_at_rank_2_or_3", "partial_overlap_below_iou", "all_disjoint", "no_proposal")
    groups = defaultdict(list)
    for r in cases:
        groups["all", "all"].append(r)
        for axis in ("organ", "label", "subject", "quartile"):
            groups[axis, str(r[axis])].append(r)
        if r["quartile"] == 1:
            groups["quartile1_organ", r["organ"]].append(r)
    by_group = []
    for (axis, value), group in groups.items():
        counts = Counter(r["reason"] for r in group)
        partial = [r for r in group if r["reason"] == "partial_overlap_below_iou"]
        ratios = [r["best_box_to_gt_area"] for r in partial]
        by_group.append({
            "axis": axis, "value": value, "targets": len(group), **{k: counts[k] for k in reasons},
            "assigned_top3_hits": sum(r["one_to_one_matched_rank"] > 0 for r in group),
            "partial_best_iou_median": float(np.median([r["best_iou"] for r in partial])) if partial else None,
            "partial_area_ratio_median": float(np.median(ratios)) if ratios else None,
            "partial_area_ratio_over_2": sum(x > 2 for x in ratios),
            "partial_area_ratio_under_half": sum(x < .5 for x in ratios),
        })
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "dsad_cases.csv", cases)
    write_csv(out / "dsad_groups.csv", by_group)
    write_json(out / "dsad_config.json", {
        "split": "validation", "match_iou": lock["box_iou"], "detector_sha256": protocol["detector_sha256"],
        "manifest_sha256": sha256(manifest), "proposals_sha256": sha256(archive / "proposals.json"),
        "paired_sha256": sha256(archive / "paired.csv"), "targets": len(cases), "frames": len(frames),
        "subjects": sorted({r["subject"] for r in cases}), "quartile": "GT box area in px squared; ties by sample ID",
        "rank_diagnostic": "best overlap per annotated target; assigned_top3_hits uses archived one-to-one matching",
    })
    print(by_group[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    run(parser.parse_args().out)
