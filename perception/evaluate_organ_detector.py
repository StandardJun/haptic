"""Paired GT-box and full-frame RGB-only validation, with native-frame masks and pancreas error attribution."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
import torch

from perception.adaptation_data import backgrounds, read_manifest, verify_sim_splits
from perception.amos_assets import ROOT
from perception.diagnose_liver_rgb import write_csv
from perception.diagnose_tissue_context import soft_edge
from perception.dsad_data import DSADROIDataset, LABELS, decode_target_mask, safe_path, target_bbox
from perception.organ_detector import FullFrameOrgans, segment_boxes
from perception.train_organ_detector import DSAD, OUT, SEED, group_real
from perception.train_vision import write_json
from perception.vision_cache import sha256
from perception.vision_data import VisionDataset

ADAPTED = Path("results/perception_sim_amos/adaptation_seed311")
MATCH_IOU = .5


def box_iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = ix*iy
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
    return intersection / union if union > 0 else 0.


def matched_ranks(overlap):
    """Match after inference, maximizing first the number of hits and then total IoU."""
    ranks = np.zeros(len(overlap), dtype=int)
    if overlap.size:
        priority = (min(overlap.shape)+1)*(overlap >= MATCH_IOU) + overlap
        for i, j in zip(*linear_sum_assignment(priority, maximize=True)):
            if overlap[i, j] >= MATCH_IOU:
                ranks[i] = j+1
    return ranks


def native_dice(a, b):
    return float(2*np.count_nonzero(a & b) / (np.count_nonzero(a)+np.count_nonzero(b)))


def transition(before, after):
    if before:
        return "stays_correct" if after else "new_failure"
    return "recovered" if after else "stays_wrong"


def score_frame(pipeline, image, annotations, frame):
    # Only RGB crosses the automatic inference boundary. Every candidate is classified before scoring.
    predicted = pipeline.predict(image)
    boxes = [r["box"] for r, _ in annotations]
    ideal = segment_boxes(pipeline.segmenter, image, boxes, pipeline.device)
    return score_predictions(predicted, ideal, annotations, frame)


def score_predictions(predicted, ideal, annotations, frame):
    boxes = [r["box"] for r, _ in annotations]
    overlap = np.array([[box_iou(box, p["box"]) for p in predicted] for box in boxes])
    matched = matched_ranks(overlap)
    top = predicted[0] if predicted else None
    candidates = [{"rank": i+1, "box": p["box"], "score": p["score"], "label": p["label"]}
                  for i, p in enumerate(predicted)]
    rows = []
    for i, ((ann, truth), oracle) in enumerate(zip(annotations, ideal)):
        label = ann["target"]
        instance = predicted[matched[i]-1] if matched[i] else None
        before = oracle["label"] == label
        hit = bool(top and overlap[i, 0] >= MATCH_IOU)
        auto_class = top["label"] if top else "missing"
        after = auto_class == label
        rows.append({**frame, **ann, "candidates": len(predicted), "matched_rank_at_3": int(matched[i]),
                     "matched_label_at_3": instance["label"] if instance else "missing",
                     "matched_dice_at_3": native_dice(instance["mask"], truth) if instance else 0.,
                     "auto_box": top["box"] if top else None, "auto_roi": top["roi"] if top else None,
                     "oracle_roi": oracle["roi"], "auto_box_iou": float(overlap[i,0]) if top else 0.,
                     "auto_score": top["score"] if top else 0., "located": hit,
                     "detection_state": ("hit" if hit else "below_iou") if top else "no_box",
                     "oracle_label": oracle["label"], "auto_label": auto_class, "class_transition": transition(before, after),
                     "joint_transition": transition(before, hit and after),
                     "oracle_dice": native_dice(oracle["mask"], truth), "auto_dice": native_dice(top["mask"], truth) if top else 0.,
                     "oracle_p_pancreas": oracle["probabilities"][LABELS.index("pancreas")],
                     "auto_p_pancreas": top["probabilities"][LABELS.index("pancreas")] if top else 0.,
                     "oracle_p_other": oracle["probabilities"][LABELS.index("other")],
                     "auto_p_other": top["probabilities"][LABELS.index("other")] if top else 0.})
    return rows, {"panel": frame["panel"], "frame": frame["frame"], "background": frame["background"], "proposals": candidates}


def real_frames(ds):
    def read_frame(group):
        r = group[0]
        with Image.open(safe_path(ds.root, r["image_path"])) as im:
            image = im.convert("RGB")
        annotations = []
        for item in group:
            with Image.open(safe_path(ds.root, item["mask_path"])) as im:
                mask, _ = decode_target_mask(im)
            box = target_bbox(mask)
            if list(box) != item["target_bbox_xyxy"]:
                raise ValueError("DSAD reference bbox differs from the stored native mask")
            annotations.append(({"sample": item["sample_id"], "organ": item["organ"], "target": item["label"], "box": box}, mask))
        meta = {"panel": "real", "frame": r["frame_group_id"], "subject": r["surgery_id"], "view": "",
                "light": "", "occluded": "", "occluded_fraction": "", "background": ""}
        return image, annotations, meta

    groups = group_real(ds.records)
    # Bound native-frame buffers while decoding the next images and masks in parallel.
    with ThreadPoolExecutor(max_workers=3) as pool:
        for start in range(0,len(groups),12):
            yield from pool.map(read_frame, groups[start:start+12])


def sim_frames(path, panel, patches=(), *, split="validation"):
    for row in read_manifest(path)["rows"]:
        if row["split"] != split:
            continue
        with Image.open(path/row["rgb"]) as im:
            image = im.convert("RGB")
        with Image.open(path/row["mask"]) as im:
            truth = np.asarray(im) != 0
        ann = [({"sample": row["sample"], "organ": row["organ"], "target": row["label"], "box": target_bbox(truth)}, truth)]
        frame = {k: row[k] for k in ("subject","view","light","occluded","occluded_fraction")}
        frame.update(panel=panel, frame=row["sample"], background="")
        yield image, ann, frame
        if patches:
            with np.load(path/row["geometry"]) as geo:
                backdrop = geo["geometry_id"] < 0
                if not np.array_equal(geo["geometry_id"] == 0, truth):
                    raise ValueError("Ground truth differs from the rendered surface")
            alpha = soft_edge(backdrop)
            rgb = np.asarray(image).astype(np.float32)
            for info, patch in patches:
                tissue = np.asarray(Image.fromarray(patch).resize(image.size, Image.Resampling.BILINEAR))
                changed = np.rint(rgb + alpha*(tissue-rgb)).astype(np.uint8)
                yield Image.fromarray(changed), ann, dict(frame, panel="full_background", background=info["sample"])


def metrics(rows):
    """Each annotation is a designated target, with absent top-1 output counted as a false negative."""
    per_class = {}
    for label in LABELS:
        group = [r for r in rows if r["target"] == label]
        pred = [r for r in rows if r["auto_label"] == label]
        correct = sum(r["target"] == label for r in pred)
        correct_and_located = sum(r["target"] == label and r["located"] for r in pred)
        gt_pred = [r for r in rows if r["oracle_label"] == label]
        gt_correct = sum(r["target"] == label for r in gt_pred)
        def f1(tp, n):
            return 2*tp/(len(group)+n) if len(group)+n else 0.
        per_class[label] = {"n": len(group), "no_box": sum(not r["candidates"] for r in group),
                            "top1_hits": sum(r["located"] for r in group),
                            "top3_hits": sum(r["matched_rank_at_3"] > 0 for r in group),
                            "top3_joint_hits": sum(r["matched_label_at_3"] == label for r in group),
                            "oracle_f1": f1(gt_correct, len(gt_pred)), "auto_f1": f1(correct, len(pred)),
                            "joint_f1": f1(correct_and_located, len(pred)),
                            **{k: float(np.mean([r[k] for r in group])) for k in ("auto_dice","oracle_dice")}}
    n = len(rows)
    return {"targets": n, "frames": len({(r["frame"], r["background"]) for r in rows}),
            "no_box_targets": sum(not r["candidates"] for r in rows),
            "top1_recall": sum(r["located"] for r in rows)/n,
            "top3_recall": sum(r["matched_rank_at_3"] > 0 for r in rows)/n,
            "top3_joint_recall": sum(r["matched_label_at_3"] == r["target"] for r in rows)/n,
            **{k: float(np.mean([v[k] for v in per_class.values()])) for k in
               ("oracle_f1","auto_f1","joint_f1","oracle_dice","auto_dice")}, "by_class": per_class}


def pancreas_summary(rows):
    old_other = [r for r in rows if r["oracle_label"] == "other"]
    new = [r for r in rows if r["joint_transition"] == "new_failure"]
    return {"n": len(rows), "oracle_correct": sum(r["oracle_label"]=="pancreas" for r in rows),
            "oracle_other": len(old_other), "auto_correct": sum(r["auto_label"]=="pancreas" for r in rows),
            "auto_other": sum(r["auto_label"]=="other" for r in rows),
            "located": sum(r["located"] for r in rows),
            "oracle_other_still_other": sum(r["auto_label"] == "other" for r in old_other),
            "oracle_other_now_pancreas": sum(r["auto_label"] == "pancreas" for r in old_other),
            "new_joint_failures": len(new), "new_no_box": sum(r["detection_state"]=="no_box" for r in new),
            "new_below_iou": sum(r["detection_state"]=="below_iou" for r in new),
            "new_wrong_label_at_hit": sum(r["located"] and r["auto_label"]!="pancreas" for r in new),
            **{k: dict(Counter(r[k] for r in rows)) for k in ("class_transition","joint_transition")}}


def analyze_pancreas(all_rows):
    rows = [r for r in all_rows if r["target"] == "pancreas"]
    groups = defaultdict(list)
    for r in rows:
        keys = ["all", f"subject={r['subject']}"]
        if r["panel"] != "real":
            keys.extend([f"view={r['view']}", f"occluded={r['occluded']}", f"light={r['light']}",
                         f"view={r['view']}/occluded={r['occluded']}", f"background={r['background']}"])
        for key in keys:
            groups[r["panel"],key].append(r)
    report = {panel: {key: pancreas_summary(sub) for (p,key),sub in groups.items() if p==panel}
              for panel in {r["panel"] for r in rows}}
    return rows, report


def evaluate(detector, out, adapted=ADAPTED, *, combine_class_evidence=False):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    plan = json.loads((adapted/"config.json").read_text())
    name = json.loads((adapted/"selection.json").read_text())["candidate"]
    pipeline = FullFrameOrgans(detector, adapted/name, device, combine_class_evidence=combine_class_evidence)
    ds = DSADROIDataset(DSAD, "validation")
    patches = backgrounds(VisionDataset(DSAD, "validation", 512), 2, SEED)
    if json.loads(json.dumps([p[0] for p in patches])) != plan["backgrounds"]["validation"]:
        raise ValueError("Unexpected validation backgrounds")
    train_manifest = read_manifest(ROOT/"rendered_train")
    for path in (ROOT/"rendered", ROOT/"rendered_novel_views"):
        verify_sim_splits(train_manifest, read_manifest(path))
    if sha256(DSAD/"prepared/validation.jsonl") != plan["dsad_manifests_sha256"]["validation"]:
        raise ValueError("Real validation set changed")
    ref = {}
    with (adapted/name/"predictions.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["panel"] in ("sim","real"):
                ref[r["panel"],r["sample"]] = r["predicted"]
    with (adapted/"novel_views_predictions.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["condition"] == "adapted":
                ref["novel",r["sample"]] = r["predicted"]
    out.mkdir(parents=True, exist_ok=False)
    write_json(out/"config.json", {"seed": SEED, "detector_sha256": sha256(detector), "segmenter": name,
               "segmenter_sha256": pipeline.segmenter_sha, "test_accessed": False, "match_iou": MATCH_IOU,
               "automatic_rank": "detector score; no annotations used", "combine_class_evidence": combine_class_evidence,
               "backgrounds": [info for info,_ in patches],
               "real_manifest_sha256": sha256(DSAD/"prepared/validation.jsonl"),
               "sim_manifests_sha256": {p: sha256(ROOT/p/"manifest.json") for p in ("rendered","rendered_novel_views")}})
    rows, proposals = [], []
    for stream in (real_frames(ds), sim_frames(ROOT/"rendered", "sim", patches), sim_frames(ROOT/"rendered_novel_views", "novel")):
        for image, annotations, frame in stream:
            scores, boxes = score_frame(pipeline, image, annotations, frame)
            rows.extend(scores)
            proposals.append(boxes)
            if len(proposals)%500 == 0:
                print("Evaluated", len(proposals), "full frames", flush=True)
    indexed = {(r["panel"],r["sample"]):r for r in rows if r["panel"]!="full_background"}
    if ref.keys() != indexed.keys():
        raise ValueError("Reference and current paired validation samples differ")
    changes = [list(k) for k in ref if indexed[k]["oracle_label"] != ref[k]]
    by_panel = {p: metrics([r for r in rows if r["panel"]==p]) for p in ("real","sim","full_background","novel")}
    cases, pancreas = analyze_pancreas(rows)
    write_csv(out/"paired.csv", rows)
    write_csv(out/"pancreas_cases.csv", cases)
    write_json(out/"pancreas.json", pancreas)
    write_json(out/"proposals.json", proposals)
    write_json(out/"summary.json", {"panels": by_panel, "archived_oracle_label_differences": changes})
    print({k:(v["targets"], v["top1_recall"],v["auto_f1"],v["auto_dice"]) for k,v in by_panel.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detector", type=Path, default=OUT/"detector.pt")
    parser.add_argument("--out", type=Path, default=OUT/"validation")
    parser.add_argument("--combine-class-evidence", action="store_true")
    args = parser.parse_args()
    evaluate(args.detector,args.out,combine_class_evidence=args.combine_class_evidence)
