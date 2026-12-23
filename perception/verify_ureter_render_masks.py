"""Segment inserted review boxes on the original validation renders with the frozen ROI model."""

import json
from pathlib import Path

import numpy as np
import torch

from perception.adaptation_data import backgrounds
from perception.collect_proposal_geometry import OUT as GEOMETRY
from perception.collect_ureter_tiles import OUT, key
from perception.diagnose_liver_rgb import write_csv
from perception.dsad_data import LABELS
from perception.evaluate_candidate_ranking import load_frames
from perception.evaluate_offset_organs import offset_frames
from perception.evaluate_organ_detector import DSAD, SEED, box_iou, matched_ranks, native_dice, sim_frames
from perception.evaluate_organ_rgb import checkpoint
from perception.organ_detector import segment_boxes
from perception.proposal_geometry import shortlist
from perception.report_organ_detector import read_csv
from perception.ureter_tiles import review_boxes
from perception.validate_rgb_surface import ROOT, frozen_validation
from perception.vision_cache import sha256
from perception.vision_data import VisionDataset


def verify():
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    lock, _, _, prior = frozen_validation()
    model, _, sha = checkpoint(Path(lock["fixed_segmenter"]), device)
    results = json.loads((OUT/"result.json").read_text("utf-8"))
    if sha != lock["fixed_segmenter_sha256"] or results["protocol_sha256"] != sha256(OUT/"protocol.json"):
        raise ValueError("Unexpected ROI model or experiment")
    donors = backgrounds(VisionDataset(DSAD, "validation", 512), 2, SEED)
    if json.loads(json.dumps([d for d,_ in donors])) != prior["backgrounds"]:
        raise ValueError("Background donors differ")
    streams = {"canonical_background":sim_frames(ROOT, "sim", donors),
               "novel":sim_frames(ROOT.with_name("rendered_novel_views"), "novel"),
               "offset":offset_frames(donors=donors)}
    rows = []
    for shard, stream in streams.items():
        if sha256(OUT/(shard+".jsonl")) != results["shards"][shard]:
            raise ValueError("Changed generated predictions")
        refs = {key(f):f for f in load_frames(GEOMETRY/(shard+".jsonl"))}
        proposals = {key(p):p for p in load_frames(OUT/(shard+".jsonl"))}
        for im, annotations, meta in stream:
            k = key(meta)
            f, p = refs.pop(k), proposals.pop(k)
            (ann, truth), = annotations
            t, = f["targets"]
            if ann["sample"] != t["sample"] or list(ann["box"]) != t["box"]:
                raise ValueError("Different generated mask")
            base = shortlist(f["primary"], f["auxiliary"], "midpoint_reserve")
            boxes = [coords for _, _, coords in base]
            labels = [f[source][i]["label"] for source, i, _ in base]
            dices = [t["dices"][source][i] for source, i, _ in base]
            evaluated = {}
            for method in ("baseline","full","native"):
                review, inserted = review_boxes(boxes, p.get(method, []))
                names = labels.copy()
                scores = dices.copy()
                if inserted:
                    box = tuple(inserted["box"])
                    if box not in evaluated:
                        pred, = segment_boxes(model, im, [box], device)
                        evaluated[box] = pred["label"], native_dice(truth, pred["mask"])
                    new_label, new_dice = evaluated[box]
                    names = names[:2] + [new_label]
                    scores = scores[:2] + [new_dice]
                overlaps = np.array([[box_iou(ann["box"], b) for b in review]])
                rank, = matched_ranks(overlaps)
                joint, = matched_ranks(np.where(np.array([[n==t["target"] for n in names]], dtype=bool),
                                                 overlaps, 0.))
                rows.append(dict(panel=meta["panel"], sample=t["sample"], background=meta["background"],
                                 method=method, target=t["target"], auto_dice=scores[0] if scores else 0.,
                                 auto_label=names[0] if names else "missing", joint=bool(joint),
                                 matched=bool(rank), matched_dice=scores[rank-1] if rank else 0.))
        if refs or proposals:
            raise ValueError("Missing generated masks")
    groups = []
    refs = {(r["panel"], r["method"]):r for r in read_csv(GEOMETRY/"groups.csv")
            if r["method"]=="midpoint_reserve" and r["axis"]=="all"}
    for panel, method in sorted({(r["panel"], r["method"]) for r in rows}):
        group = [r for r in rows if (r["panel"],r["method"])==(panel,method)]
        macro_dice = np.mean([np.mean([r["auto_dice"] for r in group if r["target"]==label])
                              for label in LABELS if any(r["target"]==label for r in group)])
        s = dict(panel=panel, method=method, n=len(group), matched=sum(r["matched"] for r in group),
                 joint=sum(r["joint"] for r in group), correct_first_name=sum(r["auto_label"]==r["target"] for r in group),
                 macro_first_dice=macro_dice, matched_dice_zero=np.mean([r["matched_dice"] for r in group]))
        if method=="baseline":
            ref = refs[panel,"midpoint_reserve"]
            if (s["joint"] != int(ref["joint_matched"]) or s["matched"] != int(ref["matched"])
                    or abs(s["matched_dice_zero"]-float(ref["matched_dice_zero"]))>1e-7):
                raise ValueError("Original generated mask metrics did not reproduce")
        groups.append(s)
    write_csv(OUT/"generated_masks.csv", groups)
    write_csv(OUT/"generated_masks_paired.csv", rows)
    print("Scored original and inserted mask predictions for",len(rows)//3,"generated images.")


if __name__ == "__main__":
    verify()
