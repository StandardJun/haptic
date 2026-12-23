"""Confirm the locked geometric review shortlist on the existing held-out surgeries and CT shapes."""

import argparse
from ast import literal_eval
from collections import Counter, defaultdict
from itertools import chain
import json
from pathlib import Path

import numpy as np
import torch

from perception.adaptation_data import backgrounds
from perception.compare_component_proposals import OUT
from perception.dense_locator import mask_proposals, review_boxes
from perception.diagnose_dsad_proposals import area
from perception.diagnose_liver_rgb import write_csv
from perception.dsad_data import DSADROIDataset
from perception.evaluate_offset_organs import offset_frames
from perception.evaluate_organ_detector import DSAD, SEED, box_iou, matched_ranks, real_frames, sim_frames
from perception.organ_detector import FullFrameOrgans, MAX_BOXES, SCORE_THRESHOLD
from perception.report_organ_detector import read_csv
from perception.train_vision import write_json
from perception.validate_rgb_surface import LOCK, ROOT, frozen_validation
from perception.vision_cache import sha256
from perception.vision_data import VisionDataset


@torch.inference_mode()
def confirm(out):
    lock, weights, _, _ = frozen_validation()
    if json.loads((out / "conclusion.json").read_text())["selected"] != "union":
        raise ValueError("Expected a frozen union primary")
    archive = LOCK.parent / "test"
    original = json.loads((archive / "protocol.json").read_text())
    reference_file = archive / (lock["selected"] + "_paired.csv")
    standard, novel = ROOT.with_name("rendered_test"), ROOT.with_name("rendered_test_novel_views")
    if (original["selection_sha256"] != sha256(LOCK) or sha256(weights["detector"]) != weights["sha256"]
            or sha256(DSAD / "prepared/test.jsonl") != original["test_manifest_sha256"]
            or any(sha256(p / "manifest.json") != original["rendered_manifest_sha256"][p.name] for p in (standard, novel))):
        raise ValueError("Previously evaluated test set or model differs")
    test_out = out / "confirmation"
    test_out.mkdir(parents=True, exist_ok=True)
    config = {"validation_conclusion_sha256": sha256(out / "conclusion.json"), "frozen_selection": lock["selected"],
              "heldout_protocol_sha256": sha256(archive / "protocol.json"), "reference_sha256": sha256(reference_file),
              "detector_sha256": weights["sha256"], "seed": SEED, "candidate_limit": MAX_BOXES,
              "rule": "union primary; ranked hybrid then remaining union boxes; suppress box IoU > 0.5",
              "endpoint": "one-to-one top-3 localization at box IoU >= 0.5; no retuning"}
    protocol_file = test_out / "protocol.json"
    if protocol_file.exists() and json.loads(protocol_file.read_text()) != config:
        raise ValueError("Different rule or validation conclusion in the confirmation directory")
    write_json(protocol_file, config)
    reference = {(r["panel"], r["sample"], r["background"]): r for r in read_csv(reference_file)}
    ds = DSADROIDataset(DSAD, "test")
    donors = backgrounds(VisionDataset(DSAD, "test", 512), 2, SEED)
    if json.loads(json.dumps([d for d, _ in donors])) != original["test_backgrounds"]:
        raise ValueError("Test donors differ")
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = FullFrameOrgans(weights["detector"], lock["fixed_segmenter"], device, combine_class_evidence=True)
    streams = (real_frames(ds), sim_frames(standard, "sim", donors, split="test"), sim_frames(novel, "novel", split="test"),
               offset_frames(split="test", donors=donors))
    rows, seen = [], set()
    for i, (im, anns, frame) in enumerate(chain.from_iterable(streams), 1):
        maps, posterior = net.detector.probability_maps(im, device)
        union, _ = mask_proposals(maps, posterior, im.size, SCORE_THRESHOLD, MAX_BOXES)
        hybrid, _ = mask_proposals(maps, posterior, im.size, SCORE_THRESHOLD, MAX_BOXES, grouping="hybrid")
        boxes = review_boxes(union, hybrid, MAX_BOXES)
        base_rank, rank = [matched_ranks(np.array([[box_iou(a["box"], b) for b in listing] for a,_ in anns]))
                           for listing in (union, boxes)]
        for j, (ann, _) in enumerate(anns):
            key = frame["panel"], ann["sample"], frame["background"]
            ref = reference[key]
            if (key in seen or ref["subject"] != frame["subject"] or tuple(ann["box"]) != literal_eval(ref["box"])
                    or base_rank[j] != int(ref["matched_rank_at_3"]) or boxes[:1] != union[:1]
                    or (boxes[0] if boxes else None) != literal_eval(ref["auto_box"] or "None")):
                raise ValueError(f"Changed grouping baseline or test annotation at {key}")
            seen.add(key)
            rows.append({"panel": frame["panel"], "sample": ann["sample"], "subject": frame["subject"],
                         "background": frame["background"], "gt_area": area(ann["box"]), "target": ann["target"],
                         "primary_hit": ref["located"] == "True", "union_rank": int(base_rank[j]),
                         "review_rank": int(rank[j]), "review_boxes": boxes})
        if i % 750 == 0:
            print(f"Confirmed boxes on {i} held-out frames", flush=True)
    if seen != set(reference) or dict(Counter(r["panel"] for r in rows)) != original["expected_targets"]:
        raise ValueError("Incomplete confirmation")
    groups = defaultdict(list)
    for r in rows:
        groups[r["panel"], "all"].append(r)
        if r["panel"] == "real":
            groups["real", "surgery_" + r["subject"]].append(r)
    sorted_real = sorted(groups["real", "all"], key=lambda r: (r["gt_area"], r["sample"]))
    groups["real","smallest_quartile"] = [sorted_real[i] for i in np.array_split(np.arange(len(sorted_real)),4)[0]]
    summary = [{"panel": p, "subset": k, "n": len(g), "subjects": len({r["subject"] for r in g}),
                "top1": sum(r["primary_hit"] for r in g), "base_hits": sum(r["union_rank"] > 0 for r in g),
                "review_hits": sum(r["review_rank"] > 0 for r in g),
                "recovered": sum(r["union_rank"] == 0 and r["review_rank"] > 0 for r in g),
                "lost": sum(r["union_rank"] > 0 and r["review_rank"] == 0 for r in g)} for (p,k),g in groups.items()]
    write_csv(test_out / "paired.csv", rows)
    write_csv(test_out / "groups.csv", summary)
    print(f"Confirmed {len(rows)} held-out targets", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    confirm(parser.parse_args().out)
