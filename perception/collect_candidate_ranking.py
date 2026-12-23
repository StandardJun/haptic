"""Collect train/validation-only RGB rank features and paired outcomes on identical shortlists."""

import argparse
import hashlib
import json
from ast import literal_eval
from itertools import chain
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from perception.adaptation_data import backgrounds
from perception.candidate_ranking import FEATURES, GUARD_IOU, RULES, features, review_predictions
from perception.compare_component_proposals import OUT as REVIEW
from perception.dsad_data import DSADROIDataset
from perception.evaluate_offset_organs import offset_frames
from perception.evaluate_organ_detector import DSAD, SEED, box_iou, native_dice, real_frames, sim_frames
from perception.organ_detector import FullFrameOrgans
from perception.report_organ_detector import read_csv
from perception.train_organ_detector import group_real
from perception.train_vision import write_json
from perception.validate_rgb_surface import LOCK, ROOT, frozen_validation
from perception.vision_cache import sha256
from perception.vision_data import VisionDataset

OUT = Path("results/perception_candidate_ranking")
PER_SURGERY = 80
GATE = ("Require more DSAD top-1 hits, higher hits on at least two of three surgeries, no lower real macro mask "
        "Dice, no lower top-1 hits on any of four render panels, identical canonical first choices and a maximum "
        "0.005 absolute macro-Dice loss per render panel. Choose highest real hits, then macro Dice, then listed order.")


def training_frames(ds):
    # Sample whole RGB frames with all their annotated structures; each surgery contributes at most 80.
    groups = group_real(ds.records)
    by_subject = {}
    for group in groups:
        by_subject.setdefault(group[0]["surgery_id"], []).append(group)
    chosen = []
    for subject in sorted(by_subject):
        def key(group):
            return hashlib.sha256(f"{SEED}/{group[0]['frame_group_id']}".encode()).digest()
        for group in sorted(by_subject[subject], key=key)[:PER_SURGERY]:
            chosen.extend(group)
    return real_frames(SimpleNamespace(root=ds.root, records=chosen))


def collect(out):
    lock, selected, _, prior = frozen_validation()
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipeline = FullFrameOrgans(selected["detector"], lock["fixed_segmenter"], device, combine_class_evidence=True)
    train, val = (DSADROIDataset(DSAD, s) for s in ("train", "validation"))
    train_sim, novel = ROOT.with_name("rendered_train"), ROOT.with_name("rendered_novel_views")
    donors = backgrounds(VisionDataset(DSAD, "validation", 512), 2, SEED)
    manifests = {p.name: sha256(p / "manifest.json") for p in (ROOT, novel, train_sim)}
    if (not selected["fused"] or sha256(selected["detector"]) != selected["sha256"]
            or pipeline.segmenter_sha != lock["fixed_segmenter_sha256"]
            or any(manifests[k] != v for k,v in prior["sim_manifests_sha256"].items())
            or sha256(DSAD/"prepared/validation.jsonl") != prior["real_manifest_sha256"]
            or json.loads(json.dumps([d for d,_ in donors])) != prior["backgrounds"]):
        raise ValueError("Changed checkpoint, validation images or render donors")
    out.mkdir(parents=True, exist_ok=True)
    config = {"seed": SEED, "rules": RULES, "features": FEATURES, "guard_box_mask_iou": GUARD_IOU,
              "fitting": "training subjects only; ridge linear least squares, target max annotated box IoU; lambda=0.05",
              "gate": GATE, "per_train_surgery_frame_cap": PER_SURGERY, "test_accessed": False,
              "device": device, "frozen_sha256": sha256(LOCK), "detector_sha256": selected["sha256"],
              "segmenter_sha256": pipeline.segmenter_sha, "sim_manifests": manifests,
              "train_manifest": sha256(DSAD/"prepared/train.jsonl"), "val_manifest": prior["real_manifest_sha256"],
              "shortlist_reference": sha256(REVIEW/"review_boxes.csv"),
              "feature_code": sha256(Path(__file__).with_name("candidate_ranking.py")),
              "collection_code": sha256(Path(__file__))}
    config = json.loads(json.dumps(config))
    path = out/"protocol.json"
    if path.exists() and json.loads(path.read_text("utf-8")) != config:
        raise ValueError("Protocol changed; use a separate output directory")
    write_json(path, config)
    refs = {(r["panel"], r["sample"], r["background"]): literal_eval(r["review_boxes"])
            for r in read_csv(REVIEW/"review_boxes.csv")}
    streams = [("train", chain(training_frames(train), sim_frames(train_sim, "sim", split="train"))),
               ("real", real_frames(val)), ("canonical_background", sim_frames(ROOT, "sim", donors)),
               ("novel", sim_frames(novel,"novel")), ("offset", offset_frames(donors=donors))]
    for name, stream in streams:
        destination = out/f"{name}.jsonl"
        if destination.exists():
            continue
        pending = destination.with_suffix(".partial")
        with pending.open("w", encoding="utf-8") as f:
            for i, (im, anns, meta) in enumerate(stream, 1):
                preds = review_predictions(pipeline, im)
                boxes = [p["box"] for p in preds]
                result = dict(meta, features=features(preds, im.size), boxes=boxes, labels=[p["label"] for p in preds])
                targets = []
                for ann, truth in anns:
                    if name != "train" and refs[meta["panel"],ann["sample"],meta["background"]] != boxes:
                        raise ValueError(f"Shortlist changed at {ann['sample']}")
                    targets.append(dict(ann, ious=[box_iou(ann["box"], b) for b in boxes],
                                        dice=[native_dice(truth, p["mask"]) for p in preds]))
                f.write(json.dumps(dict(result, targets=targets), allow_nan=False)+"\n")
                if i % 250 == 0:
                    print(f"{name}: {i} frames", flush=True)
        pending.replace(destination)
        print(f"finished {name}: {i} frames", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    collect(parser.parse_args().out)
