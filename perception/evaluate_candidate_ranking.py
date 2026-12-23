"""Fit a lightweight IoU ranker on training frames, then evaluate locked rules on validation."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from perception.candidate_ranking import FEATURES, RULES
from perception.candidate_pairwise import PAIR_RULES, candidate_order, fit_preferences
from perception.collect_candidate_ranking import GATE, OUT, REVIEW
from perception.diagnose_liver_rgb import write_csv
from perception.dsad_data import LABELS
from perception.evaluate_organ_detector import MATCH_IOU, matched_ranks
from perception.report_organ_detector import read_csv
from perception.train_vision import write_json
from perception.validate_rgb_surface import frozen_validation
from perception.vision_cache import sha256


def load_frames(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def fit_ranker(frames):
    rows, targets = [], []
    for frame in frames:
        if frame["features"]:
            rows.extend(frame["features"])
            targets.extend(np.max([t["ious"] for t in frame["targets"]], axis=0))
    x, y = np.asarray(rows), np.asarray(targets)
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-8] = 1
    z = (x - mean) / scale
    coef = np.linalg.solve(z.T @ z / len(y) + .05 * np.eye(z.shape[1]), z.T @ (y-y.mean()) / len(y))
    return {"features": list(FEATURES), "mean": mean.tolist(), "scale": scale.tolist(), "coef": coef.tolist(),
            "intercept": float(y.mean()), "lambda": .05, "train_frames": len(frames), "train_candidates": len(rows)}


def paired_outcomes(frames, models):
    rows = []
    for frame in frames:
        for rule, model in models.items():
            order = candidate_order(frame["features"], rule, model)
            top = order[0] if order else None
            ious = np.asarray([t["ious"] for t in frame["targets"]])[:,order]
            matched = matched_ranks(ious)
            for t, overlaps, assigned in zip(frame["targets"], ious, matched, strict=True):
                hits = np.flatnonzero(overlaps >= MATCH_IOU)
                rows.append({"panel":frame["panel"], "frame":frame["frame"], "background":frame["background"],
                             "subject":frame["subject"], "target":t["target"], "organ":t["organ"], "sample":t["sample"],
                             "area": (t["box"][2]-t["box"][0])*(t["box"][3]-t["box"][1]), "rule":rule,
                             "order":[j+1 for j in order], "chosen":top+1 if top is not None else 0,
                             "top_hit":bool(len(hits) and hits[0]==0), "baseline_hit":bool(t["ious"] and t["ious"][0]>=MATCH_IOU),
                             "alternative_only":bool(len(hits) and hits[0]>0), "all_miss":not len(hits),
                             "assigned_rank":int(assigned), "mask_dice":t["dice"][top] if top is not None else 0.,
                             "iou":t["ious"][top] if top is not None else 0.,
                             "name":frame["labels"][top] if top is not None else "missing",
                             "occluded":frame["occluded"]})
    return rows


def summarize(rows):
    by_label = {label:[r for r in rows if r["target"]==label] for label in LABELS}
    macro_dice = np.mean([np.mean([r["mask_dice"] for r in sub]) for sub in by_label.values() if sub])
    hits = sum(r["top_hit"] for r in rows)
    gain = sum(r["top_hit"] and not r["baseline_hit"] for r in rows)
    lost = sum(r["baseline_hit"] and not r["top_hit"] for r in rows)
    all_miss = sum(r["all_miss"] for r in rows)
    alts = sum(r["alternative_only"] for r in rows)
    assert hits+alts+all_miss==len(rows)
    return {"n":len(rows), "first":hits, "alternative_only":alts, "all_miss":all_miss,
            "matched_at_3":sum(r["assigned_rank"]>0 for r in rows), "gained":gain, "lost":lost,
            "changed_primary":sum(r["chosen"]>1 for r in rows), "top1":hits/len(rows),
            "macro_dice":float(macro_dice), "name_and_location_hits":sum(r["top_hit"] and r["name"]==r["target"] for r in rows)}


def evaluate(out):
    config = json.loads((out/"protocol.json").read_text(encoding="utf-8"))
    if (config["rules"]!=list(RULES) or config["features"]!=list(FEATURES) or config["gate"]!=GATE
            or config["feature_code"]!=sha256(Path(__file__).with_name("candidate_ranking.py"))
            or config["collection_code"]!=sha256(Path(__file__).with_name("collect_candidate_ranking.py"))
            or config["shortlist_reference"]!=sha256(REVIEW/"review_boxes.csv")):
        raise ValueError("Frozen collection or proposal reference changed")
    train = load_frames(out/"train.jsonl")
    val = [f for panel in ["real","canonical_background","novel","offset"] for f in load_frames(out/f"{panel}.jsonl")]
    identities=lambda frames: {("surgery" if f["panel"]=="real" else "CT", f["subject"]) for f in frames}
    if identities(train) & identities(val) or len(identities(val))!=8 or len(identities(train))!=29:
        raise ValueError("Missing or overlapping subjects")
    val_keys = [(f["panel"],t["sample"],f["background"]) for f in val for t in f["targets"]]
    reference = read_csv(REVIEW/"review_boxes.csv")
    if len(set(val_keys))!=len(val_keys) or set(val_keys)!={(r["panel"],r["sample"],r["background"]) for r in reference}:
        raise ValueError("Validation target coverage changed")
    model = fit_ranker(train)
    preference = fit_preferences(train, model)
    models = {**dict.fromkeys(RULES, model), **dict.fromkeys(PAIR_RULES, preference)}
    rows = paired_outcomes(val, models)
    base = [r for r in rows if r["rule"]=="baseline"]
    _, _, archive, _ = frozen_validation()
    by_key = {(r["panel"], r["sample"], r["background"]):r for r in base}
    max_dice_error, name_mismatch = 0., 0
    for path in [archive/"paired.csv",archive.parent/"offset/paired.csv"]:
        for row in read_csv(path):
            b = by_key[row["panel"],row["sample"],row["background"]]
            if (b["top_hit"] != (row["located"]=="True") or abs(b["iou"]-float(row["auto_box_iou"]))>1e-7):
                raise ValueError("Historical first choice changed")
            max_dice_error=max(max_dice_error,abs(b["mask_dice"]-float(row["auto_dice"])))
            name_mismatch+=int(b["name"]!=row["auto_label"])
    if any(by_key[r["panel"],r["sample"],r["background"]]["assigned_rank"]!=int(r["review_rank"]) for r in reference):
        raise ValueError("Historical shortlist assignments changed")
    real = [r for r in base if r["panel"]=="real"]
    small = {r["sample"] for r in sorted(real,key=lambda r:(r["area"],r["sample"]))[:(len(real)+3)//4]}
    bins=defaultdict(list)
    for r in rows:
        panel,rule=r["panel"],r["rule"]
        bins[rule,panel,"all","all"].append(r)
        if panel=="real":
            for axis in ["target","organ","subject"]:
                bins[rule,panel,axis,r[axis]].append(r)
            if r["sample"] in small:
                bins[rule,panel,"size","smallest_quartile"].append(r)
        elif panel=="sim":
            bins[rule,panel,"occluded",str(r["occluded"])].append(r)
    summary={k:summarize(v) for k,v in bins.items()}
    write_csv(out/"groups.csv",[dict(rule=k[0],panel=k[1],axis=k[2],group=k[3],**v) for k,v in summary.items()])
    write_csv(out/"paired.csv",rows)
    def all_rows(rule,p):return summary[rule,p,"all","all"]
    outcomes={}
    for rule in (*RULES[1:], *PAIR_RULES):
        real = all_rows(rule,"real")
        panels=["sim","novel","full_background","offset"]
        checks={"real_gain":real["gained"]>real["lost"],
                "surgeries":sum(v["gained"]>v["lost"] for (m,p,axis,_),v in summary.items()
                                if m==rule and p=="real" and axis=="subject")>=2,
                "real_dice":real["macro_dice"]>=all_rows("baseline","real")["macro_dice"],
                "generated_hits":all(all_rows(rule,p)["first"]>=all_rows("baseline",p)["first"] for p in panels),
                "canonical_identity":all_rows(rule,"sim")["changed_primary"]==0,
                "generated_dice":all(all_rows(rule,p)["macro_dice"]+.005>=all_rows("baseline",p)["macro_dice"] for p in panels)}
        outcomes[rule]=checks
    eligible=[r for r, checks in outcomes.items() if all(checks.values())]
    selected=max(eligible,key=lambda r:(all_rows(r,"real")["first"],all_rows(r,"real")["macro_dice"])) if eligible else "baseline"
    write_json(out/"selection.json",{"rule":selected,"model":models[selected],"eligibility":outcomes,"seed":config["seed"],
               "fitted_models":{"quality":model,"pairwise":preference},
               "evaluation_sha256":sha256(Path(__file__)), "pairwise_code_sha256":sha256(Path(__file__).with_name("candidate_pairwise.py")),
               "segmenter_sha256":config["segmenter_sha256"],"detector_sha256":config["detector_sha256"],
               "protocol_sha256":sha256(out/"protocol.json"),"validation_only":True,
               "historical_max_mask_dice_delta":max_dice_error,"historical_label_mismatches":name_mismatch,
               "input_sha256":{p.name:sha256(p) for p in sorted(out.glob("*.jsonl"))}})
    for rule in models:
        print(rule,all_rows(rule,"real"),outcomes.get(rule))
    print("Selected",selected)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    evaluate(parser.parse_args().out)
