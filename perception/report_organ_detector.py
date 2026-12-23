"""Paired camera/occlusion diagnostics for pancreas, with example native-frame detections."""

import argparse
from ast import literal_eval
from collections import Counter
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np
from PIL import Image

from perception.adaptation_data import read_manifest
from perception.diagnose_liver_rgb import write_csv
from perception.dsad_data import DSADROIDataset, decode_target_mask, target_bbox, safe_path
from perception.evaluate_organ_detector import ADAPTED, ROOT, OUT, box_iou, MATCH_IOU
from perception.train_vision import write_json
from perception.vision_cache import sha256


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def paired_conditions(cases):
    index = {(r["subject"], r["view"], r["light"], r["occluded"]): r for r in cases}
    pairs = []
    settings = (("view", 1, "0", "1"), ("light", 2, "front", "side"), ("occluded", 3, "False", "True"))
    for factor, axis, first, second in settings:
        for key, a in index.items():
            if key[axis] != first:
                continue
            other = list(key)
            other[axis] = second
            b = index[tuple(other)]
            pairs.append({"factor": factor, "first": a["sample"], "second": b["sample"],
                          "oracle_first": a["oracle_label"], "oracle_second": b["oracle_label"],
                          "auto_first": a["auto_label"], "auto_second": b["auto_label"],
                          "box_iou_first": a["auto_box_iou"], "box_iou_second": b["auto_box_iou"]})
    return pairs


def constant_box_control(rows):
    """Estimate one normalized box per domain from training annotations, without seeing validation RGB."""
    real = DSADROIDataset(split="train").records
    real_boxes = [np.array(r["target_bbox_xyxy"])/np.tile((r["width"],r["height"]),2) for r in real]
    sim_boxes = []
    path = ROOT/"rendered_train"
    for r in read_manifest(path)["rows"]:
        with Image.open(path/r["mask"]) as im:
            sim_boxes.append(np.array(target_bbox(np.asarray(im)!=0))/np.tile(im.size,2))
    priors = {"real": np.median(real_boxes,axis=0), "sim": np.median(sim_boxes,axis=0)}
    dimensions = {r["sample_id"]:(r["width"],r["height"]) for r in DSADROIDataset(split="validation").records}
    for panel, folder in (("sim","rendered"),("novel","rendered_novel_views")):
        r = next(r for r in read_manifest(ROOT/folder)["rows"] if r["split"]=="validation")
        with Image.open(ROOT/folder/r["rgb"]) as im:
            dimensions[panel] = im.size
    hits = Counter()
    totals = Counter()
    for r in rows:
        p = r["panel"]
        size = dimensions[r["sample"]] if p=="real" else dimensions["novel" if p=="novel" else "sim"]
        fixed = priors["real" if p=="real" else "sim"] * np.tile(size,2)
        hits[p] += box_iou(fixed, literal_eval(r["box"])) >= MATCH_IOU
        totals[p] += 1
    return {"normalized_training_median": {k:v.tolist() for k,v in priors.items()},
            "panels": {p:{"hits":int(hits[p]),"targets":n,"recall":hits[p]/n} for p,n in totals.items()}}


def example_plot(path, cases):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.lines import Line2D

    # Illustrate a paired view-dependent error, selecting by the historical oracle prediction only.
    clear = {(r["subject"],r["view"]): r["oracle_label"] for r in cases if r["occluded"]=="False" and r["light"]=="front"}
    subjects = sorted({r["subject"] for r in cases})
    subject = next((s for s in subjects if clear[s,"0"]=="other" and clear[s,"1"]=="pancreas"), subjects[0])
    metadata = {r["sample"]:r for r in read_manifest(ROOT/"rendered")["rows"]}
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 7.8))
    for ax, (view, occ) in zip(axes.flat, product(("0","1"), ("False","True"))):
        r, = [s for s in cases if (s["subject"], s["view"], s["light"], s["occluded"]) == (subject,view,"front",occ)]
        src = metadata[r["sample"]]
        with Image.open(ROOT/"rendered"/src["rgb"]) as image:
            ax.imshow(image)
        with Image.open(ROOT/"rendered"/src["mask"]) as im:
            ax.contour(np.asarray(im)!=0, levels=[.5], colors=["white"], linewidths=.8)
        for field, color, style in (("box","#66f3d5","--"), ("auto_box","#ffbc5e","-")):
            if r[field]:
                x0,y0,x1,y1 = literal_eval(r[field])
                ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor=color,linestyle=style,linewidth=1.5))
        occlusion = "occluded" if occ == "True" else "clear"
        ax.set_title(f"View {view}, {occlusion}    |    IoU {float(r['auto_box_iou']):.2f}\n"
                     f"GT crop: {r['oracle_label']}   /   auto crop: {r['auto_label']}", fontsize=10)
        ax.set_axis_off()
    fig.suptitle(f"Same pancreas under two camera views | {subject} | front light", fontsize=14)
    legend = [Line2D([0],[0], color=c, linestyle=s, label=l) for c,s,l in
              (("#777777","-","Visible mask boundary (white on image)"),("#13a38b","--","Reference box"),("#dd882e","-","Detector top 1"))]
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(.5,.027), ncol=3, fontsize=8)
    fig.text(.5,.011,"AMOS shapes: Ji et al., CC BY-SA 4.0. HAPTIC renders and predictions.",ha="center",fontsize=7)
    fig.subplots_adjust(left=.025, right=.975, top=.86, bottom=.10, hspace=.32, wspace=.12)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def real_example(out, rows):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    missed = sorted((r for r in rows if r["panel"]=="real" and r["target"]=="pancreas" and
                     r["oracle_label"]=="pancreas" and r["detection_state"]=="below_iou"),
                    key=lambda r:(float(r["auto_box_iou"]), r["sample"]))
    if not missed:
        return
    row = missed[len(missed)//2]
    ds = DSADROIDataset(split="validation")
    src = next(r for r in ds.records if r["sample_id"]==row["sample"])
    with Image.open(safe_path(ds.root,src["image_path"])) as im:
        rgb = im.convert("RGB")
    with Image.open(safe_path(ds.root,src["mask_path"])) as im:
        truth,_ = decode_target_mask(im)
    fig, ax = plt.subplots(figsize=(7.2,6.3))
    ax.imshow(rgb)
    ax.contour(truth,levels=[.5],colors=["white"],linewidths=.8)
    for key,color,style,name in (("box","#66f3d5","--","Annotated pancreas"),("auto_box","#ffbc5e","-","Detector top 1")):
        x,y,r,b = literal_eval(row[key])
        ax.add_patch(Rectangle((x,y),r-x,b-y,fill=False,color=color,linestyle=style,linewidth=2,label=name))
    ax.legend(loc="lower right", fontsize=9)
    ax.set_axis_off()
    ax.set_title(f"DSAD {src['sample_id']}    |    Box IoU {float(row['auto_box_iou']):.2f}\n"
                 f"GT crop: pancreas    /    auto crop: {row['auto_label']}", fontsize=12)
    fig.text(.5,.02,"DSAD: Carstens et al., CC BY 4.0. Bounding boxes and contour added.",ha="center",fontsize=8)
    fig.subplots_adjust(left=.02, right=.98, bottom=.08, top=.88)
    fig.savefig(out/"real_pancreas_example.png",dpi=140)
    plt.close(fig)


def report(out):
    rows = read_csv(out/"paired.csv")
    cases = [r for r in rows if r["panel"]=="sim" and r["target"]=="pancreas"]
    panels = json.loads((out/"summary.json").read_text())["panels"]
    write_csv(out/"comparison.csv", [{"panel": p, **{k:v for k,v in m.items() if k!="by_class"}} for p,m in panels.items()])
    write_csv(out/"localization_by_organ.csv", [{"panel": p, "target": label, **scores}
              for p,m in panels.items() for label,scores in m["by_class"].items()])
    config = json.loads((out/"config.json").read_text())
    model_info = json.loads((ADAPTED/config["segmenter"]/"summary.json").read_text())
    parent = ADAPTED/model_info["parent"]
    if sha256(parent/"best.pt") != model_info["parent_sha256"]:
        raise ValueError("Wrong pre-correction classifier")
    raw = {r["sample"]:r["predicted"] for r in read_csv(parent/"predictions.csv") if r["panel"]=="sim" and r["target"]=="pancreas"}
    if set(raw) != {r["sample"] for r in cases}:
        raise ValueError("Frame mismatch in shape-head comparison")
    pairs = paired_conditions(cases)
    for r in cases:
        r["oracle_before_shape_correction"] = raw[r["sample"]]
    diagnostic = {}
    for outcome in ("pancreas","other"):
        sub = [r for r in cases if r["oracle_label"] == outcome]
        if sub:
            diagnostic[outcome] = {"n": len(sub), "median_oracle_native_dice": float(np.median([float(r["oracle_dice"]) for r in sub])),
                "before_shape_correction": dict(Counter(r["oracle_before_shape_correction"] for r in sub))}
    write_csv(out/"pancreas_controlled_pairs.csv", pairs)
    write_csv(out/"pancreas_original_40.csv", cases)
    write_json(out/"pancreas_diagnostics.json", diagnostic)
    write_json(out/"constant_box_control.json", constant_box_control(rows))
    proposals = json.loads((out/"proposals.json").read_text())
    sets = {}
    for panel in sorted({r["panel"] for r in rows}):
        frames = [r for r in proposals if r["panel"]==panel]
        hits = sum(int(r["matched_rank_at_3"])>0 for r in rows if r["panel"]==panel)
        count = sum(len(r["proposals"]) for r in frames)
        sets[panel] = {"frames": len(frames), "proposals": count, "matched_targets": hits,
                       "no_box_frames": sum(not r["proposals"] for r in frames),
                       "multiple_proposal_frames": sum(len(r["proposals"])>1 for r in frames),
                       "proposal_precision": hits/count if count and panel!="real" else None}
    write_json(out/"proposal_sets.json", sets)
    example_plot(out/"pancreas_examples.png", cases)
    real_example(out, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT/"validation")
    report(parser.parse_args().out)
