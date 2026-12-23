"""Verify paired validation inputs and compare learned RGB localizers on actual and rendered frames."""

import argparse
from ast import literal_eval
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from perception.dense_locator import BACKBONES
from perception.diagnose_liver_rgb import write_csv
from perception.report_organ_detector import read_csv
from perception.train_dense_locator import OUT
from perception.train_vision import write_json
from perception.vision_cache import sha256

BASELINE = Path("results/perception_detection/structure_seed311")
PANELS = ("real","sim","novel","full_background","offset")


def key(row):
    return row["panel"], row["sample"], row["background"]


def read_run(root, offset, *, validation=None):
    index, scores = {}, {}
    digest = sha256(root/"detector.pt")
    for directory in (validation or root/"validation",offset):
        config = json.loads((directory/"config.json").read_text())
        if config["test_accessed"] or config["detector_sha256"] != digest:
            raise ValueError(f"Unverified checkpoint or split at {directory}")
        summary = json.loads((directory/"summary.json").read_text())
        if summary.get("archived_oracle_label_differences"):
            raise ValueError("Frozen segmenter no longer reproduces the reference")
        scores.update(summary["panels"])
        for row in read_csv(directory/"paired.csv"):
            if key(row) in index:
                raise ValueError(f"Duplicate evaluation row {key(row)}")
            index[key(row)] = row
    if {k:v["targets"] for k,v in scores.items()} != dict(zip(PANELS,(1978,160,160,1280,320))):
        raise ValueError("Evaluation set incomplete")
    return index, scores


def box_area(row):
    x,y,r,b = literal_eval(row["box"])
    return (r-x)*(b-y)


def plot_comparison(table, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    styles = {"faster_rcnn_binary": ("Faster R-CNN (binary)","#abb2bf"),
              "faster_rcnn": ("Faster R-CNN (11)","#526074"),
              "segformer_b0": ("SegFormer-B0","#00747d"),
              "mobilenetv4_unet": ("MobileNetV4 + U-Net","#bd571f"),
              "deeplabv3_resnet50": ("DeepLabv3-ResNet50","#7749a0")}
    names = list(dict.fromkeys(r["model"] for r in table))
    scene_names = ("DSAD real","AMOS standard","New camera","Tissue background","Smaller, off-centre")
    fig, axes = plt.subplots(1,2,figsize=(9.5,4.2),sharey=True)
    for ax,metric,title in zip(axes, ("top1_recall","auto_dice"), ("Top-1 box recall (IoU ≥ 0.50)","Full-frame mask Dice (class mean)")):
        for i,name in enumerate(names):
            label,color = styles[name]
            values = {r["panel"]:r[metric] for r in table if r["model"]==name}
            y = np.arange(len(PANELS))+(i-(len(names)-1)/2)*.14
            ax.scatter([100*values[p] for p in PANELS],y,s=38,color=color,label=label)
        ax.set_xlim(0,103)
        ax.set_xlabel("Percent")
        ax.set_title(title,fontsize=11)
        ax.set_yticks(range(len(PANELS)),scene_names)
        ax.set_axisbelow(True)
        ax.grid(axis="x",alpha=.25)
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=3,frameon=False)
    fig.tight_layout(rect=(0,.15,1,1))
    fig.savefig(path,dpi=150)
    plt.close(fig)


def compare(out, report_dir=None, *, include_all=False):
    report_dir = report_dir or out
    report_dir.mkdir(parents=True, exist_ok=True)
    reference, baseline = read_run(BASELINE,out/"faster_rcnn_offset")
    protocol = json.loads((BASELINE/"validation"/"config.json").read_text())
    groups = defaultdict(list)
    for idx,r in reference.items():
        groups[r["panel"],"subject",r["subject"]].append(idx)
        groups[r["panel"],"class",r["target"]].append(idx)
    for panel in PANELS:
        keys = sorted((k for k in reference if k[0]==panel), key=lambda k:(box_area(reference[k]),k))
        for i,chunk in enumerate(np.array_split(np.arange(len(keys)),4), 1):
            groups[panel,"area_quartile",str(i)] = [keys[j] for j in chunk]
    table, detailed, eligible = [], [], []
    oracle = ("target","subject","organ","box","oracle_label","oracle_roi")
    simple_offset = out/"faster_rcnn_binary_offset"
    models = ("faster_rcnn_binary","faster_rcnn",*BACKBONES) if include_all else ("faster_rcnn",*BACKBONES[:2])
    for name in models:
        if name=="faster_rcnn":
            index, panels = reference, baseline
        elif name=="faster_rcnn_binary":
            index, panels = read_run(BASELINE.parent/"seed311",simple_offset)
        else:
            index, panels = read_run(out/name,out/name/"offset")
            config = json.loads((out/name/"validation"/"config.json").read_text())
            shared = ("segmenter_sha256","real_manifest_sha256","sim_manifests_sha256","backgrounds","match_iou")
            if any(config[k]!=protocol[k] for k in shared):
                raise ValueError(f"Changed paired evaluation protocol for {name}")
            training = json.loads((out/name/"config.json").read_text())
            for field in ("subject","image_pixel_sha256"):
                donors = {d[field] for d in training["background_donors"]}
                if donors.intersection(d[field] for d in protocol["backgrounds"]):
                    raise ValueError("Overlapping training and validation tissue donors")
        if reference.keys()!=index.keys() or any(
            any(index[k][f]!=r[f] for f in oracle) or abs(float(index[k]["oracle_dice"])-float(r["oracle_dice"]))>1e-6
            for k,r in reference.items()
        ):
            raise ValueError(f"Ground-truth annotation or oracle changed for {name}")
        for panel in PANELS:
            s = panels[panel]
            table.append({"model":name,"panel":panel,**{k:v for k,v in s.items() if k!="by_class"}})
        for (panel,axis,group),keys in groups.items():
            hits = sum(index[k]["located"]=="True" for k in keys)
            gained = sum(reference[k]["located"]=="False" and index[k]["located"]=="True" for k in keys)
            lost = sum(reference[k]["located"]=="True" and index[k]["located"]=="False" for k in keys)
            detailed.append({"model":name,"panel":panel,"grouping":axis,"group":group,"targets":len(keys),
                             "hits":hits,"recall":hits/len(keys),"gained_vs_faster_rcnn":gained,"lost_vs_faster_rcnn":lost,
                             "correct_label_and_box":sum(index[k]["located"]=="True" and index[k]["auto_label"]==index[k]["target"] for k in keys)})
        hard = ("real","full_background","offset")
        if (name in BACKBONES and all(panels[p][m]>baseline[p][m] for p in hard for m in ("top1_recall","auto_dice"))
                and all(panels[p]["top1_recall"]>=baseline[p]["top1_recall"] for p in ("sim","novel"))):
            eligible.append((min(panels[p]["top1_recall"] for p in hard),name))
    write_csv(report_dir/"comparison.csv",table)
    write_csv(report_dir/"paired_subgroups.csv",detailed)
    plot_comparison(table,report_dir/"comparison.png")
    write_json(report_dir/"selection.json", {"reference":str(BASELINE),
        "criteria":"strictly improve top-1 recall and macro mask Dice on real, replaced backgrounds and offset renders; retain canonical and novel top-1 recall",
        "ranking":"largest minimum top-1 recall across real, replaced backgrounds and offset",
        "eligible":[name for _,name in sorted(eligible,reverse=True)],"candidate":max(eligible)[1] if eligible else None,
        "test_accessed":False})


def compare_class_evidence(out):
    name = json.loads((out/"selection.json").read_text())["candidate"]
    if name is None:
        raise ValueError("Full-frame class evidence requires a selected localization model")
    model = out/name
    old_rows, original = read_run(model,model/"offset")
    combined_dir = model/"combined"
    new_rows, combined = read_run(model,combined_dir/"offset",validation=combined_dir/"validation")
    _, baseline = read_run(BASELINE,out/"faster_rcnn_offset")
    for folder in ("offset","validation"):
        config = json.loads((combined_dir/folder/"config.json").read_text())
        if not config["combine_class_evidence"]:
            raise ValueError("Combined evaluation must actually use both classifiers")
    fixed = ("box","auto_box","auto_roi","auto_score","auto_box_iou","located","candidates","matched_rank_at_3",
             "auto_dice","oracle_dice","oracle_label","matched_dice_at_3")
    if old_rows.keys()!=new_rows.keys() or any(any(row[k]!=new_rows[idx][k] for k in fixed) for idx,row in old_rows.items()):
        raise ValueError("The paired classification comparison changed a mask, score, box or target")
    table = []
    for p in PANELS:
        table.append({"panel":p,"targets":combined[p]["targets"],"box_top1":combined[p]["top1_recall"],
                      "mask_dice":combined[p]["auto_dice"],"faster_rcnn_f1":baseline[p]["auto_f1"],
                      "roi_f1":original[p]["auto_f1"],"combined_f1":combined[p]["auto_f1"],
                      "roi_joint_f1":original[p]["joint_f1"],"combined_joint_f1":combined[p]["joint_f1"]})
    write_csv(out/"class_evidence.csv",table)
    accepted = all(combined[p][m]>=max(baseline[p][m],original[p][m]) for p in PANELS for m in ("auto_f1","joint_f1"))
    write_json(out/"class_evidence_selection.json",{"candidate":name,"combine_class_evidence":accepted,
        "rule":"retain only if class and joint macro-F1 meet or exceed the selected ROI-only and previous Faster R-CNN scores in every panel",
        "paired_targets_checked":len(new_rows),"detector_sha256":sha256(model/"detector.pt"),"test_accessed":False})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--class-evidence",action="store_true")
    args=parser.parse_args()
    compare(args.out)
    if args.class_evidence:
        compare_class_evidence(args.out)
