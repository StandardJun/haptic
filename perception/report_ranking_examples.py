"""Show a median recovered and a median lost validation target for the reported ordering."""

import argparse
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image
import torch

from perception.collect_candidate_ranking import OUT
from perception.camera import PinholeCamera
from perception.demo_projection import make_occluder
from perception.diagnose_liver_rgb import write_csv
from perception.dsad_data import LABELS, safe_path
from perception.evaluate_candidate_ranking import load_frames
from perception.evaluate_organ_detector import DSAD
from perception.organ_detector import FullFrameOrgans
from perception.projection import mesh_visibility
from perception.render_organ_rgb import load_mesh
from perception.report_organ_detector import read_csv
from perception.train_vision import write_json
from perception.validate_rgb_surface import OUT as SURFACE, ROOT, frozen_validation


def verify_surface_inputs(out):
    """Compare the actual selected binary masks to the masks used for canonical geometry."""
    lock, detector, _, _ = frozen_validation()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    pipeline = FullFrameOrgans(detector["detector"],lock["fixed_segmenter"],device,combine_class_evidence=True)
    selection = pipeline.load_ranking(out/"selection.json")
    previous = {r["sample"]:r for r in read_csv(SURFACE/"surfaces.csv")}
    results = []
    for scene in json.loads((ROOT/"manifest.json").read_text(encoding="utf-8"))["rows"]:
        if scene["split"]!="validation":
            continue
        name = scene["sample"]
        old = previous[name]
        with Image.open(ROOT/scene["rgb"]) as im:
            preds = pipeline.predict_ranked(im,selection)
        with Image.open(SURFACE/"masks"/(name+".png")) as im:
            old_mask = np.asarray(im)!=0
        new = preds[0] if preds else None
        mask = new["mask"] if new else np.zeros_like(old_mask)
        changed_pixels = int(np.count_nonzero(old_mask!=mask))
        changed_vertices = 0
        if changed_pixels:
            h,w = mask.shape
            with np.load(ROOT/scene["geometry"]) as geo:
                camera = PinholeCamera(w,h,geo["K"],geo["T_cw"])
            occluders = (make_occluder(camera),) if scene["occluded"] else ()
            vis = mesh_visibility(load_mesh(ROOT/scene["mesh"]),camera,occluders=occluders)
            with np.load(SURFACE/old["auto_region"]) as saved:
                old_region = saved["allowed_vertices"]
            if not np.array_equal(vis.project_mask(old_mask).allowed_vertices,old_region):
                raise ValueError("Archived contact candidate vertices differ from their own mask")
            changed_vertices = int(np.count_nonzero(vis.project_mask(mask).allowed_vertices!=old_region))
        old_probs = [float(old["p_"+label]) for label in LABELS]
        probs = new["probabilities"] if new else [.25]*4
        results.append({"sample":name,"different_pixels":changed_pixels,"different_vertices":changed_vertices,
                        "same_label":old["predicted_label"]==(new["label"] if new else "missing"),
                        "max_abs_prior_delta":float(np.max(np.abs(np.asarray(probs)-old_probs)))})
    if {r["sample"] for r in results}!=set(previous) or len(results)!=len(previous):
        raise ValueError("Incomplete canonical mask replay")
    write_csv(out/"canonical_inputs.csv",results)
    print("Canonical replay:",len(results),"frames,",sum(r["different_pixels"] for r in results),
          "changed mask pixels,",sum(r["different_vertices"] for r in results),
          "changed vertices, max prior delta",max(r["max_abs_prior_delta"] for r in results))


def report_examples(out):
    selected = json.loads((out/"selection.json").read_text(encoding="utf-8"))["rule"]
    if selected=="baseline":
        print("No alternate order was selected; no paired illustration.")
        return
    frames = load_frames(out/"real.jsonl")
    cases = {t["sample"]:(f,t) for f in frames for t in f["targets"]}
    records = {r["sample_id"]:r for r in load_frames(DSAD/"prepared/validation.jsonl")}
    changes = {"Recovered":[], "Lost":[]}
    for row in read_csv(out/"paired.csv"):
        if row["panel"]!="real" or row["rule"]!=selected or row["baseline_hit"]==row["top_hit"]:
            continue
        frame,t = cases[row["sample"]]
        index = int(row["chosen"])-1
        label = "Recovered" if row["top_hit"]=="True" else "Lost"
        changes[label].append((abs(t["ious"][index]-t["ious"][0]),t["sample"],index))
    shown = [(kind, sorted(v)[len(v)//2]) for kind,v in changes.items() if v]
    if not shown:
        return
    fig, axes = plt.subplots(1,len(shown),figsize=(5.8*len(shown),4.8),squeeze=False)
    manifest=[]
    colors=["white","#00cbef","#ffa900"]
    for ax,(kind,(_,name,index)) in zip(axes[0],shown,strict=True):
        frame,t=cases[name]
        with Image.open(safe_path(DSAD,records[name]["image_path"])) as im:
            ax.imshow(im.convert("RGB"))
        for box,color,style in zip([t["box"],frame["boxes"][0],frame["boxes"][index]],colors,["-","--","-."],strict=True):
            x,y,right,bottom=box
            ax.add_patch(Rectangle((x,y),right-x,bottom-y,fill=False,color=color,ls=style,lw=2))
        ax.set(xlabel="Image x (px)",ylabel="Image y (px)",
               title=f"{kind}: {t['organ'].replace('_',' ')} (surgery {frame['subject']})\nBox IoU {t['ious'][0]:.2f} to {t['ious'][index]:.2f}")
        manifest.append(dict(outcome=kind,sample=name,source=records[name]["image_path"],old_iou=t["ious"][0],
                             new_iou=t["ious"][index],old_box=frame["boxes"][0],new_box=frame["boxes"][index],
                             gt=t["box"],new_rank_was=index+1))
    handles=[Line2D([0],[0],color=c,ls=s,lw=2,label=l) for c,s,l in zip(colors,["-","--","-."],
             ["Annotated target","Original first","New first"],strict=True)]
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,.072),ncol=3,facecolor="#303943",labelcolor="white",framealpha=1)
    fig.text(.5,.024,"DSAD: Carstens et al. (CC BY 4.0). HAPTIC box overlays. One median absolute-IoU change per outcome.",ha="center",fontsize=8)
    fig.tight_layout(rect=(0,.15,1,.96))
    fig.savefig(out/"paired_examples.png",dpi=150)
    plt.close(fig)
    write_json(out/"example_cases.json",manifest)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    root=parser.parse_args().out
    report_examples(root)
    verify_surface_inputs(root)
