"""Illustrate representative stable miss/gain transitions for the selected validation proposal policy."""

import json
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image
import numpy as np
import torch

from perception.collect_proposal_geometry import OUT
from perception.collect_candidate_ranking import OUT as RANK
from perception.diagnose_liver_rgb import write_csv
from perception.evaluate_candidate_ranking import load_frames
from perception.evaluate_organ_detector import DSAD, box_iou
from perception.dsad_data import safe_path
from perception.proposal_geometry import METHODS, predict_proposals, shortlist
from perception.organ_detector import FullFrameOrgans
from perception.report_organ_detector import read_csv
from perception.train_vision import write_json
from perception.validate_rgb_surface import ROOT, frozen_validation
from perception.vision_cache import sha256


def verify_canonical():
    """Replay the public RGB pipeline on the original 160 contact-validation views."""
    config=json.loads((OUT/"selection.json").read_text("utf-8"))
    method=config["method"]
    lock,dense,_,_=frozen_validation()
    device="cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    model=FullFrameOrgans(dense["detector"],lock["fixed_segmenter"],device,combine_class_evidence=True)
    selection=model.load_ranking(RANK/"selection.json")
    aux=None
    if METHODS[method][1]!="off":
        path=lock["candidates"]["faster_rcnn"]["detector"]
        if sha256(path)!=config["auxiliary_sha256"]:
            raise ValueError("Different auxiliary checkpoint")
        aux=FullFrameOrgans(path,lock["fixed_segmenter"],device)
    stored={r["frame"]:r for r in load_frames(OUT/"canonical_background.jsonl") if r["panel"]=="sim"}
    rows=[]
    def timed(fn):
        if device=="cuda":
            torch.cuda.synchronize()
        start=perf_counter()
        value=fn()
        if device=="cuda":
            torch.cuda.synchronize()
        return value,1000*(perf_counter()-start)
    for scene in json.loads((ROOT/"manifest.json").read_text("utf-8"))["rows"]:
        if scene["split"]!="validation":
            continue
        name=scene["sample"]
        with Image.open(ROOT/scene["rgb"]) as im:
            im=im.convert("RGB")
            if len(rows)%2==0:
                old_preds,baseline_ms=timed(lambda:model.predict_ranked(im,selection))
                preds,policy_ms=timed(lambda:predict_proposals(im,model,selection,aux,method))
            else:
                preds,policy_ms=timed(lambda:predict_proposals(im,model,selection,aux,method))
                old_preds,baseline_ms=timed(lambda:model.predict_ranked(im,selection))
            old=old_preds[0]
        record=stored.pop(name)
        expected=shortlist(record["primary"],record["auxiliary"],method)
        if [tuple(p["box"]) for p in preds]!=[tuple(b) for _,_,b in expected]:
            raise ValueError("Offline and live geometry differ")
        top=preds[0]
        rows.append(dict(sample=name,baseline_ms=baseline_ms,policy_ms=policy_ms,
                         different_mask_pixels=int(np.count_nonzero(old["mask"]!=top["mask"])),
                         same_label=old["label"]==top["label"],
                         max_prior_delta=float(np.max(np.abs(np.array(old["probabilities"])-top["probabilities"])))))
    if stored or len(rows)!=160:
        raise ValueError("Incomplete canonical replay")
    write_csv(OUT/"canonical_replay.csv",rows)
    write_json(OUT/"timing.json",dict(device=torch.cuda.get_device_name() if device=="cuda" else "cpu",
               cpu_threads=torch.get_num_threads(),excluded_warmup=8,measured=len(rows)-8,
               scope="canonical RGB-only batch 1; excludes image decode and checkpoint load; alternating order",
               percentiles=[50,90],milliseconds={key:np.percentile([r[key] for r in rows[8:]],[50,90]).tolist()
                                                for key in ("baseline_ms","policy_ms")}))
    print("Canonical replay:",len(rows),"frames;",sum(r["different_mask_pixels"] for r in rows),
          "different mask pixels; max probability delta",max(r["max_prior_delta"] for r in rows))


def report():
    selected=json.loads((OUT/"selection.json").read_text("utf-8"))["method"]
    if selected=="ranked":
        return
    raw=load_frames(OUT/"real.jsonl")
    frames={t["sample"]:(f,t) for f in raw for t in f["targets"]}
    records={r["sample_id"]:r for r in load_frames(DSAD/"prepared/validation.jsonl")}
    small={r["sample"] for r in read_csv(OUT/"miss_pool.csv") if r["small"]=="True"}
    base={}
    changes=[]
    for r in read_csv(OUT/"paired.csv"):
        if r["panel"]!="real":
            continue
        name=r["sample"]
        if r["method"]=="ranked":
            base[name]=float(r["best_iou"])
        if r["method"]==selected and r["old_any"]!=r["any_hit"]:
            changes.append((abs(float(r["best_iou"])-base[name]),name,r["organ"],r["any_hit"]=="True"))
    panels=[("Recovered ureter",lambda name,o,g:g and o=="ureter"),
            ("Recovered small target",lambda name,o,g:g and name in small and o!="ureter"),
            ("Lost target",lambda name,o,g:not g)]
    chosen=[]
    for kind,include in panels:
        group=sorted(item for item in changes if include(*item[1:]))
        if group:
            chosen.append((kind,group[len(group)//2][1]))
    if not chosen:
        return
    fig,axes=plt.subplots(1,len(chosen),figsize=(5.2*len(chosen),5.1),squeeze=False)
    colors=["white","#00cbed","#ffc04c"]
    styles=["-","--","-."]
    cases=[]
    for ax,(kind,name) in zip(axes[0],chosen,strict=True):
        f,t=frames[name]
        gt=t["box"]
        p=f["primary"]
        prev=shortlist(p,f["auxiliary"],"ranked")
        new=shortlist(p,f["auxiliary"],selected)
        def best(pool):
            return max((r[2] for r in pool),key=lambda b:box_iou(gt,b),default=None)
        old_box,new_box=best(prev),best(new)
        with Image.open(safe_path(DSAD,records[name]["image_path"])) as im:
            ax.imshow(im.convert("RGB"))
        for box,color,ls in zip((gt,old_box,new_box),colors,styles,strict=True):
            if box:
                x,y,right,bottom=box
                ax.add_patch(Rectangle((x,y),right-x,bottom-y,fill=False,color=color,linewidth=1.7,ls=ls))
        after=box_iou(gt,new_box) if new_box else 0.
        title=kind if kind=="Recovered ureter" else f"{kind} ({t['organ'].replace('_',' ')})"
        ax.set(xlabel="Image x (px)",ylabel="Image y (px)",
               title=f"{title}\nBest box IoU {base[name]:.2f} to {after:.2f}")
        cases.append(dict(outcome=kind,sample=name,image=records[name]["image_path"],old_box=old_box,
                          new_box=new_box,old_iou=base[name],new_iou=after,output_boxes=[r[2] for r in new]))
    handles=[Line2D([0],[0],color=c,ls=s,label=k) for c,s,k in zip(colors,styles,
             ["Annotated target","Best original proposal","Best new proposal"],strict=True)]
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,.065),ncol=3,facecolor="#303943",labelcolor="white")
    fig.text(.5,.022,"DSAD: Carstens et al., CC BY 4.0. HAPTIC overlays. Median absolute change in best IoU within each group.",ha="center",fontsize=8)
    fig.subplots_adjust(left=.055,right=.992,bottom=.24,top=.83,wspace=.19)
    fig.savefig(OUT/"examples.png",dpi=145,bbox_inches="tight",pad_inches=.12)
    plt.close(fig)
    write_json(OUT/"examples.json",cases)


if __name__=="__main__":
    report()
    verify_canonical()
