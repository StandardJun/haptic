"""Freeze automatic organ pipelines on validation, then evaluate on independent surgeries and meshes."""

import argparse
from itertools import chain
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from perception.adaptation_data import backgrounds, read_manifest, verify_sim_splits
from perception.amos_assets import ROOT
from perception.compare_dense_locators import BASELINE, PANELS, compare, plot_comparison, read_run
from perception.dense_locator import BACKBONES
from perception.diagnose_liver_rgb import write_csv
from perception.dsad_data import DSADROIDataset, LABELS, audit_records
from perception.evaluate_offset_organs import offset_frames
from perception.evaluate_organ_detector import ADAPTED, DSAD, SEED, metrics, native_dice, real_frames, score_predictions, sim_frames
from perception.evaluate_organ_rgb import BASE, CONTROLS, checkpoint
from perception.organ_detector import FullFrameOrgans, box_batch, restore_mask, segment_boxes
from perception.train_dense_locator import OUT
from perception.train_vision import write_json
from perception.vision_cache import sha256
from perception.vision_data import VisionDataset

FINAL = OUT/"final_comparison"
ROI_RUNS = (*CONTROLS, *(f"{name}_joint_seed0" for name in BACKBONES))
DIRS = {"faster_rcnn_binary":BASELINE.parent/"seed311", "faster_rcnn":BASELINE, **{k:OUT/k for k in BACKBONES}}
FROZEN_ROI = ADAPTED/"segformer_b0_joint_seed0_mask_refined_half"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def roi_protocol():
    template = yaml.safe_load((BASE/"segformer_b0_joint_seed0"/"config.yaml").read_text())
    rows, files = [], {}
    for name in ROI_RUNS:
        path = BASE/name
        cfg = yaml.safe_load((path/"config.yaml").read_text())
        result = read_json(path/"summary.json")
        if (not result["eligible_for_comparison"] or result["test_accessed"] or
                any(cfg[k]!=v for k,v in template.items() if k not in ("model","task","out","data_cache"))):
            raise ValueError(f"Different or incomplete ROI training protocol for {name}")
        for split in ("train","validation"):
            expected = read_json(Path(template["data_cache"])/split/"cache.json")
            actual = read_json(Path(cfg["data_cache"])/split/"cache.json")
            if actual["files"]!=expected["files"] or actual["signature"]["manifest_sha256"]!=expected["signature"]["manifest_sha256"]:
                raise ValueError("Different training pixels or masks")
        files[name] = sha256(path/"best.pt")
        score = result["best_validation"]
        rows.append({"model":name,"best_epoch":result["best_epoch"],"epochs":result["epochs_completed"],
                     "class_f1":score["macro_f1"],"roi_mask_dice":score.get("dice_macro_class")})
    return rows, files


def freeze(out):
    out.mkdir(parents=True,exist_ok=True)
    compare(OUT,out,include_all=True)
    selected = read_json(out/"selection.json")["candidate"] or "faster_rcnn"
    _, reference = read_run(BASELINE,OUT/"faster_rcnn_offset")
    table, variants, configs = [], [], {}
    unchanged = ("box","target","auto_box","auto_score","auto_dice","matched_rank_at_3",
                 "matched_dice_at_3","oracle_label","oracle_dice","subject")
    for name,path in DIRS.items():
        offset = {"faster_rcnn_binary":OUT/"faster_rcnn_binary_offset","faster_rcnn":OUT/"faster_rcnn_offset"}.get(name,path/"offset")
        before, panels = read_run(path,offset)
        combine = False
        if name in BACKBONES:
            training = read_json(path/"config.json")
            reference_config = read_json(OUT/"segformer_b0"/"config.json")
            if any(training[k]!=v for k,v in reference_config.items() if k not in ("init","init_sha256","backbone")):
                raise ValueError(f"Full-frame training protocol differs for {name}")
            roi_parent = BASE/f"{name}_joint_seed0"
            completed = read_json(roi_parent/"summary.json")
            if not completed["eligible_for_comparison"] or training["init_sha256"]!=sha256(roi_parent/"best.pt"):
                raise ValueError(f"Full-frame training used the wrong ROI checkpoint for {name}")
            folder = path/"combined"
            for part in ("validation","offset"):
                config = read_json(folder/part/"config.json")
                if not config["combine_class_evidence"] or config["segmenter_sha256"]!=sha256(FROZEN_ROI/"best.pt"):
                    raise ValueError("Wrong class evidence or ROI network")
            after, fused = read_run(path,folder/"offset",validation=folder/"validation")
            if before.keys()!=after.keys() or any(any(row[f]!=after[k][f] for f in unchanged) for k,row in before.items()):
                raise ValueError(f"Unpaired evidence comparison for {name}")
            combine = all(fused[p][m]>=max(reference[p][m], panels[p][m]) for p in PANELS for m in ("auto_f1","joint_f1"))
            variants.extend({"model":name,"panel":p,"roi_f1":panels[p]["auto_f1"],"fused_f1":fused[p]["auto_f1"],
                             "roi_joint_f1":panels[p]["joint_f1"],"fused_joint_f1":fused[p]["joint_f1"],
                             "selected_fusion":combine} for p in PANELS)
            if combine:
                panels = fused
        table.extend({"model":name,"panel":p,**{k:v for k,v in panels[p].items() if k!="by_class"}} for p in PANELS)
        configs[name] = {"detector":str(path/"detector.pt"),"sha256":sha256(path/"detector.pt"),"fused":combine}
    roi_rows, roi_hashes = roi_protocol()
    write_csv(out/"roi_validation.csv",roi_rows)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    roi_models = {name:checkpoint(BASE/name,device)[0] for name in ROI_RUNS}
    render_rows = [row for image,ann,meta in sim_frames(ROOT/"rendered","sim")
                   for row in roi_predictions(roi_models,image,ann,meta,device)]
    if len(render_rows)!=160*len(ROI_RUNS):
        raise ValueError("Incomplete simulated ROI validation panel")
    write_csv(out/"roi_sim_validation.csv",roi_metrics(render_rows,panels=("sim",)))
    write_csv(out/"fusion_validation.csv",variants)
    write_csv(out/"validation.csv",table)
    lock = {"selected":selected,"candidates":configs,"roi_controls":roi_hashes,"fixed_segmenter":str(FROZEN_ROI),
            "fixed_segmenter_sha256":sha256(FROZEN_ROI/"best.pt"),"validation_sha256":sha256(out/"validation.csv"),
            "box_iou":.5,"score_threshold":.30,"max_candidates":3,"test_used_for_selection":False}
    lock_path = out/"frozen.json"
    if lock_path.exists() and read_json(lock_path)!=lock:
        raise ValueError("Refusing to replace a frozen protocol with another model selection")
    write_json(lock_path,lock)
    return lock


@torch.inference_mode()
def roi_predictions(models,image,annotations,frame,device):
    inputs, transforms = box_batch(image,[ann["box"] for ann,_ in annotations],device)
    for name,model in models.items():
        outputs = model(inputs)
        if any(t is not None and not torch.isfinite(t).all() for t in outputs.values()):
            raise ValueError(f"Non-finite held-out prediction for {name}")
        labels = outputs["class_logits"].argmax(1).tolist()
        masks = outputs["mask_logits"]
        if masks is not None:
            masks = (masks[:,0]>=0).cpu().numpy()
        for i,(ann,truth) in enumerate(annotations):
            dice = native_dice(restore_mask(masks[i],transforms[i]),truth) if masks is not None else None
            yield {"model":name,"panel":frame["panel"],"sample":ann["sample"],"subject":frame["subject"],
                   "background":frame["background"],"target":ann["target"],"predicted":LABELS[labels[i]],"native_dice":dice}


def roi_metrics(rows, *, panels=PANELS):
    table = []
    for name in ROI_RUNS:
        for panel in panels:
            group = [r for r in rows if r["model"]==name and r["panel"]==panel]
            f1, dice = [], []
            for label in LABELS:
                positive = [r for r in group if r["target"]==label]
                pred = [r for r in group if r["predicted"]==label]
                f1.append(2*sum(r["target"]==label for r in pred)/(len(positive)+len(pred)))
                if positive[0]["native_dice"] is not None:
                    dice.append(np.mean([r["native_dice"] for r in positive]))
            table.append({"model":name,"panel":panel,"targets":len(group),"macro_f1":np.mean(f1),
                          "native_mask_dice":np.mean(dice) if dice else None})
    return table


def paired_recall(rows, selected):
    rng = np.random.default_rng(SEED)
    output = []
    for panel in PANELS:
        def index(name):
            return {(r["sample"],r["background"]):(r["subject"],int(r["located"])) for r in rows[name] if r["panel"]==panel}
        reference,current = index("faster_rcnn"),index(selected)
        if reference.keys()!=current.keys() or any(ref[0]!=current[k][0] for k,ref in reference.items()):
            raise ValueError("Unpaired observations in final recall comparison")
        per_subject = {}
        for k,(person,ref) in reference.items():
            per_subject.setdefault(person,[]).append(current[k][1]-ref)
        changes = np.array([sum(x) for x in per_subject.values()])
        counts = np.array([len(x) for x in per_subject.values()])
        draw = rng.integers(len(counts),size=(10000,len(counts)))
        lower,upper = np.quantile(changes[draw].sum(1)/counts[draw].sum(1),[.025,.975])
        output.append({"panel":panel,"subjects":len(counts),"targets":len(reference),"delta":changes.sum()/counts.sum(),
                       "cluster_bootstrap_low":lower,"cluster_bootstrap_high":upper,"draws":len(draw)})
    return output


def heldout(out):
    lock = read_json(out/"frozen.json")
    if set(lock["candidates"])!=set(DIRS) or lock["test_used_for_selection"] or sha256(out/"validation.csv")!=lock["validation_sha256"]:
        raise ValueError("Missing frozen candidates or validation provenance")
    stop = out/"test"
    stop.mkdir(parents=True,exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    models = {}
    for name,cfg in lock["candidates"].items():
        if sha256(cfg["detector"])!=cfg["sha256"]:
            raise ValueError(f"Checkpoint changed for {name}")
        net = FullFrameOrgans(cfg["detector"],lock["fixed_segmenter"],device,combine_class_evidence=cfg["fused"])
        if net.segmenter_sha!=lock["fixed_segmenter_sha256"]:
            raise ValueError("Frozen ROI weights changed")
        models[name]=net
    controls = {}
    for name,digest in lock["roi_controls"].items():
        model,_,loaded_sha = checkpoint(BASE/name,device)
        if loaded_sha!=digest:
            raise ValueError("ROI control checkpoint changed")
        controls[name] = model
    test = DSADROIDataset(DSAD,"test")
    audit = audit_records([r for split in ("train","validation") for r in DSADROIDataset(DSAD,split).records]+test.records)
    train = read_manifest(ROOT/"rendered_train")
    standard, novel = ROOT/"rendered_test", ROOT/"rendered_test_novel_views"
    for path in (standard,novel):
        verify_sim_splits(train,read_manifest(path),evaluation_split="test")
    donors = backgrounds(VisionDataset(DSAD,"test",512),2,SEED)
    n = len(read_manifest(standard)["rows"])
    counts = dict(real=len(test),sim=n,novel=n,full_background=n*len(donors),offset=n*2)
    metadata = {"selection_sha256":sha256(out/"frozen.json"),"test_manifest_sha256":sha256(DSAD/"prepared"/"test.jsonl"),
                "rendered_manifest_sha256":{p.name:sha256(p/"manifest.json") for p in (standard,novel)},
                "test_backgrounds":[d for d,_ in donors],"split_audit":audit,"expected_targets":counts,
                "amos_test_subjects":train["source"]["splits"]["test"]}
    if (stop/"protocol.json").exists() and read_json(stop/"protocol.json")!=json.loads(json.dumps(metadata)):
        raise ValueError("Different protocol in the held-out results directory")
    write_json(stop/"protocol.json",metadata)
    rows = {name:[] for name in models}
    roi_rows = []
    streams = (real_frames(test),sim_frames(standard,"sim",donors,split="test"),
               sim_frames(novel,"novel",split="test"),offset_frames(split="test",donors=donors))
    for i,(image,annotations,frame) in enumerate(chain.from_iterable(streams),1):
        oracle = segment_boxes(next(iter(models.values())).segmenter,image,[r["box"] for r,_ in annotations],device)
        for name,net in models.items():
            predicted = net.predict(image)
            scored,_ = score_predictions(predicted,oracle,annotations,frame)
            rows[name].extend(scored)
        roi_rows.extend(roi_predictions(controls,image,annotations,frame,device))
        if i%500==0:
            print("Held-out frames",i,flush=True)
    table,classes,subjects = [],[],[]
    for name,records in rows.items():
        for p in PANELS:
            group = [r for r in records if r["panel"]==p]
            if len({(r["sample"],r["background"]) for r in group})!=len(group) or len(group)!=counts[p]:
                raise ValueError("Incomplete or duplicated final panel")
            m = metrics(group)
            table.append({"model":name,"panel":p,**{k:v for k,v in m.items() if k!="by_class"}})
            classes.extend({"model":name,"panel":p,"organ":k,**scores} for k,scores in m["by_class"].items())
            for subject in sorted({r["subject"] for r in group}):
                sub = [r for r in group if r["subject"]==subject]
                subjects.append({"model":name,"panel":p,"subject":subject,"targets":len(sub),
                                 "top1_hits":sum(r["located"] for r in sub),"top3_hits":sum(r["matched_rank_at_3"]>0 for r in sub)})
        write_csv(stop/f"{name}_paired.csv",records)
    write_csv(stop/"roi_paired.csv",roi_rows)
    write_csv(stop/"roi_controls.csv",roi_metrics(roi_rows))
    write_csv(stop/"by_class.csv",classes)
    write_csv(stop/"by_subject.csv",subjects)
    write_csv(stop/"selected_paired_recall.csv",paired_recall(rows,lock["selected"]))
    write_csv(stop/"comparison.csv",table)
    plot_comparison(table,stop/"comparison.png")
    write_json(stop/"completed.json",{"selected_before_test":lock["selected"],"frozen_sha256":metadata["selection_sha256"],
               "models":list(models),"roi_controls":list(controls),"targets_per_model":sum(counts.values()),"panels":counts})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","test"))
    parser.add_argument("--out",type=Path,default=FINAL)
    args = parser.parse_args()
    if args.stage=="freeze":
        freeze(args.out)
    else:
        heldout(args.out)
