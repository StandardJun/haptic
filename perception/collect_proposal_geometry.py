"""Replay the two frozen locators on every validation RGB, before scoring proposal policies."""

import json
from pathlib import Path

import torch

from perception.adaptation_data import backgrounds
from perception.collect_candidate_ranking import OUT as RANK
from perception.dsad_data import DSADROIDataset
from perception.evaluate_candidate_ranking import load_frames
from perception.evaluate_offset_organs import offset_frames
from perception.evaluate_organ_detector import DSAD, SEED, native_dice, real_frames, sim_frames
from perception.organ_detector import FullFrameOrgans
from perception.proposal_geometry import METHODS, describe
from perception.train_vision import write_json
from perception.validate_rgb_surface import ROOT, frozen_validation
from perception.vision_cache import sha256
from perception.vision_data import VisionDataset

OUT = Path("results/perception_proposal_geometry")
GATE = ("Improve real one-to-one top3, including at least two of three surgeries; increase smallest-quartile "
        "top3 and do not reduce ureter top3. Preserve or improve real top1 and mean per-class mask Dice. "
        "No lower top1 or one-to-one top3 on any of the four synthetic panels. Canonical automatic native "
        "mask and class prior must come from the same original candidate. Maximise real matched top3, then "
        "real top1, then prefer one backbone, then listed order.")


def collect():
    rank_path = RANK/"selection.json"
    rank = json.loads(rank_path.read_text("utf-8"))
    protocol_path = RANK/"protocol.json"
    protocol = json.loads(protocol_path.read_text("utf-8"))
    lock, dense, _, _ = frozen_validation()
    aux = lock["candidates"]["faster_rcnn"]
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = FullFrameOrgans(dense["detector"],lock["fixed_segmenter"],device,combine_class_evidence=True)
    aux_model = FullFrameOrgans(aux["detector"],lock["fixed_segmenter"],device)
    model.load_ranking(rank_path)
    novel = ROOT.with_name("rendered_novel_views")
    if (rank["rule"] != "guarded_quality" or sha256(protocol_path)!=rank["protocol_sha256"]
            or sha256(aux["detector"])!=aux["sha256"] or not aux_model.structure_aware
            or aux_model.segmenter_sha!=model.segmenter_sha
            or sha256(DSAD/"prepared/validation.jsonl")!=protocol["val_manifest"]
            or any(sha256(p/"manifest.json")!=protocol["sim_manifests"][p.name] for p in (ROOT,novel))):
        raise ValueError("Unexpected baseline, checkpoint or validation data")
    ds = DSADROIDataset(DSAD,"validation")
    donors = backgrounds(VisionDataset(DSAD,"validation",512),2,SEED)
    if json.loads(json.dumps([meta for meta,_ in donors])) != frozen_validation()[3]["backgrounds"]:
        raise ValueError("Changed background donors")
    OUT.mkdir(parents=True,exist_ok=True)
    plan = dict(seed=SEED,device=device,ranking_sha256=sha256(rank_path),detector=dense["sha256"],
                auxiliary=aux["sha256"],segmenter=model.segmenter_sha,policies=METHODS,gate=GATE,
                implementation_sha256=sha256(Path(__file__).with_name("proposal_geometry.py")),
                reference_inputs=rank["input_sha256"],test_accessed=False,match_iou=.5,box_limit=3)
    plan = json.loads(json.dumps(plan))
    plan_path = OUT/"protocol.json"
    if plan_path.exists() and json.loads(plan_path.read_text("utf-8")) != plan:
        raise ValueError("Existing experiment differs from the active settings")
    write_json(plan_path,plan)
    streams = {"real":real_frames(ds),"canonical_background":sim_frames(ROOT,"sim",donors),
               "novel":sim_frames(novel,"novel"),"offset":offset_frames(donors=donors)}
    for part,stream in streams.items():
        dest = OUT/(part+".jsonl")
        ref_path = RANK/dest.name
        if sha256(ref_path)!=rank["input_sha256"][dest.name]:
            raise ValueError("Changed previous validation cache")
        if dest.exists():
            continue
        refs = {(f["panel"],f["frame"],f["background"]):f for f in load_frames(ref_path)}
        pending = dest.with_suffix(".partial")
        with pending.open("w",encoding="utf-8") as out:
            for i,(image,anns,meta) in enumerate(stream,1):
                key = meta["panel"],meta["frame"],meta["background"]
                ref = refs.pop(key)
                primary = model.predict_ranked(image,rank)
                auxiliary = aux_model.predict(image)
                if (sorted(tuple(b) for b in ref["boxes"])!=sorted(p["box"] for p in primary)
                        or [t["sample"] for t in ref["targets"]]!=[t["sample"] for t,_ in anns]):
                    raise ValueError(f"Changed reference candidates at {key}")
                pools = {"primary":primary,"auxiliary":auxiliary}
                targets = [dict(a,dices={k:[native_dice(mask,p["mask"]) for p in preds]
                                         for k,preds in pools.items()}) for a,mask in anns]
                record = dict(meta,targets=targets,primary=describe(primary),auxiliary=describe(auxiliary))
                out.write(json.dumps(record,allow_nan=False)+"\n")
                if i%400==0:
                    print(part,i,flush=True)
        if refs:
            raise ValueError("Missing validation frames")
        pending.replace(dest)
        print("finished",part,i,flush=True)


if __name__=="__main__":
    collect()
