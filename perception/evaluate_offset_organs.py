"""Paired validation on smaller, off-centre renderings composited onto held-out tissue backgrounds."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from perception.adaptation_data import backgrounds, read_manifest, verify_sim_splits
from perception.amos_assets import ROOT
from perception.diagnose_liver_rgb import write_csv
from perception.diagnose_tissue_context import soft_edge
from perception.dsad_data import target_bbox
from perception.evaluate_organ_detector import ADAPTED, DSAD, SEED, metrics, score_frame
from perception.organ_detector import FullFrameOrgans
from perception.train_vision import write_json
from perception.vision_cache import sha256
from perception.vision_data import VisionDataset


def offset_frames(*, split="validation", donors=None):
    if split not in ("validation", "test"):
        raise ValueError("Expected an evaluation split")
    root = ROOT/("rendered" if split=="validation" else "rendered_test")
    sim = read_manifest(root)
    verify_sim_splits(read_manifest(ROOT/"rendered_train"), sim, evaluation_split=split)
    if donors is None:
        donors = backgrounds(VisionDataset(DSAD, split, 512), 2, SEED)
    subjects = sorted(sim["source"]["splits"][split])
    for row in sim["rows"]:
        if row["split"] != split:
            continue
        # Choose the same donor for all organs from a patient and capture condition.
        donor = (subjects.index(row["subject"])+4*int(row["view"])+2*int(row["occluded"])+int(row["light"]=="side"))%len(donors)
        info, patch = donors[donor]
        with Image.open(root/row["rgb"]) as raw:
            width,height = raw.size
            small = (round(.65*width),round(.65*height))
            sprite = raw.convert("RGB").resize(small, Image.Resampling.BILINEAR)
        with np.load(root/row["geometry"]) as geo:
            raw_alpha = 1-soft_edge(geo["geometry_id"] < 0)[:,:,0]
            alpha = Image.fromarray(np.rint(255*raw_alpha).astype(np.uint8)).resize(small,Image.Resampling.BILINEAR)
        with Image.open(root/row["mask"]) as original:
            mask = original.convert("L").resize(small,Image.Resampling.NEAREST)
        for side, cx, cy in (("left",.24,.35),("right",.76,.65)):
            origin = (round(cx*width-small[0]/2),round(cy*height-small[1]/2))
            image = Image.fromarray(patch).resize((width,height),Image.Resampling.BILINEAR)
            image.paste(sprite,origin,alpha)
            placed = Image.new("L",image.size)
            placed.paste(mask,origin)
            truth = np.asarray(placed)!=0
            box = target_bbox(truth)
            if box is None:
                raise ValueError("Offset render lost the complete organ")
            sample = f"{row['sample']}_{side}"
            annotations = [({"sample":sample,"organ":row["organ"],"target":row["label"],"box":box},truth)]
            frame = {k:row[k] for k in ("subject","view","light","occluded","occluded_fraction")}
            frame.update(panel="offset",frame=sample,background=info["sample"])
            yield image,annotations,frame


def evaluate_offset(detector, segmenter, out, *, combine_class_evidence=False):
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipeline = FullFrameOrgans(detector,segmenter,device,combine_class_evidence=combine_class_evidence)
    out.mkdir(parents=True,exist_ok=False)
    rows = []
    for image, annotations, meta in offset_frames():
        scored,_ = score_frame(pipeline,image,annotations,meta)
        rows.extend(scored)
    if len(rows)!=320 or len({r["sample"] for r in rows})!=320:
        raise ValueError("Incomplete offset validation")
    write_csv(out/"paired.csv",rows)
    result = metrics(rows)
    write_json(out/"summary.json", {"panels":{"offset":result}})
    write_json(out/"config.json", {"seed":SEED,"scale":.65,"centres_xy":[[.24,.35],[.76,.65]],"combine_class_evidence":combine_class_evidence,
               "detector_sha256":sha256(detector),"segmenter_sha256":pipeline.segmenter_sha,
               "sim_manifest_sha256":sha256(ROOT/"rendered"/"manifest.json"),"test_accessed":False})
    print("Off-centre validation",result["targets"],result["top1_recall"],result["auto_dice"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detector",required=True,type=Path)
    parser.add_argument("--segmenter",type=Path,default=ADAPTED/"segformer_b0_joint_seed0_mask_refined_half")
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--combine-class-evidence",action="store_true")
    args=parser.parse_args()
    evaluate_offset(args.detector,args.segmenter,args.out,combine_class_evidence=args.combine_class_evidence)
