"""Train full-frame structure mask localizers on fixed DSAD and AMOS training data."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from perception.adaptation_data import backgrounds, read_manifest, verify_sim_splits
from perception.amos_assets import ROOT
from perception.dense_locator import BACKBONES, DenseLocator, FORMAT, SIZE
from perception.diagnose_liver_rgb import write_csv
from perception.diagnose_tissue_context import soft_edge
from perception.dsad_data import DSADROIDataset, LABELS, SOURCE_ORGANS, audit_records, decode_target_mask, safe_path
from perception.evaluate_organ_rgb import BASE
from perception.train_organ_detector import DSAD, SEED
from perception.train_vision import TrainConfig, atomic_checkpoint, setup_runtime, write_json
from perception.vision_cache import sha256
from perception.vision_data import VisionDataset

OUT = Path("results/perception_detection/dense_seed311")
STEPS = 2500
MASK_SIZE = (SIZE[0]//2, SIZE[1]//2)


def load_frame(spec):
    rgb_path, mask_path, structure, is_sim = spec
    with Image.open(rgb_path) as image:
        rgb = np.array(image.convert("RGB").resize(SIZE, Image.Resampling.BILINEAR))
    with Image.open(mask_path) as annotation:
        if is_sim:
            mask = np.asarray(annotation) != 0
        else:
            mask, _ = decode_target_mask(annotation)
    mask = np.array(Image.fromarray(mask.astype(np.uint8)*255).resize(MASK_SIZE, Image.Resampling.BOX))
    if not mask.any():
        raise ValueError(f"Empty training mask in {mask_path}")
    return rgb, mask, SOURCE_ORGANS.index(structure)


class TrainingFrames:
    def __init__(self):
        real = DSADROIDataset(DSAD, "train")
        valid = DSADROIDataset(DSAD, "validation")
        audit = audit_records(real.records + valid.records, require_all_classes=False)
        root = ROOT/"rendered_train"
        sim = read_manifest(root)
        verify_sim_splits(sim, read_manifest(ROOT/"rendered"))
        specs = [(safe_path(DSAD,r["image_path"]), safe_path(DSAD,r["mask_path"]), r["organ"], False)
                 for r in real.records]
        specs.extend((root/r["rgb"], root/r["mask"], r["organ"], True) for r in sim["rows"])
        self.nreal = len(real)
        self.balanced = [[i for i,r in enumerate(real.records) if r["label"]==label] for label in LABELS]
        annotated = defaultdict(set)
        for r in real.records:
            annotated[r["frame_group_id"]].add(SOURCE_ORGANS.index(r["organ"]))
        options = [annotated[r["frame_group_id"]] for r in real.records]
        options.extend([{SOURCE_ORGANS.index(r["organ"])} for r in sim["rows"]])
        self.class_targets = np.zeros((len(options), len(SOURCE_ORGANS)), dtype=np.float32)
        for i, ids in enumerate(options):
            self.class_targets[i, list(ids)] = 1/len(ids)
        donors = backgrounds(VisionDataset(DSAD, "train", 512), 3, SEED)
        self.patches = np.stack([np.array(Image.fromarray(patch).resize(SIZE, Image.Resampling.BILINEAR))
                                 for _, patch in donors])
        self.config = {"real_train_sha256": sha256(DSAD/"prepared/train.jsonl"), "real_audit": audit,
                       "real_frames": len(annotated), "real_annotations": self.nreal, "sim_frames": len(sim["rows"]),
                       "sim_train_sha256": sha256(root/"manifest.json"), "sim_train_subjects": sim["source"]["splits"]["train"],
                       "background_donors": [info for info,_ in donors], "test_accessed": False}
        self.alpha = []
        for r in sim["rows"]:
            with np.load(root/r["geometry"]) as geo:
                alpha = soft_edge(geo["geometry_id"] < 0)[:,:,0]
            self.alpha.append(np.array(Image.fromarray(np.rint(255*alpha).astype(np.uint8)).resize(SIZE, Image.Resampling.BILINEAR)))
        print(f"Preparing {len(specs)} RGB/mask pairs", flush=True)
        with ThreadPoolExecutor(max_workers=8) as pool:
            self.frames = list(pool.map(load_frame, specs))

    def batch(self, rng, device):
        ids = rng.integers(self.nreal, size=4).tolist()
        ids.extend(int(rng.choice(self.balanced[i])) for i in rng.integers(len(LABELS), size=2))
        sim_ids = rng.integers(len(self.alpha), size=2)
        ids.extend((self.nreal+sim_ids).tolist())
        rgb, masks, labels = zip(*(self.frames[i] for i in ids))
        def tensor(array):
            return torch.as_tensor(np.asarray(array), device=device)
        x = tensor(np.stack(rgb)).permute(0,3,1,2).float().div_(255)
        y = tensor(np.stack(masks))[:,None].float().div_(255)
        alpha = tensor(np.stack([self.alpha[i] for i in sim_ids]))[:,None].float().div_(255)
        active = tensor(rng.random(2) < .70)[:,None,None,None]
        patch = tensor(self.patches[rng.integers(len(self.patches), size=2)]).permute(0,3,1,2).float()/255
        x[-2:] = torch.lerp(x[-2:], patch, alpha*active)

        # Grid maps output coordinates to input. Warp annotation and RGB using the same transform.
        batch = len(ids)
        scales = rng.uniform(.78, 1., batch)
        scales[-2:] = rng.uniform(.75, 1.28, 2)
        angle = np.deg2rad(rng.uniform(-8, 8, batch))
        angle[-2:] = np.deg2rad(rng.uniform(-28, 28, 2))
        flip = rng.choice([-1., 1.], batch)
        theta = np.zeros((batch,2,3), dtype=np.float32)
        cosine, sine = scales*np.cos(angle), scales*np.sin(angle)
        theta[:,0,0], theta[:,1,0] = flip*cosine, flip*sine*SIZE[0]/SIZE[1]
        theta[:,0,1], theta[:,1,1] = -sine*SIZE[1]/SIZE[0], cosine
        theta[:6,:,2] = rng.uniform(-1,1,(6,2))*(1-scales[:6,None])
        theta[-2:,:,2] = rng.uniform(-.36,.36,(2,2))
        transform = tensor(theta)
        def warp(values, padding):
            grid = F.affine_grid(transform, values.shape, align_corners=False)
            return F.grid_sample(values, grid, padding_mode=padding, align_corners=False)
        transformed_y = warp(y, "zeros")
        retained = transformed_y.flatten(1).sum(1) > .5
        valid = retained[:,None,None,None]
        y = torch.where(valid, transformed_y, y)
        x = torch.where(valid, warp(x, "border"), x)
        exposure = tensor(rng.uniform(.80, 1.20, (batch,1,1,1)).astype(np.float32))
        tint = tensor(rng.uniform(.92, 1.08, (batch,3,1,1)).astype(np.float32))
        return (x*exposure*tint).clamp_(0,1), y, tensor(labels), tensor(self.class_targets[ids])


def train(data, backbone, out, steps):
    device = setup_runtime(TrainConfig(seed=SEED, deterministic=False, num_threads=2))
    rng = np.random.default_rng(SEED)
    init = BASE/f"{backbone}_joint_seed0"/"best.pt"
    parent = json.loads((init.parent/"summary.json").read_text(encoding="utf-8"))
    if (not parent["eligible_for_comparison"] or parent["test_accessed"] or parent["model"]!=backbone
            or parent["task"]!="joint" or parent["selection_metric"]!="dice_macro_class"):
        raise ValueError("Expected the completed DSAD joint run selected by validation mask Dice")
    model = DenseLocator(backbone, init).to(device).train()
    directory = out/backbone
    directory.mkdir(parents=True, exist_ok=False)
    use_bf16 = device.type=="cuda" and torch.cuda.is_bf16_supported()
    config = {**data.config, "backbone":backbone, "format":FORMAT, "seed":SEED, "steps":steps,
              "init":str(init), "init_sha256":sha256(init), "size_wh":SIZE, "batch":{"real_uniform":4,"real_balanced":2,"sim":2},
              "training_background_probability":.70, "synthetic_rotation_deg":28, "synthetic_translation_normalized":.36,
              "optimizer":"AdamW", "lr_encoder":.00012, "lr_head":.00045, "weight_decay":.01,
              "schedule":"80 step warmup, cosine to 10%", "selection":"last fixed training step",
              "loss":"one designated mask per annotation: weighted pixel BCE + soft Dice + structure cross entropy",
              "bf16_training":use_bf16, "device":str(device), "threshold":.30, "max_boxes":3}
    write_json(directory/"config.json",config)
    optimizer = torch.optim.AdamW([{"params":model.encoder.parameters()},
                                   {"params":[*model.decoder.parameters(), *model.classifier.parameters()]}],
                                  lr=config["lr_head"], weight_decay=.01)
    trace = []
    start = time.monotonic()
    for step in range(1,steps+1):
        images, truth, ids, classes = data.batch(rng, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits, masks = model(images)
        # Only the annotated structure has an exhaustive binary mask in each DSAD training example.
        mask = masks[torch.arange(len(ids),device=device), ids][:,None].float()
        truth = F.interpolate(truth, size=mask.shape[-2:], mode="area")
        p = mask.sigmoid()
        frac = truth.mean(dim=(2,3),keepdim=True)
        weights = 1+truth*((1-frac)/(frac+.001)).sqrt().clamp(1,8)
        bce = (weights*F.binary_cross_entropy_with_logits(mask,truth,reduction="none")).mean()
        dice = (1-(2*(p*truth).sum((2,3))+1)/(p.sum((2,3))+truth.sum((2,3))+1)).mean()
        ce = F.cross_entropy(logits.float(), classes)
        loss = bce + dice + ce
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 4., error_if_nonfinite=True)
        multiplier = min(1.,step/80)*(.1+.9*(1+np.cos(np.pi*step/steps))/2)
        for group, lr in zip(optimizer.param_groups, (config["lr_encoder"], config["lr_head"])):
            group["lr"] = lr*multiplier
        optimizer.step()
        if step == 1 or step%50 == 0 or step==steps:
            trace.append({"step":step,"pixel_bce":bce.item(),"dice_loss":dice.item(),"structure_ce":ce.item()})
        if step == 1 or step%250 == 0 or step==steps:
            print(f"{backbone} {step}/{steps}: loss {loss.item():.3f}, {time.monotonic()-start:.0f}s",flush=True)
    atomic_checkpoint(directory/"detector.pt", {"format":FORMAT, "structures":list(SOURCE_ORGANS), "backbone":backbone,
                      "model":model.state_dict(), "steps":steps})
    write_json(directory/"training.json", {"steps":steps, "seconds":time.monotonic()-start, "detector_sha256":sha256(directory/"detector.pt")})
    write_csv(directory/"training_loss.csv",trace)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=BACKBONES, default=list(BACKBONES))
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.steps < 1 or len(set(args.models)) != len(args.models) or any((args.out/k).exists() for k in args.models):
        parser.error("Use a positive step count, distinct models and fresh output directories")
    data = TrainingFrames()
    for name in args.models:
        train(data,name,args.out,args.steps)
