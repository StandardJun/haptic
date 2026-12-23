"""Train only a full-frame organ proposal detector on the fixed DSAD and AMOS training splits."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from perception.adaptation_data import read_manifest, verify_sim_splits
from perception.amos_assets import ROOT
from perception.diagnose_liver_rgb import write_csv
from perception.dsad_data import DSADROIDataset, SOURCE_ORGANS, audit_records, safe_path, target_bbox
from perception.organ_detector import build_detector, resize_frame, SCORE_THRESHOLD, MAX_BOXES, SHORT_SIDE
from perception.train_vision import atomic_checkpoint, setup_runtime, TrainConfig, write_json
from perception.vision_cache import sha256

OUT = Path("results/perception_detection/seed311")
WEIGHTS = Path("models/perception/pretrained/resnet18-f37072fd.pth")
DSAD = Path("data/dsad")
SEED, STEPS = 311, 1600


def group_real(records):
    grouped = defaultdict(list)
    for r in records:
        grouped[r["frame_group_id"]].append(r)
    return list(grouped.values())


def load_training_frame(spec):
    path, boxes, labels = spec
    with Image.open(path) as image:
        small = resize_frame(image)
        scale = np.array([small.width/image.width, small.height/image.height]*2, dtype="float32")
    return np.array(small), np.array(boxes, dtype="float32") * scale, np.asarray(labels, np.int64)


def augment(frame, rng):
    rgb, boxes, labels = frame
    height, width = rgb.shape[:2]
    # Random crop keeps centered AMOS scenes from becoming a fixed center-box task.
    scale = rng.uniform(.70, 1.) if rng.random() < .65 else 1.
    h, w = round(height*scale), round(width*scale)
    x, y = rng.integers(width-w+1), rng.integers(height-h+1)
    crop = rgb[y:y+h, x:x+w]
    boxes = np.clip(boxes-[x,y,x,y], 0, [w,h,w,h]).astype("float32")
    keep = ((boxes[:, 2:]-boxes[:, :2]) >= 2).all(axis=1)
    boxes = boxes[keep]
    if rng.random() < .5:
        crop = crop[:, ::-1]
        boxes[:, [0, 2]] = w-boxes[:, [2, 0]]
    image = torch.from_numpy(crop.copy()).permute(2,0,1).float().mul_(float(rng.uniform(.85, 1.15)/255)).clamp_(0,1)
    return image, {"boxes": torch.from_numpy(boxes), "labels": torch.from_numpy(labels[keep])}


def train(out, steps=STEPS, structure_init=None):
    if steps < 1:
        raise ValueError("Positive training budget required")
    device = setup_runtime(TrainConfig(seed=SEED, deterministic=False, num_threads=2))
    real = DSADROIDataset(DSAD, "train")
    val = DSADROIDataset(DSAD, "validation")
    audit = audit_records(real.records + val.records, require_all_classes=False)
    groups = group_real(real.records)
    train_root = ROOT/"rendered_train"
    sim = read_manifest(train_root)
    verify_sim_splits(sim, read_manifest(ROOT/"rendered"))
    def label(organ):
        return SOURCE_ORGANS.index(organ)+1 if structure_init else 1
    specs = [(safe_path(DSAD, g[0]["image_path"]), [r["target_bbox_xyxy"] for r in g],
              [label(r["organ"]) for r in g]) for g in groups]
    for r in sim["rows"]:
        with Image.open(train_root/r["mask"]) as im:
            box = target_bbox(np.asarray(im) != 0)
        if box is None:
            raise ValueError("Missing AMOS training target")
        specs.append((train_root/r["rgb"], [box], [label(r["organ"])]))
    if not sha256(WEIGHTS).startswith("f37072fd"):
        raise ValueError("Unexpected ImageNet initialization")
    model = build_detector(WEIGHTS, structure_aware=bool(structure_init))
    if structure_init:
        saved = torch.load(structure_init, map_location="cpu", weights_only=True)
        if saved["format"] != "resnet18-fpn-organ-box-v1":
            raise ValueError("Initialize structure-aware detection from the class-agnostic detector")
        layer = "roi_heads.box_predictor."
        previous = {k:v for k,v in saved["model"].items() if not k.startswith(layer)}
        missing, extra = model.load_state_dict(previous, strict=False)
        if extra or set(missing) != {k for k in model.state_dict() if k.startswith(layer)}:
            raise ValueError("Unexpected detector weight mismatch")
    model.to(device).train()
    out.mkdir(parents=True, exist_ok=False)
    config = {"seed": SEED, "steps": steps, "real_per_batch": 5, "sim_per_batch": 2, "real_frames": len(groups),
              "real_targets": len(real), "sim_frames": len(sim["rows"]), "encoder_lr": .0001, "head_lr": .0004,
              "warmup_steps": 80, "weight_decay": .01, "schedule": "cosine to 10% of peak",
              "threshold": SCORE_THRESHOLD, "max_boxes": MAX_BOXES, "nms": .5, "short_side": SHORT_SIDE,
              "init_sha256": sha256(WEIGHTS), "device": str(device), "selection": "last fixed step",
              "detector_classes": ["background","annotated organ"], "real_audit": audit,
              "real_train_sha256": sha256(DSAD/"prepared/train.jsonl"), "sim_train_sha256": sha256(train_root/"manifest.json"),
              "sim_train_subjects": sim["source"]["splits"]["train"], "test_accessed": False}
    if structure_init:
        config.update(parent_detector_sha256=sha256(structure_init), detector_classes=["background", *SOURCE_ORGANS])
    write_json(out/"config.json", config)
    print("Preparing full-frame RGB training inputs", len(specs), flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        frames = list(pool.map(load_training_frame, specs))
    optimizer = torch.optim.AdamW([{"params": model.backbone.body.parameters(), "lr": config["encoder_lr"]},
                                   {"params": [p for k,p in model.named_parameters() if not k.startswith("backbone.body.")],
                                    "lr": config["head_lr"]}], weight_decay=config["weight_decay"])
    rng = np.random.default_rng(SEED)
    def cycle(size):
        while True:
            yield from rng.permutation(size)
    real_order, sim_order = cycle(len(groups)), cycle(len(sim["rows"]))
    trace = []
    started = time.monotonic()
    for step in range(1, steps+1):
        indices = [next(real_order) for _ in range(5)] + [len(groups)+next(sim_order) for _ in range(2)]
        examples = [augment(frames[i], rng) for i in indices]
        images = [image.to(device) for image, _ in examples]
        targets = [{k:v.to(device) for k,v in t.items()} for _, t in examples]
        mult = min(1., step/80) * (.1+.9*(1+np.cos(np.pi*step/steps))/2)
        for group, lr in zip(optimizer.param_groups, (config["encoder_lr"], config["head_lr"])):
            group["lr"] = lr*mult
        optimizer.zero_grad(set_to_none=True)
        losses = model(images, targets)
        loss = sum(losses.values())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        trace.append({"step": step, **{k:float(v.detach()) for k,v in losses.items()}})
        if step == 1 or step % 200 == 0:
            print(f"step {step}/{steps}, loss {float(loss.detach()):.3f}, elapsed {time.monotonic()-started:.0f}s", flush=True)
    atomic_checkpoint(out/"detector.pt", {"format": "resnet18-fpn-structure-box-v1" if structure_init else "resnet18-fpn-organ-box-v1",
                      "structures": list(SOURCE_ORGANS) if structure_init else [], "model": model.state_dict(), "steps": steps})
    write_csv(out/"training_loss.csv", trace)
    write_json(out/"training.json", {"steps": steps, "seconds": time.monotonic()-started, "detector_sha256": sha256(out/"detector.pt")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--structure-init", type=Path, help="Initialize an eleven-structure detector from a trained organ detector")
    args = parser.parse_args()
    train(args.out, args.steps, args.structure_init)
