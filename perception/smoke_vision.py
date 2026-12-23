"""Bounded real-data checks, not candidate selection or final training."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from perception.train_vision import (TrainConfig, environment, run_training, setup_runtime,
                                     smoke_config, to_device, write_json)
from perception.vision_data import VisionDataset, class_weights
from perception.vision_metrics import vision_loss
from perception.vision_models import CANDIDATES, build_model


def check_model(name, root, device, *, pretrained=False, cache_dir="models/perception/pretrained", steps=12):
    model = build_model(name, pretrained=pretrained, dropout=0, cache_dir=cache_dir).to(device)
    full = VisionDataset(root, "train", 512, limit=4, seed=0)
    full_batch = to_device(next(iter(DataLoader(full, batch_size=2))), device)
    weights = class_weights(full.class_counts()).to(device)
    model.train()
    outputs = model(full_batch["image"])
    loss, _ = vision_loss(outputs, full_batch, weights)
    loss.backward()
    gradient_checks = {}
    for component in ("encoder", "classifier", "decoder"):
        module = getattr(model, component)
        if module is None:
            continue
        gradients = [p.grad for p in module.parameters() if p.grad is not None]
        ok = bool(gradients) and all(bool(torch.isfinite(g).all()) for g in gradients) and any(bool(g.abs().sum() > 0) for g in gradients)
        if not ok:
            raise AssertionError(f"{name}: invalid {component} gradients")
        gradient_checks[component] = ok
    shapes = {key: list(value.shape) if value is not None else None for key, value in outputs.items()}
    del full_batch, outputs, loss
    model.zero_grad(set_to_none=True)
    small = VisionDataset(root, "train", 128, limit=4, seed=0)
    fixed_batch = to_device(next(iter(DataLoader(small, batch_size=4))), device)
    # Freeze stochastic layers/running statistics for a deterministic overfit diagnostic;
    # gradients still update the entire encoder, classifier and decoder.
    model.eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0)
    with torch.no_grad():
        initial = float(vision_loss(model(fixed_batch["image"]), fixed_batch, weights)[0])
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss, _ = vision_loss(model(fixed_batch["image"]), fixed_batch, weights)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{name}: overfit loss is non-finite")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        optimizer.step()
    with torch.no_grad():
        final = float(vision_loss(model(fixed_batch["image"]), fixed_batch, weights)[0])
    if final >= initial:
        raise AssertionError(f"{name}: fixed-batch loss did not fall ({initial} -> {final})")
    return {"model": name, "task": model.task, "pretrained": pretrained, "full_input_shape": [2, 3, 512, 512],
            "full_output_shapes": shapes, "finite_nonzero_gradients": gradient_checks,
            "fixed_batch_samples": list(fixed_batch["sample_id"]), "fixed_batch_image_size": 128,
            "fixed_batch_steps": steps, "fixed_batch_eval_mode": True,
            "fixed_batch_initial_loss": initial, "fixed_batch_final_loss": final,
            "loss_decreased": True, "parameter_count": sum(p.numel() for p in model.parameters()),
            "initialization": model.metadata}


def run_smoke(out, *, root="data/dsad", device="auto", pretrained=False, steps=12, models=CANDIDATES):
    if steps < 1:
        raise ValueError("steps must be positive")
    out = Path(out)
    if (out / "summary.json").exists():
        raise FileExistsError("Smoke report exists; choose a new --out")
    runtime = smoke_config(TrainConfig(root=root, device=device))
    actual_device = setup_runtime(runtime)
    checks, runs = [], []
    for name in models:
        check = check_model(name, root, actual_device, pretrained=pretrained, steps=steps)
        checks.append(check)
        print(json.dumps({"check": check}, ensure_ascii=False), flush=True)
        gc.collect()
        if actual_device.type == "cuda":
            torch.cuda.empty_cache()
        config = smoke_config(TrainConfig(model=name, root=root, device=device,
                                         out=str(out / name)), pretrained=pretrained)
        runs.append(run_training(config))
    report = {"run_kind": "smoke", "eligible_for_comparison": False, "test_accessed": False,
              "roi_gt_assisted": True, "environment": environment(), "checks": checks, "runs": runs}
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/dsad")
    parser.add_argument("--out", default="results/perception_vision/smoke")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--models", nargs="+", choices=CANDIDATES, default=CANDIDATES)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--pretrained", action="store_true", help="May download pinned ImageNet weights")
    args = parser.parse_args()
    report = run_smoke(args.out, root=args.root, device=args.device, pretrained=args.pretrained,
                       steps=args.steps, models=args.models)
    print(json.dumps({"completed": len(report["checks"]), "out": args.out, "test_accessed": False}))


if __name__ == "__main__":
    main()
