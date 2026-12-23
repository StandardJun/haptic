"""Reproducible DSAD train/validation runner. Never opens the test manifest."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, fields, replace
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from perception.dsad_data import LABELS, audit_records
from perception.vision_data import VisionDataset, class_weights, seed_worker
from perception.vision_metrics import VisionMetrics, vision_loss
from perception.vision_models import CANDIDATES, build_model, resolve_task


@dataclass(frozen=True)
class TrainConfig:
    model: str = "resnet18"
    task: str = "auto"
    root: str = "data/dsad"
    out: str = "results/perception_vision/resnet18_seed0"
    cache_dir: str = "models/perception/pretrained"
    data_cache: str | None = None
    pretrained: bool = True
    seed: int = 0
    image_size: int = 512
    batch_size: int = 8
    epochs: int = 30
    learning_rate: float = 1e-4
    weight_decay: float = 1e-2
    dropout: float = 0.2
    lambda_seg: float = 1.0
    class_weighting: str = "inverse_frequency"
    augment: bool = True
    num_workers: int = 0
    num_threads: int = 4
    device: str = "auto"
    amp: bool = True
    deterministic: bool = True
    patience: int = 8
    grad_clip: float = 1.0
    smoke: bool = False
    train_limit: int | None = None
    validation_limit: int | None = None
    max_train_batches: int | None = None
    max_validation_batches: int | None = None

    def validate(self):
        resolve_task(self.model, self.task)
        for name in ("seed", "image_size", "batch_size", "epochs", "num_workers", "num_threads", "patience"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < (0 if name in ("seed", "num_workers") else 1):
                raise ValueError(f"Invalid {name}: {value}")
        if self.image_size < 32 or self.image_size % 32:
            raise ValueError("image_size must be a positive multiple of 32, at least 32")
        if self.batch_size < 2:
            raise ValueError("batch_size must be >=2 for backbone batch normalization")
        for name in ("learning_rate", "weight_decay", "lambda_seg", "grad_clip", "dropout"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid {name}: {value}")
        if self.learning_rate == 0 or self.grad_clip == 0 or self.dropout >= 1:
            raise ValueError("Need positive learning_rate/grad_clip and dropout <1")
        if resolve_task(self.model, self.task) == "joint" and self.lambda_seg == 0:
            raise ValueError("Joint training requires lambda_seg >0")
        for name in ("pretrained", "augment", "amp", "deterministic", "smoke"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be boolean")
        if self.class_weighting not in ("inverse_frequency", "none"):
            raise ValueError("Unknown class_weighting")
        for name in ("train_limit", "validation_limit", "max_train_batches", "max_validation_batches"):
            value = getattr(self, name)
            if value is not None:
                if not self.smoke:
                    raise ValueError("Sample/batch limits are diagnostic-only; set smoke=true")
                if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                    raise ValueError(f"{name} must be a positive integer")
        return self


def load_config(path):
    with Path(path).open(encoding="utf-8") as file:
        values = yaml.safe_load(file)
    if not isinstance(values, dict):
        raise ValueError("Training YAML must be a mapping")
    unknown = set(values) - {field.name for field in fields(TrainConfig)}
    if unknown:
        raise ValueError(f"Unknown training keys: {sorted(unknown)}")
    return TrainConfig(**values).validate()


def smoke_config(config, **overrides):
    values = dict(smoke=True, pretrained=False, image_size=128, batch_size=4, epochs=2,
                  train_limit=8, validation_limit=8, max_train_batches=2,
                  max_validation_batches=2, augment=False, amp=False, patience=2, data_cache=None)
    values.update(overrides)
    return replace(config, **values).validate()


def setup_runtime(config):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(config.seed)
    np.random.seed(config.seed % (2**32))
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    torch.set_num_threads(config.num_threads)
    torch.use_deterministic_algorithms(config.deterministic)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = config.deterministic
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if config.device == "auto" else torch.device(config.device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("This runner supports CPU or CUDA")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    return device


def environment():
    versions = {}
    for package in ("torch", "torchvision", "timm", "transformers", "numpy", "Pillow"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    try:
        versions["git_head"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        versions["git_worktree_dirty"] = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True))
    except (OSError, subprocess.CalledProcessError):
        versions["git_head"] = None
    versions["cuda_runtime"] = torch.version.cuda
    versions["gpu"] = torch.cuda.get_device_name() if torch.cuda.is_available() else None
    return versions


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def atomic_checkpoint(path, payload):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def rng_state():
    state = np.random.get_state()
    return {"python": random.getstate(), "numpy": [state[0], state[1].tolist(), state[2], state[3], state[4]],
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state["python"])
    s = state["numpy"]
    np.random.set_state((s[0], np.asarray(s[1], dtype=np.uint32), s[2], s[3], s[4]))
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


def to_device(batch, device):
    return {key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()}


def optimizer_step(loss, model, optimizer, scaler, grad_clip):
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    # FP16 scaling can overflow on an otherwise finite loss. GradScaler must
    # skip that update and lower its scale, rather than clipping raising first.
    scale_before = scaler.get_scale()
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip,
                                  error_if_nonfinite=not scaler.is_enabled())
    scaler.step(optimizer)
    scaler.update()
    return scaler.get_scale() >= scale_before


def run_epoch(model, loader, device, weights, config, *, optimizer=None, scaler=None, limit=None, progress=None):
    training = optimizer is not None
    model.train(training)
    metrics = VisionMetrics()
    optimizer_steps = skipped_steps = 0
    fp32_fallback_batches = 0
    started = time.perf_counter()
    if progress:
        progress({"batches_done": 0, "total_batches": min(len(loader), limit or len(loader)), "samples": 0})
    for index, original in enumerate(loader):
        if limit is not None and index >= limit:
            break
        batch = to_device(original, device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training), torch.autocast(device.type, dtype=torch.float16,
                                                              enabled=config.amp and device.type == "cuda"):
            outputs = model(batch["image"])
            loss, parts = vision_loss(outputs, batch, weights, config.lambda_seg)
        if not training and config.amp and device.type == "cuda" and any(
                value is not None and not torch.isfinite(value).all() for value in outputs.values()):
            # Some MobileNet evaluation activations exceed FP16's range even
            # though weights/BN buffers and FP32 predictions are finite. Retry
            # only the affected evaluation batch; training/BN updates and all
            # finite-output paths remain unchanged. No label decides this retry.
            with torch.no_grad(), torch.autocast(device.type, enabled=False):
                outputs = model(batch["image"].float())
                loss, parts = vision_loss(outputs, batch, weights, config.lambda_seg)
            fp32_fallback_batches += 1
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite vision loss")
        if training:
            stepped = optimizer_step(loss, model, optimizer, scaler, config.grad_clip)
            optimizer_steps += int(stepped)
            skipped_steps += int(not stepped)
        metrics.update(outputs, batch, parts)
        if progress and ((index + 1) % 50 == 0 or index + 1 == min(len(loader), limit or len(loader))):
            progress({"batches_done": index + 1, "total_batches": min(len(loader), limit or len(loader)),
                      "samples": metrics.n, "elapsed_seconds": time.perf_counter() - started,
                      "running_loss": metrics.losses["loss"] / metrics.n,
                      "optimizer_steps": optimizer_steps, "amp_skipped_steps": skipped_steps})
    result = metrics.compute()
    if training:
        result.update(optimizer_steps=optimizer_steps, amp_skipped_steps=skipped_steps)
    else:
        result["fp32_fallback_batches"] = fp32_fallback_batches
    return result


@torch.no_grad()
def benchmark(model, image_size, device, *, warmup=3, iterations=10):
    """Model forward only, B=1, float32, excludes preprocessing/transfers."""
    model.eval()
    image = torch.zeros((1, 3, image_size, image_size), device=device)
    for _ in range(warmup):
        model(image)
    times = []
    for _ in range(iterations):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        model(image)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times.append((time.perf_counter() - start) * 1000)
    return {"batch_size": 1, "precision": "float32", "image_size": image_size,
            "warmup": warmup, "iterations": iterations, "median_ms": float(np.median(times)),
            "device": str(device), "scope": "model_forward_only"}


def run_training(config, *, resume=None, stop_after_epoch=None):
    config.validate()
    if stop_after_epoch is not None and not 1 <= stop_after_epoch <= config.epochs:
        raise ValueError("stop_after_epoch must be inside the configured epoch budget")
    out = Path(config.out).resolve()
    restored = None
    if resume:
        resume = Path(resume).resolve()
        if resume.parent != out:
            raise ValueError("Resume into the checkpoint's original output directory")
        restored = torch.load(resume, map_location="cpu", weights_only=True)
        if restored.get("schema_version") != 1 or restored["config"] != asdict(config):
            raise ValueError("Checkpoint configuration differs; resume requires the same recipe")
    elif (out / "config.yaml").exists():
        raise FileExistsError("Run already exists; use a new --out or --resume last.pt")
    device = setup_runtime(config)
    train = VisionDataset(config.root, "train", config.image_size, augment=config.augment,
                          limit=config.train_limit, seed=config.seed, data_cache=config.data_cache)
    validation = VisionDataset(config.root, "validation", config.image_size,
                               limit=config.validation_limit, seed=config.seed, data_cache=config.data_cache)
    if len(train) < 2 or any(count == 0 for count in validation.class_counts()):
        raise ValueError("Need train batches and every validation class")
    audit = audit_records(train.base.records + validation.base.records, require_all_classes=False)
    fingerprints = {split: hashlib.sha256((Path(config.root) / "prepared" / f"{split}.jsonl").read_bytes()).hexdigest()
                    for split in ("train", "validation")}
    if config.data_cache:
        for split in ("train", "validation"):
            fingerprints[f"{split}_cache"] = hashlib.sha256((Path(config.data_cache) / split / "cache.json").read_bytes()).hexdigest()
    if restored and restored["manifest_sha256"] != fingerprints:
        raise ValueError("Dataset manifest changed since checkpoint")
    train_generator = torch.Generator().manual_seed(config.seed)
    val_generator = torch.Generator().manual_seed(config.seed + 1)
    loader_args = dict(batch_size=config.batch_size, num_workers=config.num_workers,
                       pin_memory=device.type == "cuda", worker_init_fn=seed_worker)
    # Avoid a final single image on 32px smoke inputs with BatchNorm; log drop_last.
    drop_last = len(train) % config.batch_size == 1
    train_loader = DataLoader(train, shuffle=True, generator=train_generator, drop_last=drop_last, **loader_args)
    val_loader = DataLoader(validation, shuffle=False, generator=val_generator, **loader_args)
    weights = class_weights(train.class_counts(), config.class_weighting).to(device)
    model = build_model(config.model, task=config.task, pretrained=config.pretrained and not bool(restored),
                        dropout=config.dropout, cache_dir=config.cache_dir).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    scaler = torch.amp.GradScaler("cuda", init_scale=32, enabled=config.amp and device.type == "cuda")
    history, best_score, best_epoch, stale, start_epoch = [], -1.0, 0, 0, 1
    task = resolve_task(config.model, config.task)
    selection_metric = "macro_f1" if task == "classification" else "dice_macro_class"
    if restored:
        model.load_state_dict(restored["model_state"], strict=True)
        model.metadata = restored["model_metadata"]
        optimizer.load_state_dict(restored["optimizer_state"])
        scheduler.load_state_dict(restored["scheduler_state"])
        scaler.load_state_dict(restored["scaler_state"])
        history, best_score, best_epoch, stale = (restored[key] for key in ("history", "best_score", "best_epoch", "stale_epochs"))
        start_epoch = restored["epoch"] + 1
        train_generator.set_state(restored["train_generator_state"])
        val_generator.set_state(restored["val_generator_state"])
        restore_rng(restored["rng_state"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(asdict(config), allow_unicode=True, sort_keys=False), encoding="utf-8")
    metadata = {"environment": environment(), "device": str(device), "model": model.metadata,
                "manifest_sha256": fingerprints, "train_class_counts": train.class_counts(),
                "validation_class_counts": validation.class_counts(), "class_weights": weights.cpu().tolist(),
                "train_drop_last": drop_last, "selection_metric": selection_metric,
                "amp_initial_scale": 32,
                "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                  for path in Path(__file__).parent.glob("*.py")},
                "roi_gt_assisted": True, "test_accessed": False,
                "train_validation_leakage_audit": audit}
    write_json(out / "metadata.json", metadata)
    started = time.perf_counter()
    def report_progress(epoch, phase, values):
        write_json(out / "progress.json", {"model": config.model, "task": task,
                                           "epoch": epoch, "total_epochs": config.epochs,
                                           "phase": phase, "best_epoch": best_epoch,
                                           "best_score": best_score, **values})
    last_epoch = start_epoch - 1
    for epoch in range(start_epoch, config.epochs + 1):
        if stale >= config.patience:
            break
        learning_rate = optimizer.param_groups[0]["lr"]
        training = run_epoch(model, train_loader, device, weights, config, optimizer=optimizer,
                             scaler=scaler, limit=config.max_train_batches,
                             progress=lambda values: report_progress(epoch, "train", values))
        if training["optimizer_steps"] == 0:
            raise FloatingPointError("No finite optimizer update in this epoch; inspect AMP scaling or disable amp")
        evaluated = run_epoch(model, val_loader, device, weights, config, limit=config.max_validation_batches,
                              progress=lambda values: report_progress(epoch, "validation", values))
        scheduler.step()
        score = evaluated[selection_metric]
        improved = score > best_score
        if improved:
            best_score, best_epoch, stale = score, epoch, 0
        else:
            stale += 1
        row = {"epoch": epoch, "learning_rate": learning_rate, "train": training, "validation": evaluated}
        history.append(row)
        payload = {"schema_version": 1, "config": asdict(config), "model_metadata": model.metadata,
                   "manifest_sha256": fingerprints, "model_state": model.state_dict(),
                   "optimizer_state": optimizer.state_dict(), "scheduler_state": scheduler.state_dict(),
                   "scaler_state": scaler.state_dict(), "rng_state": rng_state(),
                   "train_generator_state": train_generator.get_state(), "val_generator_state": val_generator.get_state(),
                   "history": history, "epoch": epoch, "best_score": best_score,
                   "best_epoch": best_epoch, "stale_epochs": stale}
        if improved:
            atomic_checkpoint(out / "best.pt", payload)
        atomic_checkpoint(out / "last.pt", payload)
        (out / "history.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in history), encoding="utf-8")
        last_epoch = epoch
        print(json.dumps({"model": config.model, "epoch": epoch, "train_loss": training["loss"],
                          "validation_macro_f1": evaluated["macro_f1"], "selection_metric": selection_metric,
                          "selection_score": score, "best_epoch": best_epoch}), flush=True)
        if stop_after_epoch is not None and epoch >= stop_after_epoch:
            break
    if not history:
        raise ValueError("No epoch was available to run or resume")
    finished = last_epoch >= config.epochs or stale >= config.patience
    best = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(best["model_state"], strict=True)
    summary = {"status": "completed" if finished else "stopped_after_epoch", "run_kind": "smoke" if config.smoke else "training",
               "eligible_for_comparison": finished and not config.smoke, "model": config.model,
               "task": task, "seed": config.seed, "image_size": config.image_size,
               "pretrained": config.pretrained, "epochs_completed": last_epoch, "best_epoch": best_epoch,
               "selection_metric": selection_metric, "best_validation": history[best_epoch - 1]["validation"],
               "parameter_count": sum(p.numel() for p in model.parameters()),
               "forward_benchmark": benchmark(model, config.image_size, device),
               "roi_gt_assisted": True, "test_accessed": False,
               "elapsed_seconds_this_invocation": time.perf_counter() - started}
    write_json(out / "summary.json", summary)
    report_progress(last_epoch, summary["status"], {"best_validation": summary["best_validation"]})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/perception_vision.yaml")
    parser.add_argument("--model", choices=CANDIDATES)
    parser.add_argument("--task", choices=("auto", "classification", "joint"))
    parser.add_argument("--out")
    parser.add_argument("--data-cache")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume")
    parser.add_argument("--stop-after-epoch", type=int)
    args = parser.parse_args()
    config = load_config(args.config)
    overrides = {key: getattr(args, key) for key in ("model", "task", "out", "seed", "data_cache") if getattr(args, key) is not None}
    config = replace(config, **overrides)
    if args.smoke:
        config = smoke_config(config)
    result = run_training(config, resume=args.resume, stop_after_epoch=args.stop_after_epoch)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
