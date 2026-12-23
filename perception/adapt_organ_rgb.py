"""Equal-budget real/sim adaptation of existing DSAD joint classifiers, evaluated on three fixed panels."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import default_collate

from perception.adaptation_data import RenderedROIs, backgrounds, read_manifest, verify_sim_splits
from perception.diagnose_liver_rgb import write_csv
from perception.dsad_data import LABELS, audit_records
from perception.evaluate_organ_rgb import BASE, JOINT, OUT, ROOT, checkpoint
from perception.train_vision import TrainConfig, atomic_checkpoint, environment, setup_runtime, to_device, write_json
from perception.vision_cache import sha256
from perception.vision_data import VisionDataset
from perception.vision_metrics import VisionMetrics, vision_loss

SEED = 311
STEPS = 192
BATCH = 8
MODES = ("original", "mixed", "real_only", "sim_only")
RECIPE = {"steps": STEPS, "batch": BATCH, "encoder_lr": 2e-5, "head_lr": 1e-4, "weight_decay": .01,
          "real_distill_temperature": 2., "real_distill_weight": 2., "sim_background_probability": .5,
          "horizontal_flip_probability": .5, "frozen_batchnorm_stats": True, "image_size": 512,
          "class_balanced_draws": True, "mixed_real_fraction": .5}
GATE = {"min_sim_f1_gain": .05, "min_cross_f1_gain": .05, "max_real_loss": .01, "max_sim_dice_loss": .01}


def batch_of(samples, device):
    keys = ("image", "mask", "valid_pixels", "label", "surgery_id", "sample_id")
    return to_device(default_collate([{k: s[k] for k in keys} for s in samples]), device)


def score_batches(model, samples, device, panel):
    metrics, predictions = VisionMetrics(), []
    pending = []

    @torch.inference_mode()
    def flush():
        batch = batch_of([s for s, _ in pending], device)
        output = model(batch["image"])
        if any(not value.isfinite().all() for value in output.values()):
            raise FloatingPointError("Nonfinite evaluation logits")
        metrics.update(output, batch, {})
        predicted = output["class_logits"].argmax(1).tolist()
        for i, ((sample, donor), scores) in enumerate(zip(pending, metrics.segmentation[-len(pending):])):
            predictions.append({"panel": panel, "sample": sample["sample_id"], "subject": sample["surgery_id"],
                                "background": donor, "target": LABELS[scores[0]], "predicted": LABELS[predicted[i]],
                                "dice": scores[2], "iou": scores[3]})
        pending.clear()

    for item in samples:
        pending.append(item)
        if len(pending) == BATCH:
            flush()
    if pending:
        flush()
    return metrics.compute(), predictions


def evaluate(model, real, sim, donors, device):
    model.eval()
    panels = {"real": ((real[i], "") for i in range(len(real))),
              "sim": ((sim.sample(i), "") for i in range(len(sim.rows))),
              "cross": ((sim.sample(i, rgb), donor["sample"]) for i in range(len(sim.rows)) for donor, rgb in donors)}
    reports, rows = {}, []
    for name, samples in panels.items():
        reports[name], predictions = score_batches(model, samples, device, name)
        rows.extend(predictions)
        print(name, "Macro-F1", round(reports[name]["macro_f1"], 4),
              "Dice", round(reports[name]["dice_macro_class"], 4), flush=True)
    orig = {r["sample"]: r["predicted"] for r in rows if r["panel"] == "sim"}
    swaps = [r for r in rows if r["panel"] == "cross"]
    reports["cross"]["agreement_with_original"] = sum(r["predicted"] == orig[r["sample"]] for r in swaps)/len(swaps)
    return reports, rows


def class_groups(labels):
    groups = defaultdict(list)
    for i, label in enumerate(labels):
        groups[label].append(i)
    if set(groups) != set(LABELS):
        raise ValueError("All four training labels are required")
    return groups


def adapt(model, teacher, mode, real, sim, patches, device):
    rng = np.random.default_rng(SEED)
    real_groups = class_groups(r["label"] for r in real.base.records)
    sim_groups = class_groups(r["label"] for r in sim.rows)
    real_n = {"real_only": BATCH, "mixed": BATCH//2, "sim_only": 0}[mode]
    model.train()
    for layer in model.modules():
        if isinstance(layer, nn.modules.batchnorm._BatchNorm):
            layer.eval()
    optimizer = torch.optim.AdamW([{"params": model.encoder.parameters(), "lr": RECIPE["encoder_lr"]},
                                   {"params": list(model.classifier.parameters()) + list(model.decoder.parameters()),
                                    "lr": RECIPE["head_lr"]}], weight_decay=RECIPE["weight_decay"])
    trace = []
    for step in range(1, STEPS + 1):
        samples = []
        for slot in range(BATCH):
            label = LABELS[slot % len(LABELS)]
            if slot < real_n:
                s = real[int(rng.choice(real_groups[label]))]
            else:
                i = int(rng.choice(sim_groups[label]))
                patch = None
                if rng.random() < RECIPE["sim_background_probability"]:
                    patch = patches[int(rng.integers(len(patches)))][1]
                s = sim.sample(i, patch)
            if rng.random() < RECIPE["horizontal_flip_probability"]:
                for key in ("image", "mask", "valid_pixels"):
                    s[key] = s[key].flip(-1)
            samples.append(s)
        batch = batch_of(samples, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda" and torch.cuda.is_bf16_supported()):
            output = model(batch["image"])
            loss, _ = vision_loss(output, batch, weights=None)
            if real_n:
                temperature = RECIPE["real_distill_temperature"]
                with torch.no_grad():
                    reference = teacher(batch["image"][:real_n])["class_logits"].float()
                student = output["class_logits"][:real_n].float()
                divergence = F.kl_div((student/temperature).log_softmax(1), (reference/temperature).softmax(1),
                                      reduction="batchmean") * temperature**2
                loss += RECIPE["real_distill_weight"] * divergence
        if not loss.isfinite():
            raise FloatingPointError(f"Nonfinite training loss at step {step}")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        trace.append({"step": step, "loss": float(loss.detach())})
        if step % 48 == 0:
            print(mode, step, "loss", round(trace[-1]["loss"], 3), flush=True)
    return trace


def meets_gate(before, after):
    def gain(panel, metric):
        return after[panel][metric] - before[panel][metric]
    return (all(gain("real", k) >= -GATE["max_real_loss"] for k in ("macro_f1", "dice_macro_class"))
            and gain("sim", "macro_f1") >= GATE["min_sim_f1_gain"]
            and gain("cross", "macro_f1") >= GATE["min_cross_f1_gain"]
            and gain("sim", "dice_macro_class") >= -GATE["max_sim_dice_loss"])


def run(out, runs, modes, cache=None):
    train_root, val_root = ROOT / "rendered_train", ROOT / "rendered"
    data_root = Path("data/dsad")
    train_manifest, val_manifest = read_manifest(train_root), read_manifest(val_root)
    verify_sim_splits(train_manifest, val_manifest)
    real = {k: VisionDataset(data_root, k, 512, data_cache=cache)
            for k in ("train", "validation")}
    audit = audit_records(real["train"].base.records + real["validation"].base.records, require_all_classes=False)
    config = TrainConfig(seed=SEED, num_threads=2)
    device = setup_runtime(config)
    donors = {k: backgrounds(ds, 3 if k == "train" else 2, SEED) for k, ds in real.items()}
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Use an empty output directory: {out}")
    (out / "config.json").touch(exist_ok=False)
    write_json(out / "config.json", {"seed": SEED, "recipe": RECIPE, "gate": GATE, "runs": runs, "modes": modes,
               "test_accessed": False, "roi_gt_assisted": True, "data_cache": str(cache) if cache else None,
               "environment": environment(), "split_audit": audit,
               "backgrounds": {k: [info for info, _ in rows] for k, rows in donors.items()},
               "amos_splits": train_manifest["source"]["splits"], "sim_manifests_sha256": {
               k: sha256(p / "manifest.json") for k, p in (("train", train_root), ("validation", val_root))},
               "dsad_manifests_sha256": {k: sha256(data_root / "prepared" / f"{k}.jsonl") for k in real}})
    train = RenderedROIs(train_root, train_manifest, "train")
    val = RenderedROIs(val_root, val_manifest, "validation")
    comparison = []
    for name in runs:
        source = BASE / name
        teacher, baseline_summary, base_digest = checkpoint(source, device)
        for mode in modes:
            setup_runtime(config)
            print(name, mode, flush=True)
            directory = out / f"{name}_{mode}"
            directory.mkdir()
            model, _, _ = checkpoint(source, device)
            if mode != "original":
                trace = adapt(model, teacher, mode, real["train"], train, donors["train"], device)
                write_csv(directory / "loss.csv", trace)
                atomic_checkpoint(directory / "best.pt", {"run_kind": "domain_adaptation", "steps": len(trace),
                    "config": {"model": model.name, "smoke": False, "image_size": 512},
                    "model_state": model.state_dict(), "model_metadata": model.metadata,
                    "source_sha256": base_digest, "seed": SEED, "recipe": RECIPE, "mode": mode})
            panels, rows = evaluate(model, real["validation"], val, donors["validation"], device)
            write_csv(directory / "predictions.csv", rows)
            if mode == "original":
                baseline = panels
            passed = meets_gate(baseline, panels)
            write_json(directory / "summary.json", {"run_kind": "domain_adaptation" if mode != "original" else "baseline",
                       "model": baseline_summary["model"], "task": "joint", "eligible_for_comparison": mode != "original",
                       "optimizer_steps": STEPS if mode != "original" else 0, "best_epoch": None, "mode": mode,
                       "source_sha256": base_digest, "checkpoint_sha256": sha256(directory/"best.pt") if mode != "original" else base_digest,
                       "best_validation": panels["real"], "panels": panels, "passes_improvement_gate": passed})
            flat = {"model": model.name, "mode": mode, "passes_gate": passed}
            for panel, metrics in panels.items():
                for k in ("macro_f1", "dice_macro_class"):
                    flat[f"{panel}_{k}"] = metrics[k]
            flat["cross_agreement"] = panels["cross"]["agreement_with_original"]
            comparison.append(flat)
            write_csv(out / "comparison.csv", comparison)
            del model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT.parent / "adaptation_seed311")
    parser.add_argument("--data-cache", type=Path, help="Optional ROI cache matching the current preprocessing signature")
    parser.add_argument("--runs", nargs="+", choices=JOINT, default=list(JOINT))
    parser.add_argument("--modes", nargs="+", choices=MODES[1:], default=list(MODES[1:]))
    args = parser.parse_args()
    run(args.out, args.runs, ["original", *args.modes], args.data_cache)
