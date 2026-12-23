"""Train a small RGB-logit correction on model-predicted masks from independent training patients."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from perception.adapt_organ_rgb import BATCH, batch_of, evaluate, meets_gate
from perception.adaptation_data import RenderedROIs, backgrounds, read_manifest, verify_sim_splits
from perception.diagnose_liver_rgb import write_csv
from perception.dsad_data import audit_records
from perception.evaluate_organ_rgb import JOINT, ROOT, checkpoint
from perception.train_vision import TrainConfig, atomic_checkpoint, setup_runtime, write_json
from perception.vision_cache import sha256
from perception.vision_data import VisionDataset, balanced_indices
from perception.vision_models import MaskClassResidual


@torch.no_grad()
def extract(model, samples, device):
    logits, silhouettes, labels, ids = [], [], [], []
    pending = []
    def flush():
        batch = batch_of(pending, device)
        output = model(batch["image"])
        logits.append(output["class_logits"])
        silhouettes.append(MaskClassResidual.silhouette(output["mask_logits"]))
        labels.append(batch["label"])
        ids.extend(batch["sample_id"])
        pending.clear()

    for s in samples:
        pending.append(s)
        if len(pending) == BATCH:
            flush()
    if pending:
        flush()
    return torch.cat(logits), torch.cat(silhouettes), torch.cat(labels), ids


def refine(root, name, *, half_correction=False):
    plan = json.loads((root / "config.json").read_text())
    seed, steps = plan["seed"], 320
    device = setup_runtime(TrainConfig(seed=seed, num_threads=2))
    parent = root / f"{name}_real_anchored_mixed"
    mode = "mask_refined_half" if half_correction else "mask_refined"
    directory = root / f"{name}_{mode}"
    if directory.exists():
        raise FileExistsError(directory)
    model, parent_info, parent_sha = checkpoint(parent, device)
    if model.mask_class_residual is not None:
        raise ValueError("The parent must expose its original RGB classifier logits")
    dsad = Path("data/dsad")
    real_train, real_eval = (VisionDataset(dsad, k, 512) for k in ("train", "validation"))
    audit_records(real_train.base.records + real_eval.base.records, require_all_classes=False)
    paths = {"train": ROOT/"rendered_train", "validation": ROOT/"rendered"}
    manifests = {k: read_manifest(p) for k, p in paths.items()}
    verify_sim_splits(manifests["train"], manifests["validation"])
    for k, p in paths.items():
        if (sha256(p/"manifest.json") != plan["sim_manifests_sha256"][k]
                or sha256(dsad/"prepared"/f"{k}.jsonl") != plan["dsad_manifests_sha256"][k]):
            raise ValueError("Dataset changed since the parent run")
    eval_patches = backgrounds(real_eval, 2, seed)
    if json.loads(json.dumps([info for info, _ in eval_patches])) != plan["backgrounds"]["validation"]:
        raise ValueError("Validation backgrounds differ from the parent run")
    directory.mkdir()
    if half_correction:
        full, info, digest = checkpoint(root / f"{name}_mask_refined", device)
        if info["parent_sha256"] != parent_sha or full.mask_class_residual is None:
            raise ValueError("Full-strength correction must have the same parent")
        head = full.mask_class_residual
        with torch.no_grad():
            head.layers[-1].weight.mul_(.5)
            head.layers[-1].bias.mul_(.5)
        write_json(directory / "shape_recipe.json", {"full_checkpoint_sha256": digest, "strength": .5,
                   "additional_steps": 0, "fitted_head_updates": steps, "test_accessed": False})
    else:
        train_patches = backgrounds(real_train, 3, seed)
        if json.loads(json.dumps([info for info, _ in train_patches])) != plan["backgrounds"]["train"]:
            raise ValueError("Training backgrounds differ from the parent run")
        sim_train = RenderedROIs(paths["train"], manifests["train"], "train")
        head = train_head(model, real_train, sim_train, train_patches, directory, device, seed, steps, parent_sha)
        del sim_train
    model.mask_class_residual = head.eval()
    total_steps = parent_info["optimizer_steps"] + steps
    atomic_checkpoint(directory/"best.pt", {"run_kind": "domain_adaptation", "steps": total_steps,
                      "config": {"model": model.name, "smoke": False, "image_size": 512, "mask_class_residual": True},
                      "model_state": model.state_dict(), "model_metadata": model.metadata, "seed": seed,
                      "source_sha256": parent_info["source_sha256"], "parent_sha256": parent_sha})
    val = RenderedROIs(paths["validation"], manifests["validation"], "validation")
    panels, predictions = evaluate(model, real_eval, val, eval_patches, device)
    before = json.loads((root/f"{name}_original"/"summary.json").read_text())["panels"]
    for key, panel in panels.items():
        if abs(panel["dice_macro_class"] - parent_info["panels"][key]["dice_macro_class"]) > 1e-10:
            raise ValueError("Frozen mask branch produced different masks")
    write_csv(directory/"predictions.csv", predictions)
    write_json(directory/"summary.json", {"run_kind": "domain_adaptation", "model": model.name, "task": "joint",
               "eligible_for_comparison": True, "mode": mode, "optimizer_steps": total_steps,
               "head_updates": steps, "parent": parent.name, "parent_sha256": parent_sha, "best_epoch": None,
               "source_sha256": parent_info["source_sha256"], "checkpoint_sha256": sha256(directory/"best.pt"),
               "panels": panels, "best_validation": panels["real"], "passes_improvement_gate": meets_gate(before, panels)})


def train_head(model, real_train, sim_train, train_patches, directory, device, seed, steps, parent_sha):
    rng = np.random.default_rng(seed)
    real_idx = balanced_indices(real_train.base.records, 1024, seed)
    real = extract(model, (real_train[i] for i in real_idx), device)
    choices = rng.integers(len(train_patches), size=(len(sim_train.rows), 2))
    def simulated():
        for i in range(len(sim_train.rows)):
            yield sim_train.sample(i)
            for donor in choices[i]:
                yield sim_train.sample(i, train_patches[donor][1])
    sim = extract(model, simulated(), device)
    head = MaskClassResidual().to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.002, weight_decay=.01)
    trace = []
    for step in range(1, steps+1):
        loss = torch.zeros((), device=device)
        for domain, (logits, silhouettes, labels, _) in enumerate((real, sim)):
            idx = torch.randint(len(labels), (48,), device=device)
            target = head(logits[idx], silhouettes[idx])
            loss = loss + F.cross_entropy(target, labels[idx])
            if domain == 0:
                # Keep the pretrained RGB judgment on real examples while learning the mask correction.
                loss = loss + 4 * F.kl_div((target/2).log_softmax(1), (logits[idx]/2).softmax(1), reduction="batchmean")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        trace.append({"step": step, "loss": float(loss.detach())})
    write_csv(directory / "loss.csv", trace)
    write_json(directory / "shape_recipe.json", {"parent_sha256": parent_sha, "seed": seed,
               "optimized": "mask_class_residual only", "steps": steps, "lr": .002, "weight_decay": .01,
               "real_per_batch": 48, "sim_per_batch": 48, "training_dsad_sample_ids": real[3],
               "training_amos_sample_ids": sim[3], "training_background_indices": choices.tolist(),
               "test_accessed": False, "input": "RGB only; 16x16 predicted-mask probabilities and four RGB probabilities"})
    return head


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("run", choices=JOINT)
    parser.add_argument("--half-correction", action="store_true", help="Apply half the already fitted logit correction")
    args = parser.parse_args()
    refine(args.root, args.run, half_correction=args.half_correction)
