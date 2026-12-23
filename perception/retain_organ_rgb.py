"""Interpolate a mixed checkpoint toward its DSAD initialization and remeasure all three validation panels."""

import argparse
import json
from pathlib import Path

import torch

from perception.adapt_organ_rgb import evaluate, meets_gate
from perception.adaptation_data import RenderedROIs, backgrounds, read_manifest
from perception.diagnose_liver_rgb import write_csv
from perception.evaluate_organ_rgb import BASE, JOINT, ROOT, checkpoint
from perception.train_vision import TrainConfig, atomic_checkpoint, setup_runtime, write_json
from perception.vision_cache import sha256
from perception.vision_data import VisionDataset


def retain(root, name, anchor="original"):
    config = json.loads((root / "config.json").read_text())
    mode = "retained_mixed" if anchor == "original" else "real_anchored_mixed"
    directory = root / f"{name}_{mode}"
    source = root / f"{name}_mixed"
    before = json.loads((root / f"{name}_original" / "summary.json").read_text())["panels"]
    device = setup_runtime(TrainConfig(seed=config["seed"], num_threads=2))
    model, source_summary, mixed_sha = checkpoint(source, "cpu")
    base, _, base_sha = checkpoint(BASE / name, "cpu")
    if base_sha != source_summary["source_sha256"]:
        raise ValueError("The mixed checkpoint and its DSAD initialization must match")
    anchor_sha = base_sha
    if anchor == "real_only":
        base, anchor_summary, anchor_sha = checkpoint(root / f"{name}_real_only", "cpu")
        if anchor_summary["source_sha256"] != base_sha:
            raise ValueError("Anchor and mixed model must share the same DSAD initialization")
    mix_fraction = .75
    starting_state = base.state_dict()
    with torch.no_grad():
        for key, value in model.state_dict().items():
            original = starting_state[key]
            if value.is_floating_point():
                value.copy_(torch.lerp(original, value, mix_fraction))
            elif not torch.equal(value, original):
                raise ValueError(f"Unexpected non-floating buffer change in {key}")
    model = model.to(device)
    path = ROOT / "rendered"
    if sha256(path/"manifest.json") != config["sim_manifests_sha256"]["validation"]:
        raise ValueError("Changed AMOS validation set")
    ds = VisionDataset("data/dsad", "validation", 512)
    if sha256(ds.base.root/"prepared"/"validation.jsonl") != config["dsad_manifests_sha256"]["validation"]:
        raise ValueError("Changed DSAD validation set")
    donors = backgrounds(ds, 2, config["seed"])
    if json.loads(json.dumps([d for d, _ in donors])) != config["backgrounds"]["validation"]:
        raise ValueError("Changed validation backgrounds")
    val = RenderedROIs(path, read_manifest(path), "validation")
    directory.mkdir(exist_ok=False)
    panels, predictions = evaluate(model, ds, val, donors, device)
    write_csv(directory / "predictions.csv", predictions)
    steps = source_summary["optimizer_steps"]
    atomic_checkpoint(directory/"best.pt", {"run_kind": "domain_adaptation", "steps": steps,
                      "config": {"model": model.name, "smoke": False, "image_size": 512},
                      "model_state": model.state_dict(), "model_metadata": model.metadata, "source_sha256": base_sha,
                      "mixed_sha256": mixed_sha, "anchor_sha256": anchor_sha, "mixed_fraction": mix_fraction, "mode": mode})
    write_json(directory / "summary.json", {"run_kind": "domain_adaptation", "model": model.name, "task": "joint",
               "eligible_for_comparison": True, "mode": mode, "optimizer_steps": steps,
               "anchor": anchor, "anchor_sha256": anchor_sha, "parent_training_updates": steps*(2 if anchor=="real_only" else 1),
               "additional_steps_after_mixed": 0, "mixed_fraction": mix_fraction, "source_sha256": base_sha,
               "mixed_sha256": mixed_sha, "checkpoint_sha256": sha256(directory/"best.pt"), "best_epoch": None,
               "best_validation": panels["real"], "panels": panels, "passes_improvement_gate": meets_gate(before, panels)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("run", choices=JOINT)
    parser.add_argument("--anchor", choices=("original", "real_only"), default="original")
    args = parser.parse_args()
    retain(args.root, args.run, args.anchor)
