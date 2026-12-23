"""Sequential full-data candidate runs with automatic epoch-boundary resume."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, replace
import gc
import json
from pathlib import Path
import time

import torch
import yaml

from perception.compare_vision import collect_runs
from perception.train_vision import load_config, run_training, write_json

JOBS = (("resnet18", "classification"), ("segformer_b0", "joint"),
        ("mobilenetv4_unet", "joint"), ("segformer_b0", "classification"),
        ("mobilenetv4_unet", "classification"))


def make_plan(base, out, seed):
    if base.smoke or any(getattr(base, name) is not None for name in
                         ("train_limit", "validation_limit", "max_train_batches", "max_validation_batches")):
        raise ValueError("The experiment queue requires full-data training")
    return [replace(base, model=model, task=task, seed=seed,
                    out=str(Path(out) / f"{model}_{task}_seed{seed}")).validate()
            for model, task in JOBS]


def run_experiments(base, out, seed=0):
    out = Path(out)
    plan = make_plan(base, out, seed)
    out.mkdir(parents=True, exist_ok=True)
    plan_value = [asdict(config) for config in plan]
    if (out / "plan.json").exists():
        if json.loads((out / "plan.json").read_text(encoding="utf-8")) != plan_value:
            raise ValueError("Existing experiment plan differs; choose another output root")
    else:
        write_json(out / "plan.json", plan_value)
        (out / "base_config.yaml").write_text(yaml.safe_dump(asdict(base), sort_keys=False), encoding="utf-8")
    results = []
    started = time.perf_counter()
    for index, config in enumerate(plan):
        directory = Path(config.out)
        state = {"status": "running", "current_job": index + 1, "total_jobs": len(plan),
                 "model": config.model, "task": config.task, "seed": seed,
                 "run": config.out, "completed": results}
        write_json(out / "progress.json", state)
        if (directory / "summary.json").exists():
            summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
            saved = load_config(directory / "config.yaml")
            if saved != config:
                raise ValueError("Saved job configuration differs from queue plan")
            if summary.get("eligible_for_comparison"):
                results.append(summary)
                continue
        resume = directory / "last.pt"
        print(json.dumps({"job_started": index + 1, "model": config.model, "task": config.task,
                          "resume": resume.exists(), "out": config.out}), flush=True)
        try:
            summary = run_training(config, resume=resume if resume.exists() else None)
        except Exception as error:
            state.update(status="failed", error=f"{type(error).__name__}: {error}")
            write_json(out / "progress.json", state)
            raise
        results.append(summary)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    compatibility_path = out / "source_compatibility.json"
    compatibility = json.loads(compatibility_path.read_text(encoding="utf-8")) if compatibility_path.exists() else None
    rows, protocol = collect_runs([config.out for config in plan], source_compatibility=compatibility)
    with (out / "validation.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(out / "protocol.json", protocol)
    report = {"status": "completed", "seed": seed, "completed_jobs": len(results),
              "runs": results, "test_accessed": False, "validation_rows": rows,
              "elapsed_seconds_this_invocation": time.perf_counter() - started,
              "interpretation": "Single-seed validation comparison; no test evaluation or final deployment selection"}
    write_json(out / "summary.json", report)
    write_json(out / "progress.json", {"status": "completed", "completed_jobs": len(results), "test_accessed": False})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/perception_vision.yaml")
    parser.add_argument("--out", default="results/perception_vision/full_seed0_20261120")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run_experiments(load_config(args.config), args.out, args.seed)


if __name__ == "__main__":
    main()
