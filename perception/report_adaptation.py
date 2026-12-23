"""Summarize joint validation, background swaps, and the candidate that passes the declared gate."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from perception.diagnose_liver_rgb import write_csv
from perception.dsad_data import LABELS, target_label
from perception.train_vision import write_json


def background_table(rows, donors):
    groups = defaultdict(list)
    native = {r["sample"]: r["predicted"] for r in rows if r["panel"] == "sim"}
    for row in rows:
        if row["panel"] == "cross":
            groups[row["target"], donors[row["background"]]].append(row)
    expected = {(target, background) for target in LABELS for background in set(donors.values())}
    if set(groups) != expected:
        raise ValueError("Incomplete target by surrounding-organ comparison")
    result = []
    for (target, background), sub in groups.items():
        n = len(sub)
        result.append({"target": target, "background_source_organ": background, "samples": n,
                       "correct": sum(r["predicted"] == target for r in sub),
                       "predicted_liver": sum(r["predicted"] == "liver" for r in sub),
                       "predicts_background_organ": sum(r["predicted"] == target_label(background) for r in sub),
                       "unchanged_from_original": sum(r["predicted"] == native[r["sample"]] for r in sub),
                       "dice": float(np.mean([float(r["dice"]) for r in sub]))})
    return result


def plot(path, candidates):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from perception.adapt_organ_rgb import meets_gate

    names = {"segformer_b0": "SegFormer-B0", "mobilenetv4_unet": "MobileNetV4 + U-Net"}
    fig, axes = plt.subplots(len(candidates), 2, figsize=(10, 3.1*len(candidates)), squeeze=False,
                             layout="constrained")
    for (name, scores), axs in zip(candidates.items(), axes):
        passing = [mode for mode in scores if meets_gate(scores["original"], scores[mode])]
        best = max(passing, key=lambda mode: (min(p["macro_f1"] for p in scores[mode].values()),
                   min(p["dice_macro_class"] for p in scores[mode].values())), default=None)
        for ax, metric, title in zip(axs, ("macro_f1", "dice_macro_class"), ("Macro-F1", "Class-mean Dice")):
            x = np.arange(3)
            series = [("original", "Original", "#818d9a"), ("mixed", "Mixed training", "#257468")]
            if best and best != "mixed":
                series.append((best, "Best passing model", "#be7345"))
            width = .78 / len(series)
            for i, (mode, label, color) in enumerate(series):
                values = [scores[mode][p][metric] for p in ("real", "sim", "cross")]
                bars = ax.bar(x + (i-(len(series)-1)/2)*width, values, width*.94, label=label, color=color)
                ax.bar_label(bars, fmt="%.2f", fontsize=8)
            ax.set(xticks=x, xticklabels=["Real DSAD", "AMOS", "Swapped background"],
                   ylim=(0, 1.14), ylabel=title + " [0–1]", title=names[name])
    axes[0, 0].legend(fontsize=8, loc="lower left")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def score_unseen_views(root, stress_root, directory, source_run, plan):
    import torch
    from perception.adapt_organ_rgb import score_batches
    from perception.adaptation_data import RenderedROIs, read_manifest
    from perception.evaluate_organ_rgb import BASE, checkpoint
    from perception.vision_cache import sha256

    manifest = read_manifest(stress_root)
    ids = plan["amos_splits"]["validation"]
    if ("novel_camera" not in manifest or manifest["source"]["splits"] != plan["amos_splits"]
            or {r["subject"] for r in manifest["rows"]} != set(ids)
            or any(r["split"] != "validation" for r in manifest["rows"])):
        raise ValueError("Expected separate camera renders of the same held-out validation subjects")
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = RenderedROIs(stress_root, manifest, "validation")
    expected = {r["sample"] for r in csv_rows(root / directory / "predictions.csv") if r["panel"] == "sim"}
    if len(dataset.rows) != len(expected) or {r["sample"] for r in dataset.rows} != expected:
        raise ValueError("Camera stress panel does not match the selected validation cases")
    all_rows, scores = [], {}
    for name, run in (("original", BASE / source_run), ("adapted", root / directory)):
        model, _, digest = checkpoint(run, device)
        samples = ((dataset.sample(i), "") for i in range(len(dataset.rows)))
        metrics, rows = score_batches(model, samples, device, "novel_views")
        scores[name] = {"checkpoint_sha256": digest, "metrics": metrics}
        all_rows.extend(dict(condition=name, **row) for row in rows)
    write_csv(root / "novel_views_predictions.csv", all_rows)
    write_json(root / "novel_views.json", {"candidate": directory, "used_for_selection": False,
               "manifest_sha256": sha256(stress_root/"manifest.json"), "camera": manifest["novel_camera"],
               "scores": scores})


def csv_rows(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def report(root, stress_root=None):
    plan = json.loads((root / "config.json").read_text())
    donors = {d["sample"]: d["organ"] for d in plan["backgrounds"]["validation"]}
    cells, candidates, passing, comparison = [], defaultdict(dict), [], []
    for run in plan["runs"]:
        modes = list(plan["modes"])
        for extra in ("retained_mixed", "real_anchored_mixed", "mask_refined", "mask_refined_half"):
            if (root / f"{run}_{extra}" / "summary.json").is_file():
                modes.append(extra)
        for mode in modes:
            directory = root / f"{run}_{mode}"
            summary = json.loads((directory / "summary.json").read_text())
            rows = csv_rows(directory / "predictions.csv")
            for row in background_table(rows, donors):
                cells.append({"run": run, "mode": mode, **row})
            panels = summary["panels"]
            candidates[summary["model"]][mode] = panels
            comparison.append({"model": summary["model"], "mode": mode, "passes_gate": summary["passes_improvement_gate"],
                **{f"{panel}_{key}": values[key] for panel, values in panels.items()
                   for key in ("macro_f1", "dice_macro_class")}, "cross_agreement": panels["cross"]["agreement_with_original"]})
            if summary["passes_improvement_gate"]:
                min_f1 = min(p["macro_f1"] for p in panels.values())
                min_dice = min(p["dice_macro_class"] for p in panels.values())
                passing.append((min_f1, min_dice, directory.name))
    write_csv(root / "background_by_target.csv", cells)
    write_csv(root / "all_conditions.csv", comparison)
    selected = max(passing)[2] if passing else None
    write_json(root / "selection.json", {"candidate": selected, "passing": [p[2] for p in sorted(passing, reverse=True)],
               "rule": "Pass the configured deltas against own baseline, then maximize the worst panel Macro-F1; break ties by worst panel class-mean Dice.",
               "panels": ["real", "sim", "cross"], "test_accessed": False})
    if all("mixed" in scores for scores in candidates.values()):
        plot(root / "validation.png", candidates)
    if selected and stress_root:
        source_run = next(run for run in plan["runs"] if selected.startswith(run + "_"))
        score_unseen_views(root, stress_root, selected, source_run, plan)
    print("Selected validation candidate:", selected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--stress-root", type=Path)
    args = parser.parse_args()
    report(args.root, args.stress_root)
