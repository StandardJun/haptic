"""Hamlyn 표면에서 사전 조건별 접촉 횟수 대 Dice / 표면 강성 RMSE 곡선(흑백)과 요약표를 만든다.

실행: python scripts/make_hamlyn_prior_figure.py [--rows experiments/hamlyn_prior/rows.csv]
결과: experiments/hamlyn_prior/summary.csv, docs/figs/pipeline/hamlyn_prior.png
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 220})
STYLE = {"no_prior": ("no organ prior", "--"), "organ_known": ("organ known (best-case prior)", "-")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", default="experiments/hamlyn_prior/rows.csv", type=Path)
    parser.add_argument("--summary", default="experiments/hamlyn_prior/summary.csv", type=Path)
    parser.add_argument("--out", default="docs/figs/pipeline/hamlyn_prior.png", type=Path)
    args = parser.parse_args()
    values = defaultdict(dict)
    with args.rows.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            values[(row["condition"], row["case"])][int(row["step"])] = (float(row["dice"]), float(row["surface_rmse"]))
    cases = sorted({case for _, case in values})
    steps = np.arange(1 + max(max(v) for v in values.values()))
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.1), constrained_layout=True)
    summary = []
    for condition, (label, line) in STYLE.items():
        if not any(key[0] == condition for key in values):
            continue
        data = np.array([[values[(condition, case)][s] for s in steps] for case in cases])  # (장면, 스텝, 2)
        mean, sd = data.mean(axis=0), data.std(axis=0, ddof=1)
        axes[0].plot(steps, mean[:, 0], "k", ls=line, lw=1.6, label=label)
        axes[1].plot(steps, mean[:, 1], "k", ls=line, lw=1.6)
        axes[2].plot(steps[:11], mean[:11, 1], "k", ls=line, lw=1.6, marker="o", ms=3)
        summary += [{"condition": condition, "step": int(s), "n_scenes": len(cases), "dice_mean": mean[s, 0],
                     "dice_sd": sd[s, 0], "surface_rmse_mean": mean[s, 1], "surface_rmse_sd": sd[s, 1]} for s in steps]
    axes[0].set_title("Dice")
    axes[1].set_title(r"Surface-stiffness RMSE [log$_{10}$ Pa]")
    axes[2].set_title("RMSE, first 10 presses")
    for ax in axes:
        ax.set_xlabel("number of presses")
    axes[0].legend(frameon=False, loc="lower right")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    with args.summary.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(f"{len(cases)} scenes → {args.out}, {args.summary}")


if __name__ == "__main__":
    main()
