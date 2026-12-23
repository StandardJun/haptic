"""baseline 표와 그림을 한 번에 다시 만든다.

실행: python scripts/make_figures.py --config configs/baseline.yaml [--rerun]
- results/<name>/curve.csv가 없거나 --rerun이면 실험부터 돌린다(explore.run_experiment).
- 결과: results/<name>/table.md, fig_budget_map_rmse.png, fig_budget_dice.png, fig_budget_dice_felt.png, fig_budget_auroc.png, map_scene*.png
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import copy
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from explore.run_experiment import run_experiment
from explore.regions import NoContactCandidate, RegionAwarePolicy, load_contact_region
from haptic import registry
from haptic.contracts import PressCommand
from mapping.viz import plot_maps

COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]  # Okabe-Ito
PRIOR_STYLE = ["-", "--", ":", "-."]
METRICS = {
    "felt_rmse": "map error: RMSE vs felt stiffness map [log10 Pa]",
    "dice_abn": "Dice vs true (projected) abnormal region",
    "detect_rate": "detection rate (abnormal scenes with any correct hit)",
    "dice_felt": "Dice vs felt abnormal region",
    "auroc": "AUROC of P(abnormal)",
    "sd_coverage": "fraction of vertices within 2 sd",
    "clean_fp": "false positive rate on clean scenes",
    "false_alarm_rate": "false alarm rate (fraction of normal vertices)",
    "logE_rmse": "RMSE vs inclusion stiffness [log10 Pa]",
}


def load_curve(path: Path) -> dict:
    """{(method, prior): {metric: array (n_seeds, n_steps)}}"""
    raw = {}
    for r in csv.DictReader(open(path)):
        raw.setdefault((r["method"], r["prior"]), {}).setdefault(int(r["seed"]), {})[int(r["step"])] = r
    out = {}
    for key, seeds in raw.items():
        steps = sorted(next(iter(seeds.values())))
        out[key] = {m: np.array([[float(seeds[s][t][m]) for t in steps] for s in sorted(seeds)]) for m in METRICS}
        out[key]["steps"] = np.array(steps)
    return out


def plot_metric(curve: dict, cfg: dict, metric: str, path: Path, subtitle: str) -> None:
    methods = [m["name"] for m in cfg["methods"]]
    priors = [p["name"] for p in cfg["priors"]]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for mi, m in enumerate(methods):
        for pi, p in enumerate(priors):
            d = curve[(m, p)]
            mean, sd = d[metric].mean(axis=0), d[metric].std(axis=0)
            ax.plot(d["steps"], mean, PRIOR_STYLE[pi % len(PRIOR_STYLE)], color=COLORS[mi], lw=1.8, label=f"{m} / {p}")
            ax.fill_between(d["steps"], mean - sd, mean + sd, color=COLORS[mi], alpha=0.12, lw=0)
    for b in cfg["budgets"]:
        ax.axvline(b, color="0.85", lw=0.8, zorder=0)
    constrained = cfg["base"].get("contact_region") is not None or any(p.get("override", {}).get("contact_region") is not None for p in cfg["priors"])
    ax.set_xlabel("offered contact budget" if constrained else "number of contacts")
    ax.set_ylabel(METRICS[metric])
    ax.set_title(f"{METRICS[metric]} vs contact budget\n{subtitle}", fontsize=9)
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_table(curve: dict, cfg: dict, path: Path, header: str) -> str:
    lines = [f"# {cfg['name']}", "", header, "",
             "| 방법 | 사전 | 예산 | 지도 RMSE(느껴지는 지도) | 탐지율 | Dice(투영 정답) | Dice(느껴지는 정답) | AUROC | 2sd 포함률 | 깨끗한 장면 오탐 |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for m in cfg["methods"]:
        for p in cfg["priors"]:
            d = curve[(m["name"], p["name"])]
            for b in cfg["budgets"]:
                i = int(np.flatnonzero(d["steps"] == b)[0])
                cells = [f"{d[k][:, i].mean():.3f} ± {d[k][:, i].std():.3f}" for k in ("felt_rmse", "detect_rate", "dice_abn", "dice_felt", "auroc", "sd_coverage", "clean_fp")]
                lines.append(f"| {m['name']} | {p['name']} | {b} | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    path.write_text(text)
    return text


def plot_example_maps(cfg: dict, out: Path) -> None:
    fc = cfg.get("figures", {})
    if not fc.get("map_scene_ids"):
        return
    c = copy.deepcopy(cfg["base"])
    c.update(copy.deepcopy(cfg["priors"][0].get("override", {})))
    method = next(m for m in cfg["methods"] if m["name"] == fc.get("map_method", cfg["methods"][0]["name"]))
    seed = cfg["seeds"][0]
    mesh = registry.build("mesh", c["mesh"])
    perception = registry.build("prior", c["prior"], seed=seed)
    scenes = registry.build("scenes", c["scenes"]).generate(mesh, perception.table(), int(c["n_scenes"]), cfg["scene_seed"])
    tissue = registry.build("tissue", c["tissue"], seed=seed)
    estimator = registry.build("estimator", c["estimator"])
    steps = fc["map_steps"]
    for sid in fc["map_scene_ids"]:
        scene = scenes[sid]
        prior = perception.for_scene(scene)
        mapper = registry.build("mapper", c["mapper"])
        policy = registry.build("policy", method["policy"], seed=seed)
        region = None
        if c.get("contact_region") is not None:
            if not isinstance(policy, RegionAwarePolicy):
                raise ValueError("Selected map policy does not support contact regions")
            region = load_contact_region(c["contact_region"], mesh, scene.scene_id)
            policy.set_contact_region(region)
        tissue.reset(scene, mesh)
        policy.reset(mesh, prior)
        smap = mapper.reset(mesh, prior)
        snaps = [(0, smap)] if 0 in steps else []
        for step in range(1, max(steps) + 1):
            try:
                v = policy.select(smap, mesh, prior, max(steps) - step + 1)
            except NoContactCandidate:
                if region is None:
                    raise
                break
            if region is not None and not region.allowed_vertices[v]:
                raise ValueError("Map policy selected a vertex outside the region")
            smap = mapper.update(estimator(tissue.press(PressCommand(scene.scene_id, v, c["press"]["max_depth_m"], c["press"]["max_force_N"]))))
            if step in steps:
                snaps.append((step, smap))
        if region is not None and (not snaps or snaps[-1][0] != smap.n_obs):
            snaps.append((smap.n_obs, smap))
        title = f"scene {scene.scene_id}: {scene.organ}, {len(scene.inclusions)} inclusion(s), tissue={c['tissue']['name']}, policy={method['name']}, top view"
        plot_maps(mesh, scene, snaps, out / f"map_scene{scene.scene_id}.png", title)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--rerun", action="store_true")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    out = Path(cfg.get("output_root", "results")) / cfg["name"]
    if args.rerun or not (out / "curve.csv").exists():
        run_experiment(cfg)
    curve = load_curve(out / "curve.csv")
    b = cfg["base"]
    subtitle = (f"{b['n_scenes']} scenes x {len(cfg['seeds'])} seeds, tissue={b['tissue']['name']}, mesh={b['mesh']['name']}; "
                "band = sd over seeds; solid/dashed = prior conditions")
    header = (f"조건: 장면 {b['n_scenes']}개(scene_seed {cfg['scene_seed']}) × 시드 {cfg['seeds']}, 조직 {b['tissue']['name']}, "
              f"메시 {b['mesh']['name']}. 값은 시드 평균 ± 시드 간 표준편차.")
    print(write_table(curve, cfg, out / "table.md", header))
    plot_metric(curve, cfg, "felt_rmse", out / "fig_budget_map_rmse.png", subtitle)
    plot_metric(curve, cfg, "dice_abn", out / "fig_budget_dice.png", subtitle)
    plot_metric(curve, cfg, "detect_rate", out / "fig_budget_detect.png", subtitle)
    plot_metric(curve, cfg, "dice_felt", out / "fig_budget_dice_felt.png", subtitle)
    plot_metric(curve, cfg, "auroc", out / "fig_budget_auroc.png", subtitle)
    plot_example_maps(cfg, out)
    print(f"결과: {out}")


if __name__ == "__main__":
    main()
