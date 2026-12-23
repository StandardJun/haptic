"""강성 지도를 단순 보간과 비교한다. 정답은 표면에서 느껴지는 강성(explore/felt_map_eval.py 와 같다).

실행: python -m explore.felt_map_baselines --config configs/felt_map_prior_table_single.yaml \\
          --condition image_felt_table --out results/felt_map_baselines_single
결과: <out>/rows.csv (장면 × 접촉 횟수), <out>/summary.csv (접촉 횟수별 장면 평균)

같은 장면, 같은 정책이 고른 같은 접촉 위치와 같은 측정값에서 지도만 바꿔 잰다.
    gp        graph GP 지도의 평균
    constant  지금까지 잰 값의 중앙값 하나로 채운 지도
    nearest   가장 가까운 누른 점의 측정값(직선 거리)
    idw       역거리 가중 보간(가중치 1/거리², 누른 점 전부)
RMSE [log10 Pa]를 두 범위에서 잰다: 정답이 있는 모든 꼭짓점(all), 그중 아직 누르지 않은 꼭짓점(unpressed).
누른 꼭짓점에서는 nearest와 idw가 측정값을 그대로 돌려주므로(측정이 곧 정답) 공정한 비교는 unpressed다.
접촉 위치는 graph GP 지도를 보는 정책이 고른 것이다. 보간법에 맞춘 위치 선택은 아니다.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import copy
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from explore.felt_map_eval import felt_map, interior_vertices
from explore.regions import NoContactCandidate
from explore.run_episode import Episode

METHODS = ("gp", "constant", "nearest", "idw")
FIELDS = ["scene_id", "organ", "n_inclusions", "step"] + [f"{m}_rmse_{scope}" for m in METHODS for scope in ("all", "unpressed")]


def _rmse(error):
    return float(np.sqrt(np.mean(error ** 2))) if error.size else float("nan")


def interpolate(mesh, vertices, values):
    """(nearest, idw) 지도. vertices: 누른 꼭짓점, values: 그 측정값. 같은 꼭짓점을 다시 눌렀으면 마지막 값을 쓴다."""
    latest = dict(zip(vertices, values))
    ids = np.fromiter(latest, dtype=int)
    measured = np.array([latest[i] for i in ids])
    distance = np.linalg.norm(mesh.vertices[:, None, :] - mesh.vertices[ids][None, :, :], axis=2)
    nearest = measured[distance.argmin(axis=1)]
    weight = 1.0 / np.maximum(distance, 1e-12) ** 2
    idw = (weight @ measured) / weight.sum(axis=1)
    idw[ids] = measured
    return nearest, idw


def _job(payload):
    cfg, condition, start, stop = payload
    c = copy.deepcopy(cfg["base"])
    c.update(prior=copy.deepcopy(condition["prior"]), seed=condition["seeds"][0], scene_seed=cfg["scene_seed"], n_scenes=stop)
    if "contact_region" in condition:
        c["contact_region"] = copy.deepcopy(condition["contact_region"])
    if "mapper_params" in condition:
        c["mapper"]["params"] = {**c["mapper"]["params"], **condition["mapper_params"]}
    c["tissue"] = {"name": "cached", "params": {"tissue": c["tissue"], "cache_dir": cfg["cache_dir"]}}
    episode = Episode(c)
    rows = []
    for scene in episode.scenes[start:stop]:
        episode.reset(scene)
        felt = felt_map(episode, scene, interior_vertices(episode.mesh, float(cfg.get("felt_margin_m", 0.005))))
        ok = np.isfinite(felt)
        vertices, values, exhausted = [], [], False
        for step in range(episode.budget + 1):
            if step and not exhausted:
                try:
                    result, obs = episode.next_contact(episode.budget - step + 1)
                    vertices.append(int(result.command.vertex_id))
                    values.append(float(obs.logE_hat))
                except NoContactCandidate:
                    exhausted = True
            unpressed = ok.copy()
            unpressed[vertices] = False
            maps = {"gp": episode.smap.mean_logE}
            if vertices:
                maps["constant"] = np.full(len(felt), np.median(values))
                maps["nearest"], maps["idw"] = interpolate(episode.mesh, vertices, values)
            row = {"scene_id": scene.scene_id, "organ": scene.organ, "n_inclusions": len(scene.inclusions), "step": step}
            for method in METHODS:
                for scope, mask in (("all", ok), ("unpressed", unpressed)):
                    row[f"{method}_rmse_{scope}"] = _rmse(maps[method][mask] - felt[mask]) if method in maps else float("nan")
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--condition", default="image_felt_table")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--n-scenes", type=int, default=None)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    condition = next(c for c in cfg["conditions"] if c["name"] == args.condition)
    n, chunk = int(args.n_scenes or cfg["base"]["n_scenes"]), int(cfg.get("scene_chunk", 9))
    jobs = [(cfg, condition, a, min(a + chunk, n)) for a in range(0, n, chunk)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for part in pool.map(_job, jobs) for row in part]
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "rows.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    keys = FIELDS[4:]
    with (args.out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "n_scenes"] + keys)
        writer.writeheader()
        for step in sorted({r["step"] for r in rows}):
            part = [r for r in rows if r["step"] == step]
            writer.writerow({"step": step, "n_scenes": len(part),
                             **{k: float(np.nanmean([r[k] for r in part])) if np.isfinite([r[k] for r in part]).any() else float("nan") for k in keys}})
    print(f"{len(rows)} rows → {args.out}")


if __name__ == "__main__":
    main()
