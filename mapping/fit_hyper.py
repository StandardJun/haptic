"""지도 하이퍼파라미터 고르기: 튜닝용 장면에서 격자 탐색. 

실행: python -m mapping.fit_hyper --config configs/tune.yaml
결과: results/<name>/grid.csv(조합별 점수), results/<name>/summary.md(기준별 상위 조합)

방법
1. 튜닝용 장면(평가 장면과 다른 scene_seed)마다 무작위 꼭짓점을 예산만큼 누른 관측을 미리 만든다.
   정책을 쓰지 않고 무작위로 누르는 이유: 지도가 고른 점만 보면 "지도가 스스로 고른 데이터에 지도를 맞추는" 순환이 생긴다.
2. 하이퍼파라미터 조합마다 같은 관측을 넣고 점수를 잰다.
   - log_evidence: 관측이 그 모델에서 나올 로그 확률(주변 우도). GP에서 표준으로 쓰는 기준.
   - nlpd: 누르지 않은 곳까지 포함한 모든 꼭짓점에서, 느껴지는 강성의 음의 로그 예측 확률. 낮을수록 평균도 맞고 불확실성도 정직하다.
   - coverage: 2sd 포함률(0.95가 이상적), rmse: 지도 RMSE, dice/detect/clean_fp: 이상 판정 품질.
3. 어느 기준으로 고를지는 사람이 정한다(summary.md에 기준별 1등을 나란히 적는다).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import csv
import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from explore import dataset
from explore.metrics import evaluate
from haptic import registry
from haptic.contracts import LocalStiffnessObs, PressCommand

SCORES = ["log_evidence", "nlpd", "coverage", "rmse", "dice", "detect", "clean_fp"]


def make_observations(cfg: dict) -> dict:
    """튜닝용 장면과, 장면마다 무작위로 누른 관측 목록."""
    ds = dataset.build(cfg)
    b = cfg["base"]
    prior_spec = cfg["priors"][0]["override"]["prior"]
    perception = registry.build("prior", prior_spec, seed=0)
    tissue = registry.build("tissue", b["tissue"], seed=0)
    estimator = registry.build("estimator", b["estimator"])
    budget = max(cfg["budgets"])
    obs, priors = {}, {}
    for s in ds["scenes"]:
        tissue.reset(s, ds["mesh"])
        order = np.random.default_rng([int(cfg["contact_seed"]), s.scene_id]).permutation(ds["mesh"].n_vertices)[:budget]
        obs[s.scene_id] = [estimator(tissue.press(PressCommand(s.scene_id, int(v), b["press"]["max_depth_m"], b["press"]["max_force_N"]))) for v in order]
        priors[s.scene_id] = perception.for_scene(s)
    return {**ds, "obs": obs, "priors": priors}


def score(params: dict, data: dict, budgets: list[int]) -> dict:
    """조합 하나의 점수: {(지표, 예산): 장면 평균}."""
    mapper = registry.build("mapper", {"name": "graph_gp", "params": params})
    acc = {(k, n): [] for k in SCORES for n in budgets}
    for s in data["scenes"]:
        prior, felt = data["priors"][s.scene_id], data["felt"][s.scene_id]
        mapper.reset(data["mesh"], prior)
        for i, o in enumerate(data["obs"][s.scene_id], start=1):
            smap = mapper.update(LocalStiffnessObs(o.vertex_id, o.logE_hat, o.sd_logE, o.method))
            if i not in budgets:
                continue
            m = evaluate(smap, s, felt_logE=felt, abnormal_ratio=prior.abnormal_ratio)
            err, var = smap.mean_logE - felt, smap.sd_logE**2
            acc[("log_evidence", i)].append(mapper.log_evidence)
            acc[("nlpd", i)].append(float(np.mean(0.5 * np.log(2 * np.pi * var) + 0.5 * err**2 / var)))
            acc[("coverage", i)].append(m["sd_coverage"])
            acc[("rmse", i)].append(m["felt_rmse"])
            acc[("dice", i)].append(m["dice"] if s.gt_abnormal.any() else np.nan)
            acc[("detect", i)].append(m["detected"])
            acc[("clean_fp", i)].append(m["clean_scene_false_positive"])
    return {k: float(np.nanmean(v)) for k, v in acc.items()}


_DATA: dict = {}


def _init_worker(data: dict) -> None:
    global _DATA
    _DATA = data


def _job(args) -> dict:
    params, budgets = args
    return {"params": params, **{f"{k}@{n}": v for (k, n), v in score(params, _DATA, budgets).items()}}


def run(cfg: dict, workers: int | None = None) -> Path:
    out = Path(cfg.get("output_root", "results")) / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    data = make_observations(cfg)
    names = list(cfg["grid"])
    combos = [{**cfg.get("fixed", {}), **dict(zip(names, vals))} for vals in itertools.product(*(cfg["grid"][n] for n in names))]
    if cfg.get("reference"):
        combos.append({**cfg.get("fixed", {}), **cfg["reference"]})
    budgets = [int(n) for n in cfg["budgets"]]
    with ProcessPoolExecutor(
        max_workers=workers or int(cfg.get("workers", 4)),
        initializer=_init_worker,
        initargs=(data,),
    ) as ex:
        rows = list(ex.map(_job, [(c, budgets) for c in combos]))

    cols = [f"{k}@{n}" for k in SCORES for n in budgets]
    with open(out / "grid.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(names + cols)
        for r in rows:
            w.writerow([r["params"][n] for n in names] + [f"{r[c]:.5f}" for c in cols])

    def mean_over_budgets(r, k):
        return float(np.mean([r[f"{k}@{n}"] for n in budgets]))

    def line(tag, r):
        return (f"| {tag} | " + " | ".join(str(r["params"][n]) for n in names) + " | "
                + " | ".join(f"{mean_over_budgets(r, k):.3f}" for k in SCORES) + " |")

    last = max(budgets)
    picks = [
        ("주변 우도 최대(예산 %d회)" % last, max(rows, key=lambda r: r[f"log_evidence@{last}"])),
        ("NLPD 최소(예산 평균)", min(rows, key=lambda r: mean_over_budgets(r, "nlpd"))),
        ("지도 RMSE 최소(예산 평균)", min(rows, key=lambda r: mean_over_budgets(r, "rmse"))),
        ("Dice 최대(예산 평균, 오탐 0인 것 중)", max((r for r in rows if mean_over_budgets(r, "clean_fp") == 0), key=lambda r: mean_over_budgets(r, "dice"))),
    ]
    if cfg.get("reference"):
        picks.append(("지금 기본값", rows[-1]))
    text = [f"# {cfg['name']}: 하이퍼파라미터 격자 탐색", "",
            f"조건: 튜닝용 장면 {cfg['base']['n_scenes']}개(scene_seed {cfg['scene_seed']}), 장면마다 무작위 접촉 {last}회, 조직 {cfg['base']['tissue']['name']}, "
            f"고정 설정 {cfg.get('fixed', {})}. 조합 {len(rows)}개. 값은 예산 {budgets}의 평균(log_evidence 포함).", "",
            "| 기준 | " + " | ".join(names) + " | " + " | ".join(SCORES) + " |",
            "| --- | " + " | ".join("---" for _ in names) + " | " + " | ".join("---" for _ in SCORES) + " |"]
    text += [line(tag, r) for tag, r in picks]
    (out / "summary.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/tune.yaml")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args(argv)
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out = run(config, workers=args.workers)
    print((out / "summary.md").read_text(encoding="utf-8"))
    print(f"결과: {out}")


if __name__ == "__main__":
    main()
