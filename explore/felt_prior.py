"""장기별 사전 강성 표를 '표면에서 느껴지는 강성'으로 만든다(문헌 값 대신).

실행: python -m explore.felt_prior --config configs/pipeline_amos.yaml --out perception/organ_priors_felt_dome.yaml
      [--n-per-organ 100] [--scene-seed 2026121205] [--scene-id-start 20000] [--workers 10]

배경: 지도가 다루는 값은 탐침으로 눌렀을 때 느껴지는 강성이다. 문헌 표의 값은 영상 검사(MRE, SWE)로 잰
조직 재료의 강성이라 단위는 같아도 같은 양이 아니고, 장면의 모집단도 문헌 표와 어긋나 있을 수 있다.
그래서 평가 장면과 겹치지 않는 학습용 합성 장면을 따로 만들고, 장면마다 접촉 후보 49곳을 실제 FEM으로 눌러
느껴지는 강성의 중앙값(그 환자의 배경에 해당)을 구한 뒤, 장기별 평균과 표준편차를 사전 표로 쓴다.
중앙값을 쓰는 이유는 병변 위 몇 곳의 높은 값이 배경 추정을 끌어올리지 않게 하려는 것이다.

출력은 perception/organ_priors.yaml 과 같은 형식이라 prior의 table_path로 바로 쓸 수 있다. 이상 판정 배수(abnormal_ratio)와
'other' 장기는 문헌 표 그대로 둔다. 학습용 장면의 생성 값은 설정 파일의 평가 장면과 같고, 장면 번호와 시드만 다르다.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import copy
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from explore import fem_method as fm
from haptic import registry
from haptic.contracts import PressCommand

LITERATURE = Path(__file__).resolve().parents[1] / "perception" / "organ_priors.yaml"


def _job(payload):
    cfg, scene_seed, id_start, start, stop, cache_dir = payload
    base = cfg["base"]
    mesh = registry.build("mesh", base["mesh"])
    table = registry.build("prior", {"name": "segformer_prior", "params": {"domain": "sim"}}, seed=0).table()  # 문헌 표로 장면을 만든다
    spec = copy.deepcopy(base["scenes"])
    spec["params"]["scene_id_start"] = id_start
    scenes = registry.build("scenes", spec).generate(mesh, table, stop, scene_seed)[start:stop]
    tissue = registry.build("tissue", {"name": "cached", "params": {"tissue": base["tissue"], "cache_dir": cache_dir}}, seed=0)
    estimator = registry.build("estimator", base["estimator"])
    sites = sorted(fm.allowed_vertex_ids())
    rows = []
    for scene in scenes:
        tissue.reset(scene, mesh)
        felt = [estimator(tissue.press(PressCommand(scene.scene_id, v, base["press"]["max_depth_m"], base["press"]["max_force_N"]))).logE_hat
                for v in sites]
        rows.append((scene.scene_id, scene.organ, float(np.median(felt)), float(scene.background_logE), len(scene.inclusions)))
    return rows


def build(cfg, n_per_organ, scene_seed, id_start, cache_dir, workers):
    n = 3 * int(n_per_organ)
    chunk = 12
    jobs = [(cfg, scene_seed, id_start, a, min(a + chunk, n), cache_dir) for a in range(0, n, chunk)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = [r for part in ex.map(_job, jobs) for r in part]
    table = yaml.safe_load(LITERATURE.read_text(encoding="utf-8"))
    report = {}
    for organ in ("liver", "spleen", "pancreas"):
        felt = np.array([r[2] for r in rows if r[1] == organ])
        true = np.array([r[3] for r in rows if r[1] == organ])
        literature = table["organs"][organ]
        report[organ] = {"n_scenes": int(len(felt)), "felt_mu": float(felt.mean()), "felt_sd": float(felt.std(ddof=1)),
                         "literature_mu": float(literature["mu_logE"]), "literature_sd": float(literature["sd_logE"]),
                         "felt_minus_true_background_mean": float((felt - true).mean())}
        table["organs"][organ] = {
            "mu_logE": round(float(felt.mean()), 4), "sd_logE": round(float(felt.std(ddof=1)), 4),
            "modality": "simulated probe indentation (FEM, 0.5 mm) + Hertz fit",
            "source": (f"empirical felt stiffness on {len(felt)} synthetic {organ} training scenes "
                       f"(scene_seed {scene_seed}, ids from {id_start}; median over 49 contact sites per scene; explore/felt_prior.py)"),
            "literature_mu_logE": float(literature["mu_logE"]), "literature_sd_logE": float(literature["sd_logE"]),
        }
    return table, report, rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-per-organ", type=int, default=100)
    ap.add_argument("--scene-seed", type=int, default=2026121205)
    ap.add_argument("--scene-id-start", type=int, default=20000)
    ap.add_argument("--cache", default="results/felt_prior_cache")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    table, report, rows = build(cfg, args.n_per_organ, args.scene_seed, args.scene_id_start, args.cache, args.workers)
    header = ("# 장기별 사전 강성 표: 표면에서 느껴지는 강성 기준(문헌 값 아님). explore/felt_prior.py 가 만든 파일이다.\n"
              f"# 학습용 합성 장면 {len(rows)}개(scene_seed {args.scene_seed}, 번호 {args.scene_id_start}–), 설정 {args.config} 의 장면 생성 값.\n"
              "# 조건: dome 225점, 접촉 후보 49곳, FEM 압입 0.5 mm, hertz_ls. 다른 메시·탐침·압입에서는 다시 만들어야 한다.\n"
              "# liver·spleen·pancreas 의 mu_logE, sd_logE 만 바꿨다. abnormal_ratio 와 other 는 문헌 표(perception/organ_priors.yaml) 그대로다.\n")
    Path(args.out).write_text(header + yaml.safe_dump(table, allow_unicode=True, sort_keys=False), encoding="utf-8")
    for organ, r in report.items():
        print(f"{organ:9} n={r['n_scenes']}  느껴지는 강성 평균 {r['felt_mu']:.4f} (문헌 {r['literature_mu']:.4f})  "
              f"표준편차 {r['felt_sd']:.4f} (문헌 {r['literature_sd']:.4f})  느껴지는 값 − 실제 배경 {r['felt_minus_true_background_mean']:+.4f}")


if __name__ == "__main__":
    main()
