"""위치별 기하 편차 보정: 균질한 장기를 눌렀을 때 Hertz 추정이 위치마다 얼마나 어긋나는지 재서 뺀다.

Hertz 식은 평평하고 무한히 두꺼운 조직을 가정한다. 실제 장기는 곡률·두께·고정 위치가 꼭짓점마다 달라서
같은 재료여도 추정 강성이 위치마다 다르다(AMOS 간에서 최대–최소 차이가 병변이 만드는 차이보다 크다).
선형 탄성에서는 힘이 강성에 비례하므로 (추정 − 실제) [log10 Pa]는 배경 강성과 무관하고 위치와 형상만의 함수다.
그래서 균질 장면 한 번으로 꼭짓점별 편차를 구해 두고, 이후 관측에서 빼면 된다(FEM 실험 보정과 같은 방법).

보정값은 메시·고정 조건·탐침·압입 깊이·FEM 설정이 같을 때만 맞다. 파일에 그 조건과 메시 해시를 함께 적는다.
병변이나 정답은 쓰지 않는다. 접촉이 불가능한 꼭짓점은 infeasible로 기록하고 후보에서 뺀다.

만들기: python -m contact.geometry_calibration --mesh M.npz --region R.npz --out CAL.json [--workers 6]
쓰기:   estimator: {name: hertz_ls_calibrated, params: {calibration_path: CAL.json}}
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

from contact.mock import HertzLSEstimator
from haptic import registry
from haptic.contracts import PressCommand, Scene
from haptic.errors import InfeasibleContactError

SCHEMA = "haptic-geometry-calibration-v1"
REFERENCE_LOGE = 3.7576  # 균질 기준 재료. 편차는 이 값과 무관하다(선형 탄성)
PRESS_TIMEOUT_S = 30  # 드물게 요소 생성이 끝나지 않는 꼭짓점이 있다. 그 꼭짓점은 후보에서 뺀다(보통 1초)


def mesh_sha256(mesh) -> str:
    digest = hashlib.sha256(mesh.mesh_id.encode())
    for array in (mesh.vertices, mesh.faces, mesh.normals):
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


class CalibratedHertzEstimator:
    """hertz_ls 추정에서 그 꼭짓점의 기하 편차를 뺀다. 보정하지 않은 꼭짓점을 누르면 오류."""

    method = "hertz_ls_calibrated"

    def __init__(self, calibration_path, sd_floor: float = 0.02):
        data = json.loads(Path(calibration_path).read_text(encoding="utf-8"))
        if data.get("schema") != SCHEMA:
            raise ValueError("알 수 없는 보정 파일 형식")
        self.calibration = data
        self.bias = {int(v): float(b) for v, b in zip(data["vertex_ids"], data["bias_logE"])}
        self.base = HertzLSEstimator(sd_floor=sd_floor)

    def __call__(self, result):
        obs = self.base(result)
        if obs.vertex_id not in self.bias:
            raise ValueError(f"꼭짓점 {obs.vertex_id}는 보정값이 없다")
        return replace(obs, logE_hat=obs.logE_hat - self.bias[obs.vertex_id], method=self.method)


def _job(payload):
    mesh_spec, tissue_spec, press, vertices, cache_dir = payload
    mesh = registry.build("mesh", mesh_spec)
    tissue = registry.build("tissue", {"name": "cached", "params": {
        "tissue": tissue_spec, "cache_dir": cache_dir, "timeout_s": PRESS_TIMEOUT_S}}, seed=0)
    estimator = HertzLSEstimator()
    scene = Scene(0, "liver", REFERENCE_LOGE, [], np.zeros(mesh.n_vertices, dtype=bool),
                  np.full(mesh.n_vertices, REFERENCE_LOGE), 0, mesh.mesh_id)
    tissue.reset(scene, mesh)
    out = []
    for v in vertices:
        try:
            result = tissue.press(PressCommand(0, int(v), press["max_depth_m"], press["max_force_N"]))
            out.append((int(v), estimator(result).logE_hat - REFERENCE_LOGE, ""))
        except InfeasibleContactError as exc:  # 접촉 불가·요소 퇴화·시간 초과. 그 꼭짓점은 후보에서 뺀다
            out.append((int(v), None, str(exc)[:160]))
    return out


def calibrate(mesh_spec, tissue_spec, press, vertex_ids, cache_dir, workers=4):
    vertex_ids = [int(v) for v in vertex_ids]
    chunks = [vertex_ids[i::workers * 4] for i in range(workers * 4)]
    jobs = [(mesh_spec, tissue_spec, press, c, str(cache_dir)) for c in chunks if c]
    if workers <= 1:
        parts = [_job(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            parts = list(ex.map(_job, jobs))
    rows = sorted(r for part in parts for r in part)
    mesh = registry.build("mesh", mesh_spec)
    good = [r for r in rows if r[1] is not None and np.isfinite(r[1])]
    return {
        "schema": SCHEMA, "mesh_id": mesh.mesh_id, "mesh_sha256": mesh_sha256(mesh),
        "tissue": tissue_spec, "press": press, "reference_logE": REFERENCE_LOGE,
        "vertex_ids": [r[0] for r in good], "bias_logE": [float(r[1]) for r in good],
        "infeasible": {str(r[0]): r[2] for r in rows if r not in good},
        "definition": "bias = hertz_ls logE_hat − 실제 log10 E, 균질 장면에서 꼭짓점마다 한 번 누른 값",
    }


def default_tissue_spec(n_samples=4):
    contact = yaml.safe_load(Path("configs/contact_organ.yaml").read_text(encoding="utf-8"))
    return {"name": "fem_organ", "params": {**contact["fem"], **contact["contact_probe"], "n_samples": n_samples}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--region", required=True, help="A가 내보낸 접촉 영역 NPZ. 허용된 꼭짓점만 보정한다")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default=None, help="누르기 결과 저장 폴더(기본: <out>.cache)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-depth-m", type=float, default=0.0005)
    args = ap.parse_args(argv)
    with np.load(args.region, allow_pickle=False) as data:
        vertices = np.flatnonzero(data["allowed_vertices"]).tolist()
    result = calibrate({"name": "organ_npz", "params": {"path": args.mesh}}, default_tissue_spec(),
                       {"max_depth_m": args.max_depth_m, "max_force_N": 1.0}, vertices,
                       args.cache or args.out + ".cache", args.workers)
    Path(args.out).write_text(json.dumps(result, indent=1), encoding="utf-8")
    bias = np.array(result["bias_logE"])
    print(f"보정 {len(bias)}점, 접촉 불가 {len(result['infeasible'])}점, 편차 범위 {bias.min():.3f} ~ {bias.max():.3f}")


if __name__ == "__main__":
    main()
