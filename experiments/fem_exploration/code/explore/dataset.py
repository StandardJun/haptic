"""평가용 합성 데이터셋: 장면(정답 포함) + 느껴지는 강성 지도.

실제 데이터가 없으므로 장면을 생성한다. scene_seed가 같으면 언제나 같은 데이터셋이 나온다.
느껴지는 강성 지도 = 잡음 없는 조직(reference_tissue)에서 모든 꼭짓점을 한 번씩 눌러 국소 강성을 추정한 것.

실행: python -m explore.dataset --config configs/baseline.yaml
결과: results/<name>/dataset.npz, dataset_card.md
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from haptic import registry
from haptic.contracts import PressCommand, Scene, SurfaceMesh


def felt_map(tissue, estimator, mesh: SurfaceMesh, scene: Scene, max_depth_m: float) -> np.ndarray:
    tissue.reset(scene, mesh)
    return np.array([estimator(tissue.press(PressCommand(scene.scene_id, v, max_depth_m, 1e9))).logE_hat for v in range(mesh.n_vertices)])


def build(cfg: dict) -> dict:
    """cfg: 실험 설정(configs/baseline.yaml 형식). 반환: mesh, table, scenes, felt {scene_id: (N,)}."""
    b = cfg["base"]
    mesh = registry.build("mesh", b["mesh"])
    table = registry.build("prior", cfg["priors"][0]["override"]["prior"], seed=0).table()
    scenes = registry.build("scenes", b["scenes"]).generate(mesh, table, int(b["n_scenes"]), int(cfg["scene_seed"]))
    tissue = registry.build("tissue", cfg.get("reference_tissue", b["tissue"]))
    estimator = registry.build("estimator", b["estimator"])
    felt = {s.scene_id: felt_map(tissue, estimator, mesh, s, float(b["press"]["max_depth_m"])) for s in scenes}
    return {"mesh": mesh, "table": table, "scenes": scenes, "felt": felt}


def save(ds: dict, path: Path) -> None:
    scenes, mesh = ds["scenes"], ds["mesh"]
    inc = np.full((len(scenes), 2, 5), np.nan)  # 내포물 최대 2개: 중심 xyz, 반지름, logE
    for i, s in enumerate(scenes):
        for j, c in enumerate(s.inclusions[:2]):
            inc[i, j] = [*c.center, c.radius, c.logE]
    np.savez_compressed(
        path, vertices=mesh.vertices, faces=mesh.faces, normals=mesh.normals,
        scene_id=np.array([s.scene_id for s in scenes]), organ=np.array([s.organ for s in scenes]),
        background_logE=np.array([s.background_logE for s in scenes]), inclusions=inc,
        gt_abnormal=np.stack([s.gt_abnormal for s in scenes]), gt_logE=np.stack([s.gt_logE for s in scenes]),
        felt_logE=np.stack([ds["felt"][s.scene_id] for s in scenes]),
    )


def card(ds: dict, cfg: dict) -> str:
    scenes, mesh, table = ds["scenes"], ds["mesh"], ds["table"]
    log_k = np.log10(table.abnormal_ratio)
    n_inc = Counter(len(s.inclusions) for s in scenes)
    organs = Counter(s.organ for s in scenes)
    atyp = sum((s.background_logE - table.mu_logE[s.organ]) > 0.3 for s in scenes)
    abn = [s for s in scenes if s.gt_abnormal.any()]
    felt_frac = [(((ds["felt"][s.scene_id] - s.background_logE) > log_k) & s.gt_abnormal).sum() / s.gt_abnormal.sum() for s in abn]
    never = sum(not ((ds["felt"][s.scene_id] - s.background_logE) > log_k).any() for s in abn)
    incs = [(c, s) for s in scenes for c in s.inclusions]
    r = np.array([c.radius for c, _ in incs]) * 1000
    ratio = np.array([10 ** (c.logE - s.background_logE) for c, s in incs])
    lines = [
        f"# 데이터 카드: {cfg['name']}", "",
        f"- 생성: scene_seed {cfg['scene_seed']}, 장면 생성기 {cfg['base']['scenes']['name']}, 기준 조직 {cfg.get('reference_tissue', cfg['base']['tissue'])}",
        f"- 메시: {mesh.mesh_id}, 꼭짓점 {mesh.n_vertices}개",
        f"- 강성 표 출처: {table.source} / 이상 판정 배수 k = {table.abnormal_ratio}",
        f"- 장면 {len(scenes)}개: 내포물 0개 {n_inc[0]}, 1개 {n_inc[1]}, 2개 {n_inc[2]} / 장기 " + ", ".join(f"{o} {n}" for o, n in sorted(organs.items())),
        f"- 배경이 비전형(장기 평균 + 0.3 초과)인 장면: {atyp}개",
    ]
    if incs:
        lines += [
            f"- 내포물 {len(incs)}개: 반지름 {r.min():.1f}~{r.max():.1f} mm(중앙값 {np.median(r):.1f}), 강성 배수 {ratio.min():.1f}~{ratio.max():.1f}(중앙값 {np.median(ratio):.1f})",
            f"- 투영 정답 이상 꼭짓점 비율(이상 장면 평균): {np.mean([s.gt_abnormal.mean() for s in abn]):.3f}",
            f"- 그중 배경의 k배 넘게 느껴지는 비율: {np.mean(felt_frac):.3f}",
            f"- 어디를 눌러도 k배 넘게 느껴지지 않는 이상 장면: {never}개 / {len(abn)}개",
        ]
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/baseline.yaml")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    out = Path(cfg.get("output_root", "results")) / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    ds = build(cfg)
    save(ds, out / "dataset.npz")
    text = card(ds, cfg)
    (out / "dataset_card.md").write_text(text)
    print(text + f"\n저장: {out / 'dataset.npz'}")


if __name__ == "__main__":
    main()
