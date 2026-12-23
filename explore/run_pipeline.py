"""통합 파이프라인 실행기: 한 가지 합성 데이터에서 인지(A) → 탐색(D) → 접촉(B) → 강성 지도(C) → 판정(D).

실행: python -m explore.run_pipeline --config configs/pipeline.yaml [--n-scenes 3 --seeds 0] [--workers 6]
단계
  1. 인지: 장면마다 표면을 RGB로 렌더하고 SegFormer로 장기와 접촉 영역을 추론한다(perception/scene_rgb.py).
     결과는 <perception.root>/scene_<번호>/ 에 저장된다. 이미 있으면 다시 하지 않는다.
  2. 접촉 실행: 실제 FEM 실행기(explore/run_fem_live.py)를 그대로 부른다. 조건 rgb는 1의 영역과 장기 확률을 쓴다.
  3. 요약: <out>/pipeline_summary.json 에 인지 통계와 조건별 지표를 함께 적는다.
결과: results/<name>/  (run_fem_live의 metrics.csv, summary.csv, curve.csv, four_metrics.png + pipeline_summary.json)
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
from pathlib import Path

import yaml

from explore import run_fem_live
from perception import scene_rgb


def run(cfg, out_dir=None, workers=None, *, device="auto"):
    out_dir = Path(out_dir or Path(cfg.get("output_root", "results")) / cfg["name"])
    p = cfg["perception"]
    start = int(cfg["base"]["scenes"]["params"]["scene_id_start"])
    scene_ids = list(range(start, start + int(cfg["base"]["n_scenes"])))
    missing = [s for s in scene_ids if not (scene_rgb.scene_dir(p["root"], s) / "prediction.json").is_file()]
    if missing:
        print(f"인지: {len(missing)}개 장면을 렌더하고 추론한다", flush=True)
        scene_rgb.perceive_scenes(cfg["base"]["mesh"], missing, p["root"], p.get("candidate_region"), device)
    records = [json.loads((scene_rgb.scene_dir(p["root"], s) / "prediction.json").read_text(encoding="utf-8")) for s in scene_ids]
    perception = scene_rgb.summarize(records)
    print("인지 요약:", json.dumps(perception, ensure_ascii=False), flush=True)
    if p.get("organ_views"):  # 장기 인식은 AMOS 장기 영상에서 한다(perception/scene_rgb.py 설명)
        from explore.fem_method import scene_organ
        organs = cfg["base"]["scenes"]["params"].get("organs", ("liver", "spleen", "pancreas"))
        wanted = {s: scene_organ(i, organs) for i, s in enumerate(scene_ids)}
        todo = {s: o for s, o in wanted.items() if not (scene_rgb.scene_dir(p["root"], s) / "organ_view.json").is_file()}
        if todo:
            if len(todo) != len(wanted):
                raise ValueError("장기 영상 배정이 일부만 있다. 인지 결과 폴더를 비우고 다시 실행한다")
            print(f"장기 인식: AMOS 영상 {len(todo)}장을 추론한다", flush=True)
            scene_rgb.perceive_organ_views(todo, p["root"], device)
        views = [json.loads((scene_rgb.scene_dir(p["root"], s) / "organ_view.json").read_text(encoding="utf-8")) for s in scene_ids]
        perception["organ_views"] = scene_rgb.summarize_organ_views(views)
        print("장기 인식 요약:", json.dumps(perception["organ_views"], ensure_ascii=False), flush=True)
    fem_cfg = {k: v for k, v in cfg.items() if k != "perception"}
    _, summary = run_fem_live.run(fem_cfg, out_dir, workers)
    result = {"name": cfg["name"], "perception": perception, "metrics": summary,
              "note": "raw = 강성 지도 그대로, head = FEM 판정 모델을 거친 지도. Dice는 이상 장면, 나머지는 설명대로(run_fem_live)."}
    (out_dir / "pipeline_summary.json").write_text(json.dumps(result, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    return out_dir, result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--n-scenes", type=int, default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.n_scenes is not None:
        cfg["base"]["n_scenes"] = args.n_scenes
    if args.seeds is not None:
        cfg["seeds"] = args.seeds
    out, result = run(cfg, args.out, args.workers, device=args.device)
    print(f"결과: {out}")
    for r in result["metrics"]:
        print(f"{r['prior']:6} {r['output']:5} {r['step']:3d}회  Dice {r['dice_abn']:.3f}  오경보 {100 * r['false_alarm_rate']:.3f}%  "
              f"RMSE {r['logE_rmse']:.4f}  정상 장면 오탐 {r['clean_fp']:.2f}")


if __name__ == "__main__":
    main()
