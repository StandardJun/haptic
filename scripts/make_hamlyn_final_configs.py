"""Hamlyn 최종 평가의 장면 설정 두 개를 만든다.

실행(저장소 루트): python scripts/make_hamlyn_final_configs.py
출력
    configs/hamlyn_final_eval.yaml       평가 장면 48개: 병변 32개(configs/hamlyn_prior_scenes_varied.yaml 과 같은 장면) + 병변 없음 16개
    configs/hamlyn_final_threshold.yaml  문턱용 장면 14개: 병변 10개(평가에 없는 위치) + 병변 없음 4개
    experiments/hamlyn_final/perception/scene_<번호>/organ_view.json  장면마다 그 표면의 Hamlyn 프레임에서 추론한 장기 확률

모든 장면의 배경 강성은 환자마다 다르다(간 문헌 평균 +0.08, 퍼짐 1.5배, 30%는 +0.35). 장면 번호가 배경을 정한다.
    평가 병변 300000–300031, 평가 정상 300100–300115, 문턱용 병변 300200–300209, 문턱용 정상 300300–300303.
병변: 1개, 반지름 4.5 mm, 강성 6배, 윗면 깊이 1.5 또는 3 mm.
"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "configs" / "hamlyn_prior_scenes_varied.yaml"
PERCEPTION = ROOT / "experiments" / "hamlyn_final" / "perception"

# 표면마다 그 Hamlyn 프레임의 장기 추론 결과(scripts/hamlyn_frame_organs.py 가 만든 파일). 순서: liver, spleen, pancreas, other.
FRAMES = json.loads((ROOT / "experiments" / "hamlyn_final" / "frame_organs.json").read_text(encoding="utf-8"))["frames"]
FRAME_ORGANS = {surface: {key: FRAMES[number][key] for key in ("frame", "label", "probabilities")}
                for surface, number in (("h14", "14"), ("h19", "19"))}

THRESHOLD_LESIONS = {  # 표면: [(병변 꼭짓점, 윗면 깊이 m)]. 평가 장면의 병변 꼭짓점과 겹치지 않는다.
    "h14": [(50, 0.0015), (82, 0.003), (110, 0.0015), (114, 0.003), (142, 0.0015), (174, 0.003)],
    "h19": [(54, 0.0015), (82, 0.003), (142, 0.0015), (170, 0.003)],
}
EVAL_CLEAN = {"h14": 10, "h19": 6}
THRESHOLD_CLEAN = {"h14": 2, "h19": 2}


def _case(template, scene_id, lesion):
    override = deepcopy(template)
    override["scenes"]["params"]["scene_id_start"] = int(scene_id)
    override["scene_prior"] = {"name": "segformer_prior", "params": {"domain": "sim"}}  # 사전 조건을 바꿔도 장면은 같다
    if lesion is None:
        override["synthetic_inclusions"] = []
    else:
        override["synthetic_inclusions"] = [{"anchor_vertex": int(lesion[0]), "radius_m": 0.0045,
                                             "surface_depth_m": float(lesion[1]), "stiffness_ratio": 6}]
    return override


def _label(surface, lesion):
    name = {"h14": "Hamlyn 14", "h19": "Hamlyn 19"}[surface]
    return f"{name} · 병변 없음" if lesion is None else f"{name} · 병변 꼭짓점 {lesion[0]} · 깊이 {lesion[1] * 1000:g} mm"


def _dump(path, header, base, surfaces):
    text = yaml.safe_dump({"base": base, "surfaces": surfaces}, allow_unicode=True, sort_keys=False)
    path.write_text(header + text, encoding="utf-8")


def main():
    source = yaml.safe_load(SOURCE.read_text(encoding="utf-8"))
    base = deepcopy(source["base"])
    templates, records = {}, {}
    evaluation, tuning = {}, {}
    for name, entry in source["surfaces"].items():
        surface = name[:3]
        templates.setdefault(surface, entry["override"])
        override = deepcopy(entry["override"])
        override["scene_prior"] = {"name": "segformer_prior", "params": {"domain": "sim"}}
        evaluation[name] = {"label": entry["label"], "override": override}
        records[override["scenes"]["params"]["scene_id_start"]] = surface
    scene_id = 300100
    for surface, count in EVAL_CLEAN.items():
        for k in range(count):
            evaluation[f"{surface}_clean{k:02d}"] = {"label": _label(surface, None),
                                                    "override": _case(templates[surface], scene_id, None)}
            records[scene_id] = surface
            scene_id += 1
    scene_id = 300200
    for surface, lesions in THRESHOLD_LESIONS.items():
        for lesion in lesions:
            tuning[f"{surface}_t{lesion[0]}_d{int(lesion[1] * 10000)}"] = {
                "label": _label(surface, lesion), "override": _case(templates[surface], scene_id, lesion)}
            records[scene_id] = surface
            scene_id += 1
    scene_id = 300300
    for surface, count in THRESHOLD_CLEAN.items():
        for k in range(count):
            tuning[f"{surface}_tclean{k:02d}"] = {"label": _label(surface, None),
                                                  "override": _case(templates[surface], scene_id, None)}
            records[scene_id] = surface
            scene_id += 1

    _dump(ROOT / "configs" / "hamlyn_final_eval.yaml",
          "# Hamlyn 최종 평가 장면 48개. scripts/make_hamlyn_final_configs.py 가 만든 파일이다. 직접 고치지 않는다.\n"
          "#   병변 32개: configs/hamlyn_prior_scenes_varied.yaml 과 같은 장면(Hamlyn 14 20개, Hamlyn 19 12개)\n"
          "#   병변 없음 16개: Hamlyn 14 10개, Hamlyn 19 6개. 배경 강성만 다르다.\n"
          "# 배경: 환자마다 다름(간 문헌 평균 +0.08, 퍼짐 1.5배, 30%는 +0.35). 실행: python -m explore.hamlyn_final_eval\n",
          base, evaluation)
    _dump(ROOT / "configs" / "hamlyn_final_threshold.yaml",
          "# Hamlyn 문턱용 장면 14개. scripts/make_hamlyn_final_configs.py 가 만든 파일이다. 직접 고치지 않는다.\n"
          "#   병변 10개: 평가 장면에 없는 위치(Hamlyn 14 6곳, Hamlyn 19 4곳), 병변 없음 4개(표면마다 2개).\n"
          "#   장면 번호가 평가 장면과 달라 배경 강성도 다른 표본이다. 배경을 만드는 값은 평가와 같다.\n",
          base, tuning)
    for scene_id, surface in records.items():
        out = PERCEPTION / f"scene_{scene_id}"
        out.mkdir(parents=True, exist_ok=True)
        record = {"scene_id": scene_id, "surface": surface, "status": "ok", "detector": "segformer_b0", **FRAME_ORGANS[surface]}
        (out / "organ_view.json").write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"평가 {len(evaluation)}개, 문턱용 {len(tuning)}개, 인식 기록 {len(records)}개")


if __name__ == "__main__":
    main()
