"""합성 장면의 표면 메시를 RGB로 렌더링하고, 학습된 인식 모델로 장기와 접촉 영역을 추론한다(A → C, A → D).

통합 파이프라인(explore/run_pipeline.py)의 첫 단계다. 장면마다
1. 표면 메시를 카메라에서 본 RGB 영상으로 렌더링한다(perception.render_organ_rgb.shade, 재질 난수 = 장면 번호).
   병변은 표면 아래에 있어 영상에 보이지 않는다. 영상에는 장기 이름·강성·꼭짓점 번호가 들어가지 않는다.
2. 고정된 SegFormer-B0 검출기와 분할기(perception.organ_detector.FullFrameOrgans)로 영상 전체에서
   장기 후보를 찾고 첫 후보의 마스크와 장기 확률을 얻는다. 정답 마스크나 관심 영역을 넣지 않는다.
3. 마스크를 같은 카메라로 메시에 옮겨 보이는 꼭짓점을 고른다(perception.projection.map_mask_to_mesh).
   candidate_region이 있으면 그 꼭짓점과의 교집합만 허용한다(FEM 판정 모델을 보정한 위치).
4. 장기 확률과 문헌 강성 표로 OrganPrior를 만든다(강성 지도가 쓰는 사전).

저장: <root>/scene_<번호>/rgb.png, mask.png, region.npz(explore.regions 형식), prediction.json
쓰기: prior: {name: rgb_prior, params: {root: <root>}},  contact_region: {path: <root>/scene_{scene_id}/region.npz}

장기 영상(organ view): dome 영상에는 장기 종류 정보가 없다(재질이 장기마다 같고 모양이 dome이다). 그래서 장기 인식은
AMOS CT에서 만든 실제 장기 형상의 렌더 영상에 한다(perceive_organ_views). 장면마다 그 장면의 장기와 같은 종류의
AMOS 테스트 환자 영상을 하나 배정하고, 같은 SegFormer로 추론한 장기 확률을 사전으로 쓴다
(rgb_prior의 source: organ_view). 장면의 장기와 영상의 장기는 종류만 같다. dome의 모양은 그 환자의 장기에서 온 것이 아니다.

주의: dome은 실제 장기 모양이 아니다. 모델은 AMOS 장기 렌더와 실제 복강경 영상으로 학습했고 dome은 학습에 없었다.
모델이 실패한 장면(후보 없음, 마스크가 표면을 거의 못 덮음)은 그대로 기록하고 접촉 영역도 그 결과대로 둔다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from haptic import registry
from haptic.contracts import ORGANS, OrganPrior, Scene
from perception.baseline import ConfusionPerception
from perception.camera import PinholeCamera
from perception.projection import map_mask_to_mesh
from perception.raycast import render_scene

FROZEN = Path("results/perception_detection/dense_seed311/final_comparison/frozen.json")
# FEM 실험에서 49개 접촉 위치를 정할 때 쓴 것과 같은 카메라 자세(explore.ab_perception). 해상도만 인식 모델에 맞게 키웠다.
CAMERA_EYE, CAMERA_TARGET = (0.025, -0.080, 0.070), (0.0, 0.0, -0.004)
IMAGE_SIZE, FOCAL_OVER_WIDTH, LIGHT = (512, 512), 1.05, "front"


def scene_dir(root, scene_id) -> Path:
    return Path(root) / f"scene_{int(scene_id)}"


def camera_for(size=IMAGE_SIZE) -> PinholeCamera:
    width, height = size
    return PinholeCamera.look_at(np.array(CAMERA_EYE), np.array(CAMERA_TARGET), width=width, height=height,
                                 focal_px=FOCAL_OVER_WIDTH * width)


def load_model(device="auto"):
    """고정된 검출기·분할기를 해시로 확인하고 읽는다(perception.demo_rgb_to_fem과 같은 선정 기록)."""
    import torch

    from perception.organ_detector import MAX_BOXES, SCORE_THRESHOLD, FullFrameOrgans
    from perception.vision_cache import sha256

    lock = json.loads(FROZEN.read_text(encoding="utf-8"))
    if lock["test_used_for_selection"] or lock["max_candidates"] != MAX_BOXES or lock["score_threshold"] != SCORE_THRESHOLD:
        raise ValueError("모델 선정 기록이 고정 설정과 다르다")
    selected = lock["candidates"][lock["selected"]]
    detector, segmenter = (Path(v.replace("\\", "/")) for v in (selected["detector"], lock["fixed_segmenter"]))
    if sha256(detector) != selected["sha256"]:
        raise ValueError(f"검출기 해시 불일치: {detector}")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = FullFrameOrgans(detector, segmenter, device, combine_class_evidence=selected["fused"])
    if model.segmenter_sha != lock["fixed_segmenter_sha256"]:
        raise ValueError(f"분할기 해시 불일치: {segmenter}")
    return model, {"device": device, "detector": lock["selected"], "detector_sha256": selected["sha256"],
                   "segmenter_sha256": model.segmenter_sha}


def perceive(mesh, scene_id, root, model, info, candidate_mask=None) -> dict:
    """장면 하나: 렌더 → 추론 → 메시로 옮기기 → 저장. 반환값은 prediction.json의 내용."""
    from perception.render_organ_rgb import shade

    out = scene_dir(root, scene_id)
    out.mkdir(parents=True, exist_ok=True)
    camera = camera_for()
    hit = render_scene((mesh,), camera)
    rendered = hit.geometry_id == 0  # 렌더가 아는 표면 픽셀. 추론에는 넣지 않고, 마스크 품질(IoU)을 적는 데만 쓴다
    rgb = Image.fromarray(shade(mesh, camera, hit, int(scene_id), LIGHT))
    rgb.save(out / "rgb.png")
    predictions = model.predict(rgb)
    record = {"scene_id": int(scene_id), "mesh_id": mesh.mesh_id, "material_seed": int(scene_id), **info,
              "image_size": list(IMAGE_SIZE), "proposals": len(predictions)}
    if predictions and predictions[0]["mask"].any():
        first = predictions[0]
        mask = np.asarray(first["mask"], dtype=bool)
        region = map_mask_to_mesh(mesh, camera, mask.astype(float), threshold=0.5, interpolation="nearest")
        a_allowed = region.allowed_vertices.copy()
        visible = region.visible.copy()
        record.update(status="ok", label=first["label"], probabilities=[float(p) for p in first["probabilities"]],
                      score=float(first["score"]), box=[int(v) for v in first["box"]],
                      mask_iou_vs_render=float((mask & rendered).sum() / max((mask | rendered).sum(), 1)))
    else:
        mask = np.zeros(rendered.shape, dtype=bool)
        a_allowed = np.zeros(mesh.n_vertices, dtype=bool)
        visible = np.zeros(mesh.n_vertices, dtype=bool)
        record.update(status="no_detection", label=None, probabilities=None, mask_iou_vs_render=0.0)
    allowed = a_allowed if candidate_mask is None else a_allowed & candidate_mask
    record.update(a_allowed_vertices=int(a_allowed.sum()), allowed_vertices=int(allowed.sum()),
                  candidate_vertices=None if candidate_mask is None else int(candidate_mask.sum()))
    Image.fromarray(mask.astype(np.uint8) * 255).save(out / "mask.png")
    np.savez_compressed(out / "region.npz", mesh_id=np.array(mesh.mesh_id), vertex_id=np.arange(mesh.n_vertices, dtype=np.int64),
                        vertices=mesh.vertices, faces=mesh.faces, normals=mesh.normals, allowed_vertices=allowed,
                        a_allowed_vertices=a_allowed, visible=visible, K=camera.K, T_cw=camera.T_cw)
    (out / "prediction.json").write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")
    return record


def perceive_scenes(mesh_spec, scene_ids, root, candidate_region=None, device="auto") -> list[dict]:
    mesh = registry.build("mesh", mesh_spec)
    candidate_mask = None
    if candidate_region is not None:
        from explore.regions import load_contact_region
        candidate_mask = load_contact_region(candidate_region, mesh).allowed_vertices.copy()
    model, info = load_model(device)
    records = [perceive(mesh, sid, root, model, info, candidate_mask) for sid in scene_ids]
    Path(root).mkdir(parents=True, exist_ok=True)
    (Path(root) / "summary.json").write_text(json.dumps(summarize(records), indent=1, ensure_ascii=False), encoding="utf-8")
    return records


def summarize(records) -> dict:
    ok = [r for r in records if r["status"] == "ok"]
    iou = [r["mask_iou_vs_render"] for r in ok]
    full = [r for r in ok if r["candidate_vertices"] is not None and r["allowed_vertices"] == r["candidate_vertices"]]
    return {
        "n_scenes": len(records), "detected": len(ok),
        "label_counts": {label: sum(r["label"] == label for r in ok) for label in sorted({r["label"] for r in ok})},
        "mask_iou_median": float(np.median(iou)) if iou else None, "mask_iou_min": float(min(iou)) if iou else None,
        "mean_probabilities": np.mean([r["probabilities"] for r in ok], axis=0).tolist() if ok else None,
        "allowed_vertices_mean": float(np.mean([r["allowed_vertices"] for r in records])),
        "allowed_vertices_min": int(min(r["allowed_vertices"] for r in records)),
        "all_candidates_allowed": len(full),
        "organs": list(ORGANS),
    }


ORGAN_VIEW_SETS = ("data/sim_amos/rendered_test", "data/sim_amos/rendered_test_novel_views")


def organ_view_pool(organ, sets=ORGAN_VIEW_SETS) -> list[dict]:
    """그 장기의 AMOS 테스트 환자 렌더 영상 목록(학습·모델 선택에 쓰지 않은 환자 4명). 순서는 고정이다."""
    rows = []
    for folder in sets:
        manifest = json.loads((Path(folder) / "manifest.json").read_text(encoding="utf-8"))["rows"]
        rows += [dict(r, folder=str(folder)) for r in manifest if r["organ"] == organ and r["split"] == "test"]
    return sorted(rows, key=lambda r: (r["folder"], r["sample"]))


def perceive_organ_views(scene_organs: dict, root, device="auto", sets=ORGAN_VIEW_SETS) -> list[dict]:
    """scene_organs: {장면 번호: 장기}. 장면마다 같은 장기의 AMOS 영상 하나를 겹치지 않게 배정해 추론한다."""
    model, info = load_model(device)
    used, records = {}, []
    for scene_id, organ in sorted(scene_organs.items()):
        pool = organ_view_pool(organ, sets)
        k = used.get(organ, 0)
        used[organ] = k + 1
        if k >= len(pool):
            raise ValueError(f"{organ} 영상이 모자란다: {len(pool)}장")
        frame = pool[k]
        with Image.open(Path(frame["folder"]) / frame["rgb"]) as image:
            rgb = image.convert("RGB")
        with Image.open(Path(frame["folder"]) / frame["mask"]) as image:
            truth = np.asarray(image) > 0  # 영상 속 장기의 정답 마스크. 추론에는 넣지 않고 IoU를 적는 데만 쓴다
        predictions = model.predict(rgb)
        out = scene_dir(root, scene_id)
        out.mkdir(parents=True, exist_ok=True)
        rgb.save(out / "organ_view.png")
        record = {"scene_id": int(scene_id), "scene_organ": organ, "frame": frame["sample"], "frame_set": Path(frame["folder"]).name,
                  "subject": frame["subject"], "occluded": bool(frame["occluded"]), **info, "proposals": len(predictions)}
        if predictions and predictions[0]["mask"].any():
            first = predictions[0]
            mask = np.asarray(first["mask"], dtype=bool)
            record.update(status="ok", label=first["label"], probabilities=[float(p) for p in first["probabilities"]],
                          correct=bool(first["label"] == organ),
                          mask_iou=float((mask & truth).sum() / max((mask | truth).sum(), 1)))
            Image.fromarray(mask.astype(np.uint8) * 255).save(out / "organ_view_mask.png")
        else:
            record.update(status="no_detection", label=None, probabilities=None, correct=False, mask_iou=0.0)
        (out / "organ_view.json").write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")
        records.append(record)
    return records


def summarize_organ_views(records) -> dict:
    ok = [r for r in records if r["status"] == "ok"]
    organs = sorted({r["scene_organ"] for r in records})
    return {"n_scenes": len(records), "detected": len(ok), "correct": int(sum(r["correct"] for r in records)),
            "accuracy": float(np.mean([r["correct"] for r in records])),
            "accuracy_by_organ": {o: float(np.mean([r["correct"] for r in records if r["scene_organ"] == o])) for o in organs},
            "mean_p_true_organ": float(np.mean([r["probabilities"][ORGANS.index(r["scene_organ"])] for r in ok])) if ok else None,
            "mask_iou_median": float(np.median([r["mask_iou"] for r in ok])) if ok else None}


class RGBScenePrior(ConfusionPerception):
    """저장된 추론 결과의 장기 확률로 OrganPrior를 만든다. 강성 표는 문헌 표(perception/organ_priors.yaml).

    source: "surface" = 장면 표면(dome) 영상의 추론(prediction.json), "organ_view" = AMOS 장기 영상의 추론(organ_view.json).
    인식이 후보를 못 낸 장면은 장기를 모르는 것으로 보고 균등 확률을 준다.
    """

    def __init__(self, root, table_path: str | None = None, seed: int = 0, source: str = "surface"):
        super().__init__(mode="classifier", table_path=table_path, seed=seed)
        if source not in ("surface", "organ_view"):
            raise ValueError("source는 surface 또는 organ_view")
        self.root, self.record_name = Path(root), {"surface": "prediction.json", "organ_view": "organ_view.json"}[source]
        self.source = f"{self.source}; classifier: SegFormer-B0 full-frame inference on rendered RGB ({source}, {self.root})"

    def for_scene(self, scene: Scene) -> OrganPrior:
        record = json.loads((scene_dir(self.root, scene.scene_id) / self.record_name).read_text(encoding="utf-8"))
        prior = self.table()
        if record["status"] == "ok":
            probs = np.clip(np.asarray(record["probabilities"], dtype=float), 0.0, None)
            prior.organ_probs = {o: float(p) for o, p in zip(ORGANS, probs / probs.sum())}
        return prior


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True, help="explore.run_pipeline 설정 파일")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    p = cfg["perception"]
    start = int(cfg["base"]["scenes"]["params"]["scene_id_start"])
    records = perceive_scenes(cfg["base"]["mesh"], range(start, start + int(cfg["base"]["n_scenes"])), p["root"],
                              p.get("candidate_region"), args.device)
    print(json.dumps(summarize(records), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
