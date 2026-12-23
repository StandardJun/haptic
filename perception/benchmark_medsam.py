"""공개 논문 모델 MedSAM (Ma et al., Nature Communications 2024) 공식 가중치 실측 비교.

공식 체크포인트 `flaviagiammarino/medsam-vit-base` (revision a3cb4c518fc3ae8beaf1af0cd3a43867cfa28335,
`medsam_vit_b.pth` 변환본)를 사용하여 동일 독립 테스트 분할(DSAD 8수술 3,328표적,
AMOS CT 생성 4환자 256표적)에서 본 연구의 `SegFormer-B0`와 직접 비교한다.

전처리/추론은 공식 `bowang-lab/MedSAM/MedSAM_Inference.py`를 그대로 따른다:
  - 1024x1024 bicubic 리사이즈 (제로 패딩 없음, ImageNet 정규화 없음)
  - 영상별 min-max [0, 1] 정규화
  - GT bbox를 [1024/W, 1024/H, 1024/W, 1024/H]로 스케일해 prompt 입력
  - multimask_output=False -> sigmoid -> 원본 (H, W) bilinear 복원 -> > 0.5 이진화

실행:
    python -X utf8 -m perception.benchmark_medsam
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import csv
import hashlib
from itertools import chain
import json
from pathlib import Path
import shutil
import time
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from haptic.contracts import ORGANS
from perception.train_vision import write_json

MEDSAM_REPO = "flaviagiammarino/medsam-vit-base"
MEDSAM_REVISION = "a3cb4c518fc3ae8beaf1af0cd3a43867cfa28335"
CACHE_DIR = Path("models/perception/pretrained")
DSAD_ROOT = Path("data/dsad")
ADAPTED_CKPT = Path("results/perception_sim_amos/adaptation_seed311/segformer_b0_joint_seed0_mask_refined_half")
TEST_CSV_DIR = Path("results/perception_detection/dense_seed311/final_comparison/test")
DEFAULT_OUT = Path("results/perception_medsam_benchmark")
DOCS_FIGS = Path("docs/figs")


def prepare_medsam_image(image: Image.Image) -> np.ndarray:
    """공식 MedSAM_Inference.py 전처리: 1024x1024 bicubic 리사이즈 후 영상별 min-max [0, 1] 정규화."""
    rgb = image.convert("RGB").resize((1024, 1024), Image.Resampling.BICUBIC)
    arr = np.asarray(rgb, dtype=np.float32)
    lo = float(arr.min())
    hi = float(arr.max())
    denom = max(hi - lo, 1e-8)
    norm = (arr - lo) / denom
    return np.transpose(norm, (2, 0, 1)).astype(np.float32)


def scale_boxes_to_1024(boxes_xyxy: Sequence[Sequence[float]], width: int, height: int) -> np.ndarray:
    """원본 (x0, y0, x1, y1) 박스를 MedSAM 1024x1024 입력 좌표계로 변환한다."""
    if width <= 0 or height <= 0:
        raise ValueError(f"유효하지 않은 영상 크기: {width}x{height}")
    arr = np.asarray(boxes_xyxy, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"boxes_xyxy는 (K, 4)여야 한다: shape={arr.shape}")
    scale = np.array([1024.0 / float(width), 1024.0 / float(height), 1024.0 / float(width), 1024.0 / float(height)], dtype=np.float32)
    return arr * scale[None, :]


def binary_dice_iou(pred: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    """원본 해상도 이진 마스크 간 Dice와 IoU를 계산한다(둘 다 비어 있으면 1.0)."""
    p = np.asarray(pred, dtype=bool)
    t = np.asarray(truth, dtype=bool)
    if p.shape != t.shape:
        raise ValueError(f"마스크 크기 불일치: {p.shape} != {t.shape}")
    inter = int(np.count_nonzero(p & t))
    p_sum = int(np.count_nonzero(p))
    t_sum = int(np.count_nonzero(t))
    if p_sum + t_sum == 0:
        return 1.0, 1.0
    dice = 2.0 * inter / float(p_sum + t_sum)
    union = p_sum + t_sum - inter
    iou = inter / float(union) if union > 0 else 1.0
    return float(dice), float(iou)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _medsam_mask_from_embedding(model, img_embed, box_1024: np.ndarray, height: int, width: int) -> np.ndarray:
    import torch
    from torch.nn import functional as F

    box_t = torch.as_tensor(box_1024, dtype=torch.float32, device=img_embed.device).view(1, 1, 4)
    outputs = model(image_embeddings=img_embed, input_boxes=box_t, multimask_output=False)
    low_res = outputs.pred_masks
    # transformers SamModel 출력: (1, 1, 1, 256, 256)
    mask_256 = low_res[0, 0, 0].float()
    if mask_256.ndim != 2 or mask_256.shape != (256, 256):
        raise ValueError(f"예상치 못한 MedSAM pred_masks 형태: {tuple(low_res.shape)}")
    prob_256 = torch.sigmoid(mask_256)[None, None]
    prob_hw = F.interpolate(prob_256, size=(height, width), mode="bilinear", align_corners=False)[0, 0]
    return (prob_hw > 0.5).cpu().numpy()


def _measure_medsam_latency(model, device: str, use_bf16: bool, warmup: int = 5, runs: int = 30) -> float:
    import torch

    x = torch.rand(1, 3, 1024, 1024, device=device, dtype=torch.float32)
    box = np.array([[100.0, 100.0, 600.0, 600.0]], dtype=np.float32)
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if (use_bf16 and device == "cuda") else nullcontext()
    with torch.inference_mode(), ctx:
        for _ in range(warmup):
            emb = model.get_image_embeddings(x)
            _ = _medsam_mask_from_embedding(model, emb, box[0], 512, 512)
        if device == "cuda":
            torch.cuda.synchronize()
        times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            emb = model.get_image_embeddings(x)
            _ = _medsam_mask_from_embedding(model, emb, box[0], 512, 512)
            if device == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))


def _load_ours_reference_metrics(test_csv_dir: Path = TEST_CSV_DIR) -> dict[str, Any]:
    by_class: dict[tuple[str, str], dict[str, float]] = {}
    with open(test_csv_dir / "by_class.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["model"] == "segformer_b0":
                by_class[(r["panel"], r["organ"])] = {
                    "n": int(r["n"]),
                    "oracle_dice": float(r["oracle_dice"]),
                    "auto_dice": float(r["auto_dice"]),
                    "oracle_f1": float(r["oracle_f1"]),
                    "auto_f1": float(r["auto_f1"]),
                }
    overall: dict[str, dict[str, float]] = {}
    with open(test_csv_dir / "comparison.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["model"] == "segformer_b0":
                overall[r["panel"]] = {
                    "targets": int(r["targets"]),
                    "oracle_dice": float(r["oracle_dice"]),
                    "auto_dice": float(r["auto_dice"]),
                    "oracle_f1": float(r["oracle_f1"]),
                    "auto_f1": float(r["auto_f1"]),
                }
    return {"by_class": by_class, "overall": overall}


def _aggregate_per_target(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_organ: dict[str, dict[str, Any]] = {}
    for o in ORGANS:
        sub = [r for r in rows if r["organ"] == o]
        if sub:
            by_organ[o] = {
                "n": len(sub),
                "mean_dice": float(np.mean([r["dice"] for r in sub])),
                "sd_dice": float(np.std([r["dice"] for r in sub])),
                "mean_iou": float(np.mean([r["iou"] for r in sub])),
            }
    return {
        "n": len(rows),
        "sample_mean_dice": float(np.mean([r["dice"] for r in rows])),
        "macro_organ_dice": float(np.mean([by_organ[o]["mean_dice"] for o in ORGANS if o in by_organ])),
        "sample_mean_iou": float(np.mean([r["iou"] for r in rows])),
        "macro_organ_iou": float(np.mean([by_organ[o]["mean_iou"] for o in ORGANS if o in by_organ])),
        "by_organ": by_organ,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_medsam_comparison(
    dsad_agg: dict[str, Any],
    sim_agg: dict[str, Any],
    ours_ref: dict[str, Any],
    meta: dict[str, Any],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4), sharey=True)
    cats = [*ORGANS, "Macro Avg"]
    x = np.arange(len(cats))
    w = 0.26

    # Panel A: DSAD Independent Test
    med_dsad = [dsad_agg["by_organ"][o]["mean_dice"] for o in ORGANS] + [dsad_agg["macro_organ_dice"]]
    ours_roi_dsad = [ours_ref["by_class"][("real", o)]["oracle_dice"] for o in ORGANS] + [ours_ref["overall"]["real"]["oracle_dice"]]
    ours_auto_dsad = [ours_ref["by_class"][("real", o)]["auto_dice"] for o in ORGANS] + [ours_ref["overall"]["real"]["auto_dice"]]

    # Panel B: AMOS Sim Test (std+novel mean weighted 128+128 equally per organ)
    med_sim = [sim_agg["by_organ"][o]["mean_dice"] for o in ORGANS] + [sim_agg["macro_organ_dice"]]
    ours_roi_sim = [
        0.5 * (ours_ref["by_class"][("sim", o)]["oracle_dice"] + ours_ref["by_class"][("novel", o)]["oracle_dice"])
        for o in ORGANS
    ] + [0.5 * (ours_ref["overall"]["sim"]["oracle_dice"] + ours_ref["overall"]["novel"]["oracle_dice"])]
    ours_auto_sim = [
        0.5 * (ours_ref["by_class"][("sim", o)]["auto_dice"] + ours_ref["by_class"][("novel", o)]["auto_dice"])
        for o in ORGANS
    ] + [0.5 * (ours_ref["overall"]["sim"]["auto_dice"] + ours_ref["overall"]["novel"]["auto_dice"])]

    panels = [
        (axes[0], med_dsad, ours_roi_dsad, ours_auto_dsad, f"A. DSAD Real Laparoscopic Test (n={dsad_agg['n']}, 8 surgeries)"),
        (axes[1], med_sim, ours_roi_sim, ours_auto_sim, f"B. AMOS Simulated Test (n={sim_agg['n']}, 4 CT patients)"),
    ]
    for ax, v_med, v_roi, v_auto, title in panels:
        b1 = ax.bar(x - w, v_med, width=w, color="#E69F00", label="MedSAM (Official ViT-B, GT box)")
        b2 = ax.bar(x, v_roi, width=w, color="#0072B2", label="Ours SegFormer-B0 (GT+25% ROI)")
        b3 = ax.bar(x + w, v_auto, width=w, color="#009E73", label="Ours SegFormer-B0 (Full-frame Auto)")
        ax.set_xticks(x)
        ax.set_xticklabels(["Liver", "Spleen", "Pancreas", "Other", "Macro\nAvg"], fontsize=9)
        ax.set_ylim(0.0, 1.15)
        ax.set_ylabel("Native Mask Dice (0-1)")
        ax.set_title(title, fontsize=10.5)
        ax.grid(axis="y", alpha=0.25)
        for bar in list(b1) + list(b2) + list(b3):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=7.2)
        ax.legend(fontsize=8, loc="lower right")

    axes[1].text(
        0.02,
        0.97,
        (
            f"MedSAM ViT-B: {meta['medsam_params_m']:.1f}M params | {meta['medsam_fp32_ms']:.1f} ms (FP32) | Cls: N/A\n"
            f"Ours SegFormer-B0: 3.74M params | 10.4 ms (FP32) | Cls F1: 0.884 (Real) / 0.753 (Sim)"
        ),
        transform=axes[1].transAxes,
        va="top",
        fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.92, "edgecolor": "0.7"},
    )
    fig.suptitle("Published Foundation Model (MedSAM, Nature Comms 2024) vs. Ours (SegFormer-B0)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_qualitative_examples(examples: list[dict[str, Any]], out_path: Path) -> None:
    fig, axes = plt.subplots(len(examples), 3, figsize=(11.5, 3.2 * len(examples)))
    for row_idx, ex in enumerate(examples):
        img = np.asarray(ex["image"])
        truth = ex["truth"]
        med_mask = ex["medsam_mask"]
        ours_mask = ex["ours_mask"]
        x0, y0, x1, y1 = ex["box"]

        # Col 0: Input + GT Box
        ax0 = axes[row_idx, 0]
        ax0.imshow(img)
        ax0.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="#FFD700", lw=2.0))
        ax0.set_title(f"{ex['tag']} (True: {ex['organ']})", fontsize=9.5)
        ax0.axis("off")

        # Overlay helper
        for col_idx, (pred_mask, title_str) in enumerate(
            [
                (med_mask, f"MedSAM (GT box) — Dice {ex['medsam_dice']:.3f}\nOrgan Cls: Not supported"),
                (ours_mask, f"Ours SegFormer-B0 — Dice {ex['ours_dice']:.3f}\nPred: {ex['ours_label']} (p={ex['ours_p']:.2f})"),
            ],
            start=1,
        ):
            ax = axes[row_idx, col_idx]
            vis = img.astype(np.float32).copy()
            # GT in green tint, Pred in blue/cyan, overlap in bright cyan-green
            gt_only = truth & ~pred_mask
            pr_only = pred_mask & ~truth
            both = truth & pred_mask
            vis[gt_only] = vis[gt_only] * 0.45 + np.array([0, 220, 80]) * 0.55
            vis[pr_only] = vis[pr_only] * 0.45 + np.array([255, 70, 70]) * 0.55
            vis[both] = vis[both] * 0.45 + np.array([0, 180, 255]) * 0.55
            ax.imshow(np.clip(vis, 0, 255).astype(np.uint8))
            ax.set_title(title_str, fontsize=9.0)
            ax.axis("off")

    fig.suptitle("Qualitative Comparison: Cyan=Overlap, Green=Missed GT, Red=False Positive", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def run(out_dir: Path = DEFAULT_OUT, docs_figs: Path = DOCS_FIGS) -> dict[str, Any]:
    import torch
    from transformers import SamModel

    from perception.amos_assets import ROOT as AMOS_ROOT
    from perception.dsad_data import DSADROIDataset
    from perception.evaluate_organ_detector import real_frames, sim_frames
    from perception.evaluate_organ_rgb import checkpoint
    from perception.organ_detector import segment_boxes

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    out_dir.mkdir(parents=True, exist_ok=True)
    docs_figs.mkdir(parents=True, exist_ok=True)

    print(f"Loading MedSAM ({MEDSAM_REPO} @ {MEDSAM_REVISION[:12]}) on {device}...", flush=True)
    medsam = SamModel.from_pretrained(MEDSAM_REPO, revision=MEDSAM_REVISION, cache_dir=str(CACHE_DIR)).eval().to(device)
    medsam_params_m = sum(p.numel() for p in medsam.parameters()) / 1e6
    bin_candidates = list((CACHE_DIR / f"models--{MEDSAM_REPO.replace('/', '--')}").rglob("pytorch_model.bin"))
    medsam_sha = _sha256_file(bin_candidates[0]) if bin_candidates else "unknown"

    # Precision check: FP32 vs BF16 on first 20 DSAD test frames
    dsad_test_ds = DSADROIDataset(DSAD_ROOT, "test")
    fp32_vs_bf16_diffs: list[float] = []
    use_bf16 = False
    if device == "cuda" and torch.cuda.is_bf16_supported():
        for frame_idx, (image, annotations, _) in enumerate(real_frames(dsad_test_ds)):
            if frame_idx >= 20:
                break
            w, h = image.size
            pix = torch.from_numpy(prepare_medsam_image(image)).unsqueeze(0).to(device)
            boxes_1024 = scale_boxes_to_1024([a["box"] for a, _ in annotations], w, h)
            with torch.inference_mode():
                emb32 = medsam.get_image_embeddings(pix)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    emb16 = medsam.get_image_embeddings(pix)
                for (ann, truth), b1024 in zip(annotations, boxes_1024):
                    m32 = _medsam_mask_from_embedding(medsam, emb32, b1024, h, w)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        m16 = _medsam_mask_from_embedding(medsam, emb16, b1024, h, w)
                    d32, _ = binary_dice_iou(m32, truth)
                    d16, _ = binary_dice_iou(m16, truth)
                    fp32_vs_bf16_diffs.append(abs(d32 - d16))
        if max(fp32_vs_bf16_diffs) < 0.01 and float(np.mean(fp32_vs_bf16_diffs)) < 0.002:
            use_bf16 = True
        print(
            f"Precision check (20 frames): mean_abs_dice_diff={np.mean(fp32_vs_bf16_diffs):.6f}, "
            f"max={np.max(fp32_vs_bf16_diffs):.6f} -> use_bf16={use_bf16}",
            flush=True,
        )

    medsam_fp32_ms = _measure_medsam_latency(medsam, device, use_bf16=False)
    medsam_bf16_ms = _measure_medsam_latency(medsam, device, use_bf16=True) if use_bf16 else medsam_fp32_ms

    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()

    # 1) DSAD Independent Test (3,328 targets across 8 surgeries)
    dsad_rows: list[dict[str, Any]] = []
    qual_candidates: dict[str, dict[str, Any]] = {}
    t_start = time.perf_counter()
    with torch.inference_mode(), ctx:
        for i, (image, annotations, frame) in enumerate(real_frames(dsad_test_ds), 1):
            w, h = image.size
            pix = torch.from_numpy(prepare_medsam_image(image)).unsqueeze(0).to(device)
            emb = medsam.get_image_embeddings(pix)
            boxes_1024 = scale_boxes_to_1024([a["box"] for a, _ in annotations], w, h)
            for (ann, truth), b1024 in zip(annotations, boxes_1024):
                pred_mask = _medsam_mask_from_embedding(medsam, emb, b1024, h, w)
                dice, iou = binary_dice_iou(pred_mask, truth)
                row = {
                    "panel": "real",
                    "sample": ann["sample"],
                    "subject": frame["subject"],
                    "organ": ann["target"],
                    "raw_structure": ann["organ"],
                    "dice": dice,
                    "iou": iou,
                }
                dsad_rows.append(row)
                # 정성 비교 대표 사례 1개씩 선별(간/비장/췌장)
                if ann["target"] in ("liver", "spleen", "pancreas") and ann["target"] not in qual_candidates:
                    if 0.05 < float(truth.mean()) < 0.45:
                        qual_candidates[ann["target"]] = {
                            "tag": f"DSAD Test #{ann['sample']}",
                            "organ": ann["target"],
                            "image": image.copy(),
                            "box": ann["box"],
                            "truth": truth.copy(),
                            "medsam_mask": pred_mask.copy(),
                            "medsam_dice": dice,
                        }
            if i % 500 == 0 or i == 3325:
                print(f"[MedSAM DSAD test] {i} frames ({time.perf_counter() - t_start:.1f}s)", flush=True)

    # 2) AMOS Simulated Test (standard 128 + novel 128 = 256 targets across 4 CT subjects)
    sim_rows: list[dict[str, Any]] = []
    sim_std_stream = sim_frames(AMOS_ROOT / "rendered_test", "sim", split="test")
    sim_novel_stream = sim_frames(AMOS_ROOT / "rendered_test_novel_views", "novel", split="test")
    with torch.inference_mode(), ctx:
        for image, annotations, frame in chain(sim_std_stream, sim_novel_stream):
            w, h = image.size
            pix = torch.from_numpy(prepare_medsam_image(image)).unsqueeze(0).to(device)
            emb = medsam.get_image_embeddings(pix)
            boxes_1024 = scale_boxes_to_1024([a["box"] for a, _ in annotations], w, h)
            for (ann, truth), b1024 in zip(annotations, boxes_1024):
                pred_mask = _medsam_mask_from_embedding(medsam, emb, b1024, h, w)
                dice, iou = binary_dice_iou(pred_mask, truth)
                sim_rows.append({
                    "panel": frame["panel"],
                    "sample": ann["sample"],
                    "subject": frame["subject"],
                    "organ": ann["target"],
                    "raw_structure": ann["organ"],
                    "dice": dice,
                    "iou": iou,
                })
                if "sim_pancreas" not in qual_candidates and frame["panel"] == "sim" and ann["target"] == "pancreas":
                    qual_candidates["sim_pancreas"] = {
                        "tag": f"AMOS Sim ({frame['subject']})",
                        "organ": ann["target"],
                        "image": image.copy(),
                        "box": ann["box"],
                        "truth": truth.copy(),
                        "medsam_mask": pred_mask.copy(),
                        "medsam_dice": dice,
                    }

    # 3) 정성 비교 4장에 대해 우리 SegFormer-B0 예측 마스크·확률 추출
    segformer, _, seg_sha = checkpoint(ADAPTED_CKPT, device)
    qual_list = [qual_candidates[k] for k in ("liver", "spleen", "pancreas", "sim_pancreas") if k in qual_candidates]
    for ex in qual_list:
        pred = segment_boxes(segformer, ex["image"], [ex["box"]], device)[0]
        ours_dice, _ = binary_dice_iou(pred["mask"], ex["truth"])
        ex["ours_mask"] = pred["mask"]
        ex["ours_dice"] = ours_dice
        ex["ours_label"] = pred["label"]
        ex["ours_p"] = float(max(pred["probabilities"]))

    _write_csv(out_dir / "per_target_dsad.csv", dsad_rows)
    _write_csv(out_dir / "per_target_sim.csv", sim_rows)

    dsad_agg = _aggregate_per_target(dsad_rows)
    sim_agg = _aggregate_per_target(sim_rows)
    ours_ref = _load_ours_reference_metrics()

    meta = {
        "medsam_repo": MEDSAM_REPO,
        "medsam_revision": MEDSAM_REVISION,
        "medsam_sha256": medsam_sha,
        "medsam_params_m": medsam_params_m,
        "medsam_fp32_ms": medsam_fp32_ms,
        "medsam_bf16_ms": medsam_bf16_ms,
        "used_bf16": use_bf16,
        "fp32_vs_bf16_mean_dice_diff": float(np.mean(fp32_vs_bf16_diffs)) if fp32_vs_bf16_diffs else 0.0,
        "fp32_vs_bf16_max_dice_diff": float(np.max(fp32_vs_bf16_diffs)) if fp32_vs_bf16_diffs else 0.0,
        "ours_checkpoint_sha256": seg_sha,
    }

    cmp_fig = out_dir / "medsam_vs_ours.png"
    qual_fig = out_dir / "qualitative_examples.png"
    plot_medsam_comparison(dsad_agg, sim_agg, ours_ref, meta, cmp_fig)
    if qual_list:
        plot_qualitative_examples(qual_list, qual_fig)
        shutil.copy2(qual_fig, docs_figs / "perception_medsam_qualitative.png")
    shutil.copy2(cmp_fig, docs_figs / "perception_medsam_comparison.png")

    summary = {
        "meta": meta,
        "dsad_test": dsad_agg,
        "amos_sim_test": sim_agg,
        "ours_reference": {
            "overall": ours_ref["overall"],
            "by_class": {f"{p}/{o}": v for (p, o), v in ours_ref["by_class"].items()},
        },
    }
    write_json(out_dir / "summary.json", summary)

    # Markdown 표 저장 및 출력
    lines = [
        "# MedSAM (Official ViT-B, Ma et al. Nature Comms 2024) vs. Ours (SegFormer-B0)",
        "",
        f"- MedSAM: `{MEDSAM_REPO}` (`sha256:{medsam_sha[:12]}`, {medsam_params_m:.2f}M params, FP32 {medsam_fp32_ms:.1f} ms / BF16 {medsam_bf16_ms:.1f} ms)",
        f"- Ours SegFormer-B0: `{ADAPTED_CKPT}` (`sha256:{seg_sha[:12]}`, 3.74M params, FP32 10.4 ms)",
        "",
        "## 1. DSAD Independent Test (n=3,328 targets, 8 surgeries)",
        "| 장기 (N) | MedSAM Dice (GT Box) | Ours Dice (GT+25% ROI) | Ours Dice (Full-frame Auto) | Ours Cls F1 (ROI / Auto) |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for o in ORGANS:
        md = dsad_agg["by_organ"][o]
        oc = ours_ref["by_class"][("real", o)]
        lines.append(
            f"| {o} ({md['n']}) | {md['mean_dice']:.4f} | {oc['oracle_dice']:.4f} | {oc['auto_dice']:.4f} | "
            f"{oc['oracle_f1']:.3f} / {oc['auto_f1']:.3f} |"
        )
    lines.append(
        f"| **Macro Avg** ({dsad_agg['n']}) | **{dsad_agg['macro_organ_dice']:.4f}** | "
        f"**{ours_ref['overall']['real']['oracle_dice']:.4f}** | **{ours_ref['overall']['real']['auto_dice']:.4f}** | "
        f"**{ours_ref['overall']['real']['oracle_f1']:.3f} / {ours_ref['overall']['real']['auto_f1']:.3f}** |"
    )

    lines.extend([
        "",
        "## 2. AMOS Simulated Test (n=256 targets, 4 unseen CT patients: std 128 + novel 128)",
        "| 장기 (N) | MedSAM Dice (GT Box) | Ours Dice (GT+25% ROI) | Ours Dice (Full-frame Auto) | Ours Auto F1 (std / novel) |",
        "| --- | ---: | ---: | ---: | --- |",
    ])
    for o in ORGANS:
        md = sim_agg["by_organ"][o]
        s_std = ours_ref["by_class"][("sim", o)]
        s_nov = ours_ref["by_class"][("novel", o)]
        lines.append(
            f"| {o} ({md['n']}) | {md['mean_dice']:.4f} | {0.5*(s_std['oracle_dice']+s_nov['oracle_dice']):.4f} | "
            f"{0.5*(s_std['auto_dice']+s_nov['auto_dice']):.4f} | {s_std['auto_f1']:.3f} / {s_nov['auto_f1']:.3f} |"
        )
    s_ov, n_ov = ours_ref["overall"]["sim"], ours_ref["overall"]["novel"]
    lines.append(
        f"| **Macro Avg** ({sim_agg['n']}) | **{sim_agg['macro_organ_dice']:.4f}** | "
        f"**{0.5*(s_ov['oracle_dice']+n_ov['oracle_dice']):.4f}** | **{0.5*(s_ov['auto_dice']+n_ov['auto_dice']):.4f}** | "
        f"**{s_ov['auto_f1']:.3f} / {n_ov['auto_f1']:.3f}** |"
    )
    table_text = "\n".join(lines) + "\n"
    (out_dir / "tables.md").write_text(table_text, encoding="utf-8")
    print(table_text)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    run(out_dir=parser.parse_args().out)


if __name__ == "__main__":
    main()
