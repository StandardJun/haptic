"""선행 연구 모델(ResNet-18, DeepLabv3-ResNet50, MobileNetV4+U-Net, Faster R-CNN, Vanilla SegFormer)
대비 제안 파이프라인(Mixed-Adapted + Calibrated SegFormer-B0 + Literature MRE Prior)의 정량 비교.

모든 비전 평가는 기존 동결 체크포인트만 추론하며(재학습 없음), 온도 T*는 DSAD 검증(1,978표적)에만 적합해
DSAD 독립 테스트(8수술 3,328표적) 및 AMOS CT 생성 테스트(4환자 256표적)에서 비교한다.

실행:
    python -X utf8 -m perception.benchmark_prior_models
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from haptic.contracts import ORGANS
from perception.calibration import classification_summary, fit_temperature
from perception.train_vision import write_json

BASE_VISION = Path("results/perception_vision/full_seed0_20261120")
ADAPTED_DIR = Path("results/perception_sim_amos/adaptation_seed311/segformer_b0_joint_seed0_mask_refined_half")
TEST_DIR = Path("results/perception_detection/dense_seed311/final_comparison/test")
DEFAULT_OUT = Path("results/perception_prior_work_benchmark")
DOCS_FIGS = Path("docs/figs")

ROI_MODELS: list[tuple[str, str, Path]] = [
    ("resnet18", "ResNet-18 (Cls-only, He et al. 2016)", BASE_VISION / "resnet18_classification_seed0"),
    ("deeplabv3_resnet50", "DeepLabv3-ResNet50 (DSAD ref, Kolbinger 2023)", BASE_VISION / "deeplabv3_resnet50_joint_seed0"),
    ("mobilenetv4_unet", "MobileNetV4+U-Net (Lightweight CNN)", BASE_VISION / "mobilenetv4_unet_joint_seed0"),
    ("segformer_dsad_only", "Vanilla SegFormer-B0 (DSAD-only, Xie 2021)", BASE_VISION / "segformer_b0_joint_seed0"),
    ("ours_adapted", "Ours: Adapted+Calibrated SegFormer-B0", ADAPTED_DIR),
]


def load_frozen_test_csvs(test_dir: Path = TEST_DIR) -> dict[str, Any]:
    """이미 동결 평가된 test/roi_controls.csv 및 test/comparison.csv에서 마스크 Dice·전체화면 지표를 읽는다."""
    roi_rows: dict[tuple[str, str], dict[str, str]] = {}
    with open(test_dir / "roi_controls.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            roi_rows[(r["model"], r["panel"])] = r
    full_rows: dict[tuple[str, str], dict[str, str]] = {}
    with open(test_dir / "comparison.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            full_rows[(r["model"], r["panel"])] = r
    return {"roi": roi_rows, "full": full_rows}


def write_confusion_artifact(
    path: Path,
    name: str,
    temp_t: float,
    real_cm: list[list[int]],
    sim_cm: list[list[int]],
) -> None:
    """SegFormerPrior가 읽을 수 있는 임시 confusion JSON 파일을 기록한다."""
    payload = {
        "note": f"Benchmark confusion artifact for {name}",
        "source": f"{name} (DSAD test 8 surgeries / AMOS test 4 subjects)",
        "labels": list(ORGANS),
        "temperature_T": float(temp_t),
        "rows_true_cols_pred": real_cm,
        "sim_test_rows_true_cols_pred": sim_cm,
    }
    write_json(path, payload)


def summarize_haptic_curve(curve_csv: Path, budgets: tuple[int, ...] = (5, 10, 20, 40)) -> dict[str, dict[int, dict[str, float]]]:
    """explore.run_experiment의 curve.csv에서 사전 조건별·예산별 평균±표준편차를 집계한다."""
    raw: dict[str, dict[int, dict[int, dict[str, str]]]] = {}
    with open(curve_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            raw.setdefault(r["prior"], {}).setdefault(int(r["seed"]), {})[int(r["step"])] = r
    out: dict[str, dict[int, dict[str, float]]] = {}
    for prior_name, by_seed in raw.items():
        out[prior_name] = {}
        seeds = sorted(by_seed)
        for b in budgets:
            dice_vals = np.array([float(by_seed[s][b]["dice_abn"]) for s in seeds], dtype=float)
            det_vals = np.array([float(by_seed[s][b]["detect_rate"]) for s in seeds], dtype=float)
            rmse_vals = np.array([float(by_seed[s][b]["felt_rmse"]) for s in seeds], dtype=float)
            fp_vals = np.array([float(by_seed[s][b]["clean_fp"]) for s in seeds], dtype=float)
            out[prior_name][b] = {
                "dice_mean": float(dice_vals.mean()),
                "dice_sd": float(dice_vals.std()),
                "detect_mean": float(det_vals.mean()),
                "detect_sd": float(det_vals.std()),
                "rmse_mean": float(rmse_vals.mean()),
                "rmse_sd": float(rmse_vals.std()),
                "clean_fp_mean": float(fp_vals.mean()),
            }
    return out


def measure_latency_ms(model, device: str, warmup: int = 10, runs: int = 50) -> float:
    import torch

    x = torch.randn(1, 3, 512, 512, device=device, dtype=torch.float32)
    with torch.inference_mode():
        for _ in range(warmup):
            _ = model(x)
        if device == "cuda":
            torch.cuda.synchronize()
        times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            _ = model(x)
            if device == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))


def plot_comparison_figure(
    vision_rows: list[dict[str, Any]],
    haptic_summary: dict[str, dict[int, dict[str, float]]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    # Panel A: Macro-F1 (DSAD Real Test vs AMOS Sim Test)
    ax = axes[0]
    short_names = ["ResNet-18\n(Cls)", "DeepLabv3\n(DSAD ref)", "MobileNetV4\n+U-Net", "SegFormer\n(DSAD-only)", "Ours\n(Adapted)"]
    real_f1 = [r["dsad_test_macro_f1"] for r in vision_rows]
    sim_f1 = [r["sim_test_macro_f1"] for r in vision_rows]
    x = np.arange(len(vision_rows))
    w = 0.36
    b1 = ax.bar(x - w / 2, real_f1, width=w, color="#0072B2", label="DSAD Real Test (n=3,328)")
    b2 = ax.bar(x + w / 2, sim_f1, width=w, color="#D55E00", label="AMOS Sim Test (n=256)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=8.5)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Macro-F1 score (0-1)")
    ax.set_title("A. Organ Classification Generalization", fontsize=10.5)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)

    # Panel B: ECE Calibration (Before vs After T*)
    ax = axes[1]
    real_before = [r["dsad_test_ece_before"] for r in vision_rows]
    real_after = [r["dsad_test_ece_after"] for r in vision_rows]
    sim_before = [r["sim_test_ece_before"] for r in vision_rows]
    sim_after = [r["sim_test_ece_after"] for r in vision_rows]
    w2 = 0.20
    ax.bar(x - 1.5 * w2, real_before, width=w2, color="#56B4E9", label="DSAD Test (Uncalibrated)")
    ax.bar(x - 0.5 * w2, real_after, width=w2, color="#0072B2", label="DSAD Test (Temp-scaled)")
    ax.bar(x + 0.5 * w2, sim_before, width=w2, color="#E69F00", label="AMOS Sim (Uncalibrated)")
    ax.bar(x + 1.5 * w2, sim_after, width=w2, color="#D55E00", label="AMOS Sim (Temp-scaled)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=8.5)
    ax.set_ylim(0.0, 0.88)
    ax.set_ylabel("Expected Calibration Error, ECE (lower is better)")
    ax.set_title("B. Probability Calibration (T* on Val only)", fontsize=10.5)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.5, loc="upper left")

    # Panel C: Downstream HAPTIC Palpation (budget=5 and budget=10, gp_straddle)
    ax = axes[2]
    arms = [
        ("no_prior", "No Prior\n(GP lit.)"),
        ("deeplabv3_sim", "DeepLabv3\n(Sim)"),
        ("segformer_dsad_sim", "Vanilla SF\n(Sim)"),
        ("ours_sim", "Ours\n(Sim)"),
        ("deeplabv3_real", "DeepLabv3\n(Real)"),
        ("ours_real", "Ours\n(Real)"),
        ("oracle", "Oracle\n(Upper)"),
    ]
    x3 = np.arange(len(arms))
    d5 = [haptic_summary[k][5]["dice_mean"] for k, _ in arms]
    d10 = [haptic_summary[k][10]["dice_mean"] for k, _ in arms]
    det5 = [haptic_summary[k][5]["detect_mean"] for k, _ in arms]
    b_d5 = ax.bar(x3 - w / 2, d5, width=w, color="#009E73", label="Abnormal Dice @ 5 contacts")
    b_d10 = ax.bar(x3 + w / 2, d10, width=w, color="#0072B2", label="Abnormal Dice @ 10 contacts")
    ax2 = ax.twinx()
    ax2.plot(x3, det5, "o--", color="#CC79A7", lw=1.8, markersize=5, label="Detection rate @ 5 contacts")
    ax2.set_ylim(0.0, 1.0)
    ax2.set_ylabel("Detection rate at 5 contacts (0-1)", color="#993366")
    ax.set_xticks(x3)
    ax.set_xticklabels([lbl for _, lbl in arms], fontsize=8)
    ax.set_ylim(0.0, 0.48)
    ax.set_ylabel("Tumor localization Dice (0-1)")
    ax.set_title("C. Downstream 3D Palpation (gp_straddle, 100 scenes)", fontsize=10.5)
    ax.grid(axis="y", alpha=0.25)
    for bar in list(b_d5) + list(b_d10):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=7)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7.5, loc="upper left")

    fig.suptitle("Prior-Work Baselines vs. Proposed Part A Pipeline (DSAD Test + AMOS Sim Test + HAPTIC 3D Palpation)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run(out_dir: Path = DEFAULT_OUT, docs_figs: Path = DOCS_FIGS) -> dict[str, Any]:
    import torch

    from explore.run_experiment import run_experiment
    from perception.amos_assets import ROOT as AMOS_ROOT
    from perception.calibrate_classifier import collect_dsad_logits_multi, collect_sim_logits_multi
    from perception.evaluate_organ_rgb import checkpoint

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)

    out_dir.mkdir(parents=True, exist_ok=True)
    conf_dir = out_dir / "confusions"
    conf_dir.mkdir(parents=True, exist_ok=True)
    docs_figs.mkdir(parents=True, exist_ok=True)

    loaded: dict[str, torch.nn.Module] = {}
    meta_info: dict[str, dict[str, Any]] = {}
    for key, label, ckpt_dir in ROI_MODELS:
        model, summary, sha = checkpoint(ckpt_dir, device)
        n_params_m = sum(p.numel() for p in model.parameters()) / 1e6
        lat_ms = measure_latency_ms(model, device)
        loaded[key] = model
        meta_info[key] = {
            "label": label,
            "checkpoint_dir": str(ckpt_dir),
            "sha256": sha,
            "params_m": n_params_m,
            "latency_ms": lat_ms,
            "task": summary["task"],
        }

    # 1) 모든 5개 모델을 DSAD validation / DSAD test / AMOS sim test에서 단일 패스로 추론
    dsad_val_logits, dsad_val_y = collect_dsad_logits_multi(loaded, "validation", device)
    dsad_test_logits, dsad_test_y = collect_dsad_logits_multi(loaded, "test", device)
    sim_std_dir = AMOS_ROOT / "rendered_test"
    sim_novel_dir = AMOS_ROOT / "rendered_test_novel_views"
    sim_std_logits, sim_std_y = collect_sim_logits_multi(loaded, [sim_std_dir], "test", device)
    sim_novel_logits, sim_novel_y = collect_sim_logits_multi(loaded, [sim_novel_dir], "test", device)
    sim_all_y = np.concatenate([sim_std_y, sim_novel_y], axis=0)

    frozen_csvs = load_frozen_test_csvs()
    vision_rows: list[dict[str, Any]] = []
    cm_paths: dict[str, Path] = {}

    for key, label, _ in ROI_MODELS:
        val_l = dsad_val_logits[key]
        test_l = dsad_test_logits[key]
        sim_l = np.concatenate([sim_std_logits[key], sim_novel_logits[key]], axis=0)

        t_star = fit_temperature(val_l, dsad_val_y)
        r_before = classification_summary(test_l, dsad_test_y, temperature=1.0)
        r_after = classification_summary(test_l, dsad_test_y, temperature=t_star)
        s_before = classification_summary(sim_l, sim_all_y, temperature=1.0)
        s_after = classification_summary(sim_l, sim_all_y, temperature=t_star)

        cpath = conf_dir / f"{key}.json"
        write_confusion_artifact(
            cpath,
            key,
            t_star,
            r_after["rows_true_cols_pred"],
            s_after["rows_true_cols_pred"],
        )
        cm_paths[key] = cpath

        # 마스크 Dice 조회 (classification-only인 resnet18은 None)
        roi_key_map = {
            "resnet18": "resnet18_classification_seed0",
            "deeplabv3_resnet50": "deeplabv3_resnet50_joint_seed0",
            "mobilenetv4_unet": "mobilenetv4_unet_joint_seed0",
            "segformer_dsad_only": "segformer_b0_joint_seed0",
        }
        if key in roi_key_map:
            rk = roi_key_map[key]
            dsad_dice_str = frozen_csvs["roi"][(rk, "real")]["native_mask_dice"]
            sim_dice_str = frozen_csvs["roi"][(rk, "sim")]["native_mask_dice"]
            dsad_dice = float(dsad_dice_str) if dsad_dice_str else None
            sim_dice = float(sim_dice_str) if sim_dice_str else None
        else:
            # ours_adapted의 ROI/자동 마스크 Dice (final_comparison/test/comparison.csv의 oracle_dice / auto_dice)
            dsad_dice = float(frozen_csvs["full"][("segformer_b0", "real")]["oracle_dice"])
            sim_dice = float(frozen_csvs["full"][("segformer_b0", "sim")]["oracle_dice"])

        vision_rows.append({
            "key": key,
            "label": label,
            "params_m": meta_info[key]["params_m"],
            "latency_ms": meta_info[key]["latency_ms"],
            "temperature_T": t_star,
            "dsad_test_acc": r_after["accuracy"],
            "dsad_test_macro_f1": r_after["macro_f1"],
            "dsad_test_nll_before": r_before["nll"],
            "dsad_test_nll_after": r_after["nll"],
            "dsad_test_ece_before": r_before["ece"],
            "dsad_test_ece_after": r_after["ece"],
            "dsad_test_brier_after": r_after["brier"],
            "dsad_test_mask_dice": dsad_dice,
            "sim_test_acc": s_after["accuracy"],
            "sim_test_macro_f1": s_after["macro_f1"],
            "sim_test_nll_before": s_before["nll"],
            "sim_test_nll_after": s_after["nll"],
            "sim_test_ece_before": s_before["ece"],
            "sim_test_ece_after": s_after["ece"],
            "sim_test_brier_after": s_after["brier"],
            "sim_test_mask_dice": sim_dice,
        })

    # 2) 하류 HAPTIC 3D 강성 지도 비교(100장면 × 5시드, gp_straddle)
    priors_cfg = [
        {"name": "no_prior", "override": {"prior": {"name": "confusion_prior", "params": {"mode": "flat"}}, "mapper": {"name": "graph_gp", "params": {"diffuse_prob": 0.0}}}},
        {"name": "resnet18_real", "override": {"prior": {"name": "segformer_prior", "params": {"mode": "classifier", "domain": "real", "confusion_path": str(cm_paths["resnet18"])}}, "mapper": {"name": "graph_gp"}}},
        {"name": "deeplabv3_real", "override": {"prior": {"name": "segformer_prior", "params": {"mode": "classifier", "domain": "real", "confusion_path": str(cm_paths["deeplabv3_resnet50"])}}, "mapper": {"name": "graph_gp"}}},
        {"name": "mobilenet_real", "override": {"prior": {"name": "segformer_prior", "params": {"mode": "classifier", "domain": "real", "confusion_path": str(cm_paths["mobilenetv4_unet"])}}, "mapper": {"name": "graph_gp"}}},
        {"name": "segformer_dsad_real", "override": {"prior": {"name": "segformer_prior", "params": {"mode": "classifier", "domain": "real", "confusion_path": str(cm_paths["segformer_dsad_only"])}}, "mapper": {"name": "graph_gp"}}},
        {"name": "ours_real", "override": {"prior": {"name": "segformer_prior", "params": {"mode": "classifier", "domain": "real", "confusion_path": str(cm_paths["ours_adapted"])}}, "mapper": {"name": "graph_gp"}}},
        {"name": "resnet18_sim", "override": {"prior": {"name": "segformer_prior", "params": {"mode": "classifier", "domain": "sim", "confusion_path": str(cm_paths["resnet18"])}}, "mapper": {"name": "graph_gp"}}},
        {"name": "deeplabv3_sim", "override": {"prior": {"name": "segformer_prior", "params": {"mode": "classifier", "domain": "sim", "confusion_path": str(cm_paths["deeplabv3_resnet50"])}}, "mapper": {"name": "graph_gp"}}},
        {"name": "mobilenet_sim", "override": {"prior": {"name": "segformer_prior", "params": {"mode": "classifier", "domain": "sim", "confusion_path": str(cm_paths["mobilenetv4_unet"])}}, "mapper": {"name": "graph_gp"}}},
        {"name": "segformer_dsad_sim", "override": {"prior": {"name": "segformer_prior", "params": {"mode": "classifier", "domain": "sim", "confusion_path": str(cm_paths["segformer_dsad_only"])}}, "mapper": {"name": "graph_gp"}}},
        {"name": "ours_sim", "override": {"prior": {"name": "segformer_prior", "params": {"mode": "classifier", "domain": "sim", "confusion_path": str(cm_paths["ours_adapted"])}}, "mapper": {"name": "graph_gp"}}},
        {"name": "oracle", "override": {"prior": {"name": "segformer_prior", "params": {"mode": "oracle", "confusion_path": str(cm_paths["ours_adapted"])}}, "mapper": {"name": "graph_gp"}}},
    ]
    exp_cfg = {
        "name": "perception_prior_work_haptic",
        "scene_seed": 20261113,
        "seeds": [0, 1, 2, 3, 4],
        "budgets": [5, 10, 20, 40],
        "workers": 6,
        "base": {
            "n_scenes": 100,
            "validate": False,
            "mesh": {"name": "dome", "params": {"size_m": 0.06, "n": 31, "curvature_radius_m": 0.06}},
            "scenes": {"name": "mock_scenes"},
            "tissue": {"name": "surrogate"},
            "estimator": {"name": "hertz_ls"},
            "press": {"max_depth_m": 0.004, "max_force_N": 1.0},
        },
        "reference_tissue": {"name": "surrogate", "params": {"noise_rel": 0.0, "noise_abs_N": 0.0}},
        "methods": [{"name": "gp_straddle", "policy": {"name": "gp_straddle"}}],
        "priors": priors_cfg,
    }
    exp_out = run_experiment(exp_cfg, out_dir / "haptic_eval", workers=6)
    haptic_summary = summarize_haptic_curve(exp_out / "curve.csv")

    # 3) 전체 화면 자동 검출기 동결 테스트(final_comparison/test/comparison.csv) 발췌
    full_frame_rows = []
    for fk, lbl in [
        ("faster_rcnn_binary", "Faster R-CNN (Binary, Ren 2015)"),
        ("faster_rcnn", "Faster R-CNN (11-Struct, Ren 2015)"),
        ("deeplabv3_resnet50", "DeepLabv3-ResNet50 (Dense+Fusion)"),
        ("mobilenetv4_unet", "MobileNetV4+U-Net (Dense+Fusion)"),
        ("segformer_b0", "Ours: SegFormer-B0 (Dense+Fusion)"),
    ]:
        r_real = frozen_csvs["full"][(fk, "real")]
        r_offset = frozen_csvs["full"][(fk, "offset")]
        full_frame_rows.append({
            "model": lbl,
            "real_top1_recall": float(r_real["top1_recall"]),
            "real_auto_f1": float(r_real["auto_f1"]),
            "real_auto_dice": float(r_real["auto_dice"]),
            "offset_top1_recall": float(r_offset["top1_recall"]),
            "offset_auto_f1": float(r_offset["auto_f1"]),
        })

    fig_path = out_dir / "prior_work_comparison.png"
    plot_comparison_figure(vision_rows, haptic_summary, fig_path)
    shutil.copy2(fig_path, docs_figs / "perception_prior_work_comparison.png")

    payload = {
        "device": device,
        "vision_models": vision_rows,
        "full_frame_test": full_frame_rows,
        "haptic_summary": haptic_summary,
    }
    write_json(out_dir / "summary.json", payload)

    # Markdown 표 저장 및 출력
    md = ["# Prior-Work vs. Proposed Pipeline Benchmark", "", "## 1. ROI Classification, Segmentation & Calibration"]
    md.append("| 모델 | Params (M) | Latency (ms) | T* | DSAD F1 | DSAD Dice | DSAD ECE (전→후) | AMOS Sim F1 | AMOS Sim Dice | AMOS Sim ECE (전→후) |")
    md.append("| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |")
    for r in vision_rows:
        dd = f"{r['dsad_test_mask_dice']:.3f}" if r["dsad_test_mask_dice"] is not None else "N/A (Cls)"
        sd = f"{r['sim_test_mask_dice']:.3f}" if r["sim_test_mask_dice"] is not None else "N/A (Cls)"
        md.append(
            f"| {r['label']} | {r['params_m']:.2f} | {r['latency_ms']:.2f} | {r['temperature_T']:.2f} | "
            f"{r['dsad_test_macro_f1']:.4f} | {dd} | {r['dsad_test_ece_before']:.4f}→{r['dsad_test_ece_after']:.4f} | "
            f"{r['sim_test_macro_f1']:.4f} | {sd} | {r['sim_test_ece_before']:.4f}→{r['sim_test_ece_after']:.4f} |"
        )
    md.extend(["", "## 2. Full-Frame Automatic Detection (from frozen test/comparison.csv)"])
    md.append("| 검출기 | DSAD Top1 Recall | DSAD Auto F1 | DSAD Auto Dice | Offset Sim Top1 Recall | Offset Sim Auto F1 |")
    md.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for r in full_frame_rows:
        md.append(
            f"| {r['model']} | {r['real_top1_recall']:.4f} | {r['real_auto_f1']:.4f} | {r['real_auto_dice']:.4f} | "
            f"{r['offset_top1_recall']:.4f} | {r['offset_auto_f1']:.4f} |"
        )
    md.extend(["", "## 3. Downstream HAPTIC 3D Palpation (gp_straddle, 100 scenes x 5 seeds)"])
    md.append("| 사전 조건 | 예산 5 Dice | 예산 5 탐지율 | 예산 10 Dice | 예산 10 탐지율 | 예산 20 Dice | 예산 40 Dice |")
    md.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for pcfg in priors_cfg:
        pname = pcfg["name"]
        h = haptic_summary[pname]
        md.append(
            f"| {pname} | {h[5]['dice_mean']:.3f} | {h[5]['detect_mean']:.3f} | "
            f"{h[10]['dice_mean']:.3f} | {h[10]['detect_mean']:.3f} | "
            f"{h[20]['dice_mean']:.3f} | {h[40]['dice_mean']:.3f} |"
        )
    text = "\n".join(md) + "\n"
    (out_dir / "tables.md").write_text(text, encoding="utf-8")
    print(text)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    run(out_dir=parser.parse_args().out)


if __name__ == "__main__":
    main()
