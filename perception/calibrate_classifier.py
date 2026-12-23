"""동결된 SegFormer-B0 분류기의 온도 스케일링 확률 보정, 독립 테스트 혼동 행렬 추출 및 그림 생성.

규칙:
  - 온도 스칼라 T*는 DSAD 검증(3수술, 1,978표적) logits에서만 최적화한다.
  - 보정 전/후 평가와 혼동 행렬 산출은 DSAD 독립 테스트(8수술, 3,328표적) 및
    AMOS CT 생성 독립 테스트(4환자, 256표적)에서 수행한다.
  - 추론은 수치 안정성을 위해 AMP 없이 FP32로 실행한다.

실행:
    python -X utf8 -m perception.calibrate_classifier
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from haptic.contracts import ORGANS
from perception.adaptation_data import read_manifest
from perception.amos_assets import ROOT as AMOS_ROOT
from perception.calibration import classification_summary, fit_temperature
from perception.dsad_data import LABELS
from perception.evaluate_organ_rgb import checkpoint, sample as sim_sample
from perception.train_vision import write_json
from perception.vision_data import VisionDataset

DSAD_ROOT = Path("data/dsad")
ADAPTED_CKPT = Path("results/perception_sim_amos/adaptation_seed311/segformer_b0_joint_seed0_mask_refined_half")
DSAD_ONLY_CKPT = Path("results/perception_vision/full_seed0_20261120/segformer_b0_joint_seed0")
DEFAULT_CONFUSION_OUT = Path("perception/artifacts/confusion.json")
DEFAULT_RESULTS_DIR = Path("results/perception_calibration")
DOCS_FIGS_DIR = Path("docs/figs")


@torch.inference_mode()
def collect_dsad_logits_multi(
    models: dict[str, torch.nn.Module],
    split: str,
    device: str,
    batch_size: int = 32,
    workers: int = 6,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """DSAD 준비 분할을 한 번만 병렬 디코딩해 여러 모델의 FP32 class logits와 라벨을 추출한다."""
    ds = VisionDataset(DSAD_ROOT, split, 512, augment=False)
    n = len(ds)
    logits_map: dict[str, list[np.ndarray]] = {k: [] for k in models}
    labels_list: list[np.ndarray] = []

    def _load_one(idx: int):
        item = ds[idx]
        return item["image"], item["label"]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            batch_items = list(pool.map(_load_one, range(start, end)))
            inputs = torch.stack([it[0] for it in batch_items]).to(device=device, dtype=torch.float32)
            labels = torch.stack([it[1] for it in batch_items]).numpy()
            labels_list.append(labels)
            for name, model in models.items():
                cls_logits = model(inputs)["class_logits"].float()
                if not torch.all(torch.isfinite(cls_logits)):
                    raise ValueError(f"Non-finite class_logits for {name} on DSAD {split}")
                logits_map[name].append(cls_logits.cpu().numpy())
            if end == n or end % 640 == 0:
                print(f"[DSAD {split}] {end}/{n}", flush=True)

    return {k: np.concatenate(v, axis=0) for k, v in logits_map.items()}, np.concatenate(labels_list, axis=0)


@torch.inference_mode()
def collect_sim_logits_multi(
    models: dict[str, torch.nn.Module],
    manifest_dirs: list[Path],
    split: str,
    device: str,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """AMOS CT 생성 RGB 분할을 한 번만 읽어 여러 모델의 FP32 class logits와 라벨을 추출한다."""
    logits_map: dict[str, list[np.ndarray]] = {k: [] for k in models}
    labels_list: list[np.ndarray] = []
    for root in manifest_dirs:
        manifest = read_manifest(root)
        rows = [r for r in manifest["rows"] if r["split"] == split]
        if not rows:
            raise ValueError(f"No rows for split={split!r} in {root}")
        for row in rows:
            image, batch, _, _ = sim_sample(root, row, device)
            img_f = image.float()
            labels_list.append(batch["label"].cpu().numpy())
            for name, model in models.items():
                cls_logits = model(img_f)["class_logits"].float()
                if not torch.all(torch.isfinite(cls_logits)):
                    raise ValueError(f"Non-finite class_logits for {name} on SIM {root}/{row['sample']}")
                logits_map[name].append(cls_logits.cpu().numpy())
    return {k: np.concatenate(v, axis=0) for k, v in logits_map.items()}, np.concatenate(labels_list, axis=0)


def _plot_reliability_panel(ax: plt.Axes, summary: dict, title: str) -> None:
    bins = summary["bins"]
    centers = np.array([(b["bin_lower"] + b["bin_upper"]) * 0.5 for b in bins], dtype=float)
    width = 1.0 / len(bins) * 0.85
    accs = np.array([0.0 if b["accuracy"] is None else float(b["accuracy"]) for b in bins], dtype=float)
    confs = np.array([centers[i] if b["confidence"] is None else float(b["confidence"]) for i, b in enumerate(bins)], dtype=float)
    counts = np.array([b["count"] for b in bins], dtype=float)
    has = counts > 0

    ax.plot([0.0, 1.0], [0.0, 1.0], "--", color="0.45", lw=1.2, label="Perfect calibration")
    ax.bar(centers[has], accs[has], width=width, color="#0072B2", alpha=0.82, edgecolor="#004C77", lw=0.7, label="Empirical accuracy")
    for c, a, cf, flag in zip(centers, accs, confs, has):
        if flag:
            lo, hi = min(a, cf), max(a, cf)
            ax.plot([c, c], [lo, hi], color="#D55E00", lw=1.6, alpha=0.85)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Predicted confidence (max probability, 0-1)")
    ax.set_ylabel("Empirical accuracy (0-1)")
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.25)
    ax.text(
        0.04,
        0.74,
        f"T = {summary['temperature']:.3f}\nECE = {summary['ece']:.4f}\nNLL = {summary['nll']:.4f}\nBrier = {summary['brier']:.4f}\nAcc = {summary['accuracy']:.3f}",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.9, "edgecolor": "0.75"},
    )
    ax.legend(loc="lower right", fontsize=8)


def plot_reliability_diagram(dsad_before: dict, dsad_after: dict, sim_before: dict, sim_after: dict, path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.6), sharex=True, sharey=True)
    _plot_reliability_panel(axes[0, 0], dsad_before, f"DSAD Test (n={dsad_before['n_samples']}) — Uncalibrated")
    _plot_reliability_panel(axes[0, 1], dsad_after, f"DSAD Test (n={dsad_after['n_samples']}) — Temperature Scaled")
    _plot_reliability_panel(axes[1, 0], sim_before, f"AMOS Sim Test (n={sim_before['n_samples']}) — Uncalibrated")
    _plot_reliability_panel(axes[1, 1], sim_after, f"AMOS Sim Test (n={sim_after['n_samples']}) — Temperature Scaled")
    fig.suptitle("SegFormer-B0 Probability Calibration (T fitted on DSAD Validation only)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_confusion_matrices(dsad_summary: dict, sim_summary: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8))
    panels = [
        (axes[0], dsad_summary, f"DSAD Independent Test (n={dsad_summary['n_samples']}, F1={dsad_summary['macro_f1']:.3f})"),
        (axes[1], sim_summary, f"AMOS Sim Test (n={sim_summary['n_samples']}, F1={sim_summary['macro_f1']:.3f})"),
    ]
    for ax, summary, title in panels:
        cm = np.asarray(summary["rows_true_cols_pred"], dtype=int)
        norm = np.asarray(summary["row_normalized"], dtype=float)
        im = ax.imshow(norm, vmin=0.0, vmax=1.0, cmap="Blues")
        ax.set_xticks(range(len(ORGANS)))
        ax.set_yticks(range(len(ORGANS)))
        ax.set_xticklabels(ORGANS, rotation=20)
        ax.set_yticklabels(ORGANS)
        ax.set_xlabel("Predicted organ class")
        ax.set_ylabel("True organ class")
        ax.set_title(title, fontsize=10)
        for i in range(len(ORGANS)):
            for j in range(len(ORGANS)):
                pct = norm[i, j] * 100.0
                color = "white" if norm[i, j] > 0.55 else "black"
                ax.text(j, i, f"{cm[i, j]}\n({pct:.1f}%)", ha="center", va="center", color=color, fontsize=8.5)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-normalized recall")
    fig.suptitle("SegFormer-B0 Held-Out Test Confusion Matrices", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _strip_bins(summary: dict) -> dict:
    return {k: v for k, v in summary.items() if k != "bins"}


def run(
    confusion_out: Path = DEFAULT_CONFUSION_OUT,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    docs_figs_dir: Path = DOCS_FIGS_DIR,
) -> dict:
    if list(LABELS) != list(ORGANS):
        raise ValueError(f"LABELS {LABELS} != ORGANS {ORGANS}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)

    results_dir.mkdir(parents=True, exist_ok=True)
    confusion_out.parent.mkdir(parents=True, exist_ok=True)
    docs_figs_dir.mkdir(parents=True, exist_ok=True)

    # 1) 선정된 모델(실제+생성 혼합 적응 SegFormer-B0)과 비교용 DSAD 전용 모델 로드 및 SHA-256 검증
    adapted_model, adapted_meta, adapted_sha = checkpoint(ADAPTED_CKPT, device)
    dsad_model, dsad_meta, dsad_sha = checkpoint(DSAD_ONLY_CKPT, device)
    models = {"adapted": adapted_model, "dsad_only": dsad_model}

    dsad_val_logits_map, dsad_val_y = collect_dsad_logits_multi(models, "validation", device)
    dsad_test_logits_map, dsad_test_y = collect_dsad_logits_multi(models, "test", device)

    sim_std_dir = AMOS_ROOT / "rendered_test"
    sim_novel_dir = AMOS_ROOT / "rendered_test_novel_views"
    sim_std_logits_map, sim_std_y = collect_sim_logits_multi(models, [sim_std_dir], "test", device)
    sim_novel_logits_map, sim_novel_y = collect_sim_logits_multi(models, [sim_novel_dir], "test", device)

    dsad_val_logits = dsad_val_logits_map["adapted"]
    dsad_test_logits = dsad_test_logits_map["adapted"]
    sim_std_logits = sim_std_logits_map["adapted"]
    sim_all_logits = np.concatenate([sim_std_logits, sim_novel_logits_map["adapted"]], axis=0)
    sim_all_y = np.concatenate([sim_std_y, sim_novel_y], axis=0)

    # 온도 T*는 오직 DSAD 검증 분할에서만 적합
    temp_adapted = fit_temperature(dsad_val_logits, dsad_val_y)

    adapted_eval = {
        "dsad_val_before": classification_summary(dsad_val_logits, dsad_val_y, temperature=1.0),
        "dsad_val_after": classification_summary(dsad_val_logits, dsad_val_y, temperature=temp_adapted),
        "dsad_test_before": classification_summary(dsad_test_logits, dsad_test_y, temperature=1.0),
        "dsad_test_after": classification_summary(dsad_test_logits, dsad_test_y, temperature=temp_adapted),
        "sim_test_before": classification_summary(sim_all_logits, sim_all_y, temperature=1.0),
        "sim_test_after": classification_summary(sim_all_logits, sim_all_y, temperature=temp_adapted),
        "sim_std_before": classification_summary(sim_std_logits, sim_std_y, temperature=1.0),
        "sim_std_after": classification_summary(sim_std_logits, sim_std_y, temperature=temp_adapted),
    }

    # 2) 비교용 DSAD 전용 SegFormer-B0 기준 모델 평가
    ref_val_logits = dsad_val_logits_map["dsad_only"]
    ref_test_logits = dsad_test_logits_map["dsad_only"]
    ref_sim_logits = np.concatenate([sim_std_logits_map["dsad_only"], sim_novel_logits_map["dsad_only"]], axis=0)
    ref_sim_y = sim_all_y
    temp_dsad_only = fit_temperature(ref_val_logits, dsad_val_y)

    dsad_only_eval = {
        "dsad_val_before": classification_summary(ref_val_logits, dsad_val_y, temperature=1.0),
        "dsad_val_after": classification_summary(ref_val_logits, dsad_val_y, temperature=temp_dsad_only),
        "dsad_test_before": classification_summary(ref_test_logits, dsad_test_y, temperature=1.0),
        "dsad_test_after": classification_summary(ref_test_logits, dsad_test_y, temperature=temp_dsad_only),
        "sim_test_before": classification_summary(ref_sim_logits, ref_sim_y, temperature=1.0),
        "sim_test_after": classification_summary(ref_sim_logits, ref_sim_y, temperature=temp_dsad_only),
    }

    # 3) confusion.json 저장 (ConfusionPerception 및 SegFormerPrior 호환)
    confusion_payload = {
        "note": "SegFormer-B0 (real+sim adapted) independent held-out test confusion matrices with DSAD-validation temperature scaling.",
        "source": f"SegFormer-B0 (adaptation_seed311, sha256:{adapted_sha[:12]}, DSAD test 8 surgeries / AMOS test 4 subjects)",
        "model": adapted_meta["model"],
        "checkpoint_dir": str(ADAPTED_CKPT),
        "checkpoint_sha256": adapted_sha,
        "labels": list(ORGANS),
        "split": "dsad_test_8_surgeries",
        "calibration_fit_split": "dsad_validation_3_surgeries",
        "n_samples": adapted_eval["dsad_test_after"]["n_samples"],
        "temperature_T": temp_adapted,
        "rows_true_cols_pred": adapted_eval["dsad_test_after"]["rows_true_cols_pred"],
        "metrics_before": _strip_bins(adapted_eval["dsad_test_before"]),
        "metrics_after": _strip_bins(adapted_eval["dsad_test_after"]),
        "sim_test_split": "amos_test_4_subjects_std_and_novel",
        "sim_test_n_samples": adapted_eval["sim_test_after"]["n_samples"],
        "sim_test_rows_true_cols_pred": adapted_eval["sim_test_after"]["rows_true_cols_pred"],
        "sim_test_metrics_before": _strip_bins(adapted_eval["sim_test_before"]),
        "sim_test_metrics_after": _strip_bins(adapted_eval["sim_test_after"]),
    }
    write_json(confusion_out, confusion_payload)

    # 4) 그림 생성 및 docs/figs 복사
    rel_fig = results_dir / "reliability_diagram.png"
    cm_fig = results_dir / "confusion_matrix.png"
    plot_reliability_diagram(
        adapted_eval["dsad_test_before"],
        adapted_eval["dsad_test_after"],
        adapted_eval["sim_test_before"],
        adapted_eval["sim_test_after"],
        rel_fig,
    )
    plot_confusion_matrices(adapted_eval["dsad_test_after"], adapted_eval["sim_test_after"], cm_fig)
    shutil.copy2(rel_fig, docs_figs_dir / "perception_calibration_reliability.png")
    shutil.copy2(cm_fig, docs_figs_dir / "perception_calibration_confusion.png")

    # 5) 상세 요약 JSON + Markdown 표 저장
    summary_payload = {
        "device": device,
        "primary_model": {
            "name": "segformer_b0_adapted",
            "checkpoint_dir": str(ADAPTED_CKPT),
            "checkpoint_sha256": adapted_sha,
            "temperature_T": temp_adapted,
            "evaluations": {k: _strip_bins(v) for k, v in adapted_eval.items()},
        },
        "reference_dsad_only": {
            "name": "segformer_b0_dsad_only",
            "checkpoint_dir": str(DSAD_ONLY_CKPT),
            "checkpoint_sha256": dsad_sha,
            "temperature_T": temp_dsad_only,
            "evaluations": {k: _strip_bins(v) for k, v in dsad_only_eval.items()},
        },
    }
    write_json(results_dir / "calibration_summary.json", summary_payload)

    lines = [
        "# SegFormer-B0 Probability Calibration & Held-Out Confusion Summary",
        "",
        f"- Primary model: `{ADAPTED_CKPT}` (`sha256:{adapted_sha[:12]}`, $T^* = {temp_adapted:.4f}$ fitted on DSAD validation `n={len(dsad_val_y)}`)",
        f"- Reference DSAD-only model: `{DSAD_ONLY_CKPT}` (`sha256:{dsad_sha[:12]}`, $T^* = {temp_dsad_only:.4f}$ fitted on DSAD validation)",
        "",
        "| 모델 | 분할 | 보정 | N | Temp $T$ | Accuracy | Macro-F1 | NLL | ECE | Brier |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    rows_spec = [
        ("SegFormer (adapted)", "DSAD val", "before", adapted_eval["dsad_val_before"]),
        ("SegFormer (adapted)", "DSAD val", "after", adapted_eval["dsad_val_after"]),
        ("SegFormer (adapted)", "DSAD test (8 surg)", "before", adapted_eval["dsad_test_before"]),
        ("SegFormer (adapted)", "DSAD test (8 surg)", "after", adapted_eval["dsad_test_after"]),
        ("SegFormer (adapted)", "AMOS sim test (std+novel)", "before", adapted_eval["sim_test_before"]),
        ("SegFormer (adapted)", "AMOS sim test (std+novel)", "after", adapted_eval["sim_test_after"]),
        ("SegFormer (DSAD-only)", "DSAD test (8 surg)", "before", dsad_only_eval["dsad_test_before"]),
        ("SegFormer (DSAD-only)", "DSAD test (8 surg)", "after", dsad_only_eval["dsad_test_after"]),
        ("SegFormer (DSAD-only)", "AMOS sim test (std+novel)", "before", dsad_only_eval["sim_test_before"]),
        ("SegFormer (DSAD-only)", "AMOS sim test (std+novel)", "after", dsad_only_eval["sim_test_after"]),
    ]
    for model_name, split_name, stage, s in rows_spec:
        lines.append(
            f"| {model_name} | {split_name} | {stage} | {s['n_samples']} | {s['temperature']:.4f} | "
            f"{s['accuracy']:.4f} | {s['macro_f1']:.4f} | {s['nll']:.4f} | {s['ece']:.4f} | {s['brier']:.4f} |"
        )
    table_text = "\n".join(lines) + "\n"
    (results_dir / "calibration_table.md").write_text(table_text, encoding="utf-8")
    print(table_text)
    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confusion-out", type=Path, default=DEFAULT_CONFUSION_OUT)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = parser.parse_args()
    run(confusion_out=args.confusion_out, results_dir=args.results_dir)


if __name__ == "__main__":
    main()
