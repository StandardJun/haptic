"""Reproduce figures from completed single-seed DSAD candidate runs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from perception.compare_vision import collect_runs
from perception.dsad_data import DSADROIDataset, LABELS
from perception.train_vision import TrainConfig, benchmark, setup_runtime, write_json
from perception.vision_data import normalize_image
from perception.vision_models import build_model
from perception.vision_cache import ROICache

COLORS = {"resnet18": "#2878B5", "segformer_b0": "#8064A2", "mobilenetv4_unet": "#2E9678"}
NAMES = {"resnet18": "ResNet-18", "segformer_b0": "SegFormer-B0", "mobilenetv4_unet": "MobileNetV4"}


def display_name(model, task):
    if model == "segformer_b0" and task == "classification":
        return "MiT-B0"
    if model == "mobilenetv4_unet" and task == "joint":
        return "MobileNetV4 + U-Net"
    return NAMES[model]


def roi_baselines(config):
    """Fixed no-RGB rules; no fitting or parameter selection on validation."""
    root, size = Path(config["root"]), config["image_size"]
    prepared = json.loads((root / "prepared/config.json").read_text(encoding="utf-8"))
    if prepared["roi_margin_per_side"] != 0.25:
        raise ValueError("The fixed middle-2/3 baseline requires the declared 25% ROI margin")
    train = DSADROIDataset(root, "train", size)
    validation = DSADROIDataset(root, "validation", size)
    majority = int(np.bincount([row["label_id"] for row in train.records], minlength=4).argmax())
    support = np.bincount([row["label_id"] for row in validation.records], minlength=4)
    n = len(validation)
    scores = {name: [[] for _ in LABELS] for name in ("whole_roi_foreground", "fixed_central_box")}
    cache = ROICache(config["data_cache"], validation) if config["data_cache"] else None
    for i, record in enumerate(validation.records):
        if cache:
            target = cache.arrays["masks"][i, 0]
            left, top, right, bottom = map(int, cache.arrays["padding"][i])
        else:
            sample = validation[i]
            target = sample["mask"][0]
            left, top, right, bottom = map(int, sample["padding_ltrb"])
        width, height = size - left - right, size - top - bottom
        area = float(target.sum())
        label = record["label_id"]
        scores["whole_roi_foreground"][label].append(2 * area / (area + width * height))
        x0, x1 = left + round(width / 6), left + round(5 * width / 6)
        y0, y1 = top + round(height / 6), top + round(5 * height / 6)
        overlap = float(target[y0:y1, x0:x1].sum())
        scores["fixed_central_box"][label].append(2 * overlap / (area + (x1 - x0) * (y1 - y0)))
    return {"split": "validation", "samples": n, "image_used": False, "test_accessed": False,
            "roi_gt_assisted": True, "assumed_context_margin_per_side": 0.25,
            "majority_class": LABELS[majority],
            "majority_macro_f1": float(2 * support[majority] / (n + support[majority]) / 4),
            "majority_accuracy": float(support[majority] / n),
            "segmentation": {name: {"dice_macro_class": float(np.mean([np.mean(group) for group in groups])),
                                    "per_class_dice": {label: float(np.mean(values))
                                                       for label, values in zip(LABELS, groups)}}
                             for name, groups in scores.items()},
            "note": "Fixed middle 2/3 of each valid ROI dimension, from the declared 25% context margin; no validation fitting."}


def save_figure(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white",
                metadata={"Source": "DSAD, Carstens et al. (2023), doi:10.1038/s41597-022-01719-2; CC BY 4.0",
                          "Description": "HAPTIC single-seed target-ROI validation report; not test performance"})
    plt.close(fig)


def audit_completed_runs(configs):
    """Check selected files and epoch counts before producing a comparison."""
    audits, context = [], None
    for config in configs:
        directory = Path(config["out"])
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        history = [json.loads(line) for line in (directory / "history.jsonl").read_text(encoding="utf-8").splitlines()]
        train = DSADROIDataset(config["root"], "train", config["image_size"])
        validation = DSADROIDataset(config["root"], "validation", config["image_size"])
        training_n, validation_n = len(train), len(validation)
        if context is None:
            context = {"train_pool_samples": training_n, "validation_samples": validation_n,
                       "train_surgeries": len({row["surgery_id"] for row in train.records}),
                       "validation_surgeries": len({row["surgery_id"] for row in validation.records})}
        training_n -= int(training_n % config["batch_size"] == 1)
        key = "macro_f1" if config["task"] == "classification" else "dice_macro_class"
        best = max(history, key=lambda row: row["validation"][key])
        if (len(history) != summary["epochs_completed"] or
                [row["epoch"] for row in history] != list(range(1, len(history) + 1)) or
                summary["best_epoch"] != best["epoch"] or summary["best_validation"] != best["validation"]):
            raise ValueError(f"History/selected summary mismatch: {directory}")
        for row in history:
            if row["train"]["samples"] != training_n or row["validation"]["samples"] != validation_n:
                raise ValueError(f"Incomplete epoch: {directory}/{row['epoch']}")
        checkpoint_path = directory / "best.pt"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint["config"] != config or checkpoint["epoch"] != best["epoch"]:
            raise ValueError(f"Checkpoint selection/config mismatch: {directory}")
        if not all(torch.isfinite(value).all().item() for value in checkpoint["model_state"].values()):
            raise ValueError(f"Nonfinite selected weights: {directory}")
        digest = hashlib.sha256()
        with checkpoint_path.open("rb") as file:
            for block in iter(lambda: file.read(4 * 1024 * 1024), b""):
                digest.update(block)
        audits.append({"model": config["model"], "task": config["task"], "epochs": len(history),
                       "selected_epoch": best["epoch"], "selection_metric": key,
                       "train_samples_per_epoch": training_n, "validation_samples_per_epoch": validation_n,
                       "amp_skipped_training_steps": sum(row["train"].get("amp_skipped_steps", 0) for row in history),
                       "recorded_fp32_fallback_batches": sum(row["validation"].get("fp32_fallback_batches", 0) for row in history),
                       "fp32_fallback_counted_epochs": sum("fp32_fallback_batches" in row["validation"] for row in history),
                       "checkpoint_sha256": digest.hexdigest(), "all_model_tensors_finite": True})
        del checkpoint
    return {"runs": audits, "data_context": context, "test_accessed": False,
            "note": "Missing pre-fix fallback counters mean unrecorded, not measured zero; see diagnostics for original completed models."}


def write_markdown(out, result):
    size = result["protocol"]["recipe"]["image_size"]
    context = result["data_context"]
    source_note = ("검증 수치 복구의 정확한 소스 해시 호환성 기록은 ../source_compatibility.json, "
                   "재현 근거는 ../diagnostics/에 보존했다. 정상 출력의 검증 경로와 학습 업데이트를 "
                   "유지한 근거를 확인한 뒤 결과를 함께 수집했다."
                   if result["protocol"].get("explicit_source_compatibility") else
                   "학습 핵심 소스 해시와 공통 데이터·설정·실행 환경의 일치를 확인한 결과다.")
    lines = [f"# DSAD 후보 모델 비교: seed {result['seed']} validation", "",
             f"GT bbox에 문맥 25%를 더한 대상 ROI, {size}×{size} 입력의 초기 비교다. "
             f"train {context['train_pool_samples']:,}개({context['train_surgeries']}수술), "
             f"validation {context['validation_samples']:,}개({context['validation_surgeries']}수술)를 사용했다. "
             "이 보고서는 실제 DSAD 영상만의 결과이며 시뮬레이션 RGB 성능은 미검증이다. "
             "test 평가·확률 보정·실제 메시 연결은 수행하지 않았다.", "",
             "| 조건 | 선택 epoch | Macro-F1 | 클래스 평균 Dice | 클래스 평균 IoU | 파라미터 수 | forward [ms] |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in result["rows"]:
        dice = "—" if row["dice_macro_class"] is None else f"{row['dice_macro_class']:.4f}"
        iou = "—" if row["iou_macro_class"] is None else f"{row['iou_macro_class']:.4f}"
        lines.append(f"| {display_name(row['model'], row['task'])} ({row['task']}) | {row['best_epoch']} | "
                     f"{row['macro_f1']:.4f} | {dice} | {iou} | {row['parameters']:,} | {row['forward_median_ms']:.2f} |")
    best = result["best_joint_dice"]
    baseline = result["roi_geometry_baselines"]
    lines.extend(["", f"실제 DSAD validation에서 마스크 기준 우선 후보는 **{display_name(best['model'], 'joint')}** "
                  f"(validation class-macro Dice {best['dice_macro_class']:.4f})다. "
                  "최종 배포 후보 선정에는 별도의 시뮬레이션 RGB 검증도 필요하다. "
                  "joint는 Dice, 분류 전용은 Macro-F1로 checkpoint를 선택했다. "
                  "각 행의 모든 지표는 해당 checkpoint에서 계산했다.", "",
                  f"단순 기준선: train 최빈 클래스의 Macro-F1 {baseline['majority_macro_f1']:.4f}; "
                  f"유효 ROI 전체 foreground의 Dice {baseline['segmentation']['whole_roi_foreground']['dice_macro_class']:.4f}; "
                  f"고정 중앙 상자의 Dice {baseline['segmentation']['fixed_central_box']['dice_macro_class']:.4f}. "
                  "상자는 유효 ROI 각 축의 중앙 2/3이며 RGB 입력이나 validation 학습을 사용하지 않는다.", "",
                  "시간은 동일 보고 세션에서 측정한 B=1/FP32 모델 순전파 중앙값(10회 준비, 50회 측정)이다. "
                  "전처리·CPU/GPU 전송·3D 투영은 제외하며 다른 앱이 GPU를 공유할 수 있다.", "",
                  "단일 seed와 validation 수술 3건의 결과이므로 통계적 우월성이나 전체 영상에서의 "
                  "장기 검출 성능을 뜻하지 않는다. other는 DSAD의 주석 구조 8종을 묶은 클래스이고, "
                  "마스크는 각 ROI의 지정된 대상 하나만 표현한다. "
                  "backbone별 ImageNet 사전학습 recipe와 모델 크기가 달라 공통 미세조정 조건의 후보 비교로 해석한다. "
                  "다음 단계는 추가 seed 검증, 확정 checkpoint의 확률 보정과 독립 test 평가, "
                  "실제 카메라-메시 정합 조건에서의 예측 마스크 연결이다.", "",
                  source_note, "",
                  "## 재현 자료", "",
                  "- [비교 그림](comparison.png), [학습 곡선](learning_curves.png), [혼동 행렬](confusions.png)",
                  "- [장기별 Dice](segmentation_by_class.png), [고정 validation 마스크 예시](qualitative_validation.png)",
                  "- [수치 CSV](validation.csv), [전체 지표·프로토콜 JSON](summary.json)",
                  "- [공통 시간 측정](common_forward_benchmarks.json), [ROI 기준선](roi_baselines.json)", "",
                  "- [완료 checkpoint·샘플 수·수치 복구 감사](completion_audit.json)", "",
                  "영상 출처: DSAD, Carstens et al. (2023), doi:10.1038/s41597-022-01719-2, CC BY 4.0. "
                  "ROI 자르기 및 마스크 중첩 시각화: HAPTIC.", ""])
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


def confusion_figure(full, out):
    fig, axes = plt.subplots(1, len(full), figsize=(18, 4), sharey=True, layout="constrained")
    for index, (ax, summary) in enumerate(zip(axes, full)):
        cm = np.asarray(summary["best_validation"]["rows_true_cols_pred"], dtype=float)
        normalized = cm / cm.sum(1, keepdims=True)
        picture = ax.imshow(normalized, vmin=0, vmax=1, cmap="Blues")
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{normalized[i,j]:.2f}", ha="center", va="center",
                        color="white" if normalized[i,j]>.55 else "black", fontsize=9)
        ax.set_xticks(range(4), LABELS, rotation=45, ha="right")
        ax.set_yticks(range(4), LABELS)
        ax.set_xlabel("Predicted class")
        if index == 0:
            ax.set_ylabel("True class")
        ax.set_title(display_name(summary["model"], summary["task"]) + "\n" + summary["task"], fontsize=10)
    fig.colorbar(picture, ax=list(axes), fraction=.015, pad=.02, label="Fraction within true class [0-1]")
    save_figure(fig, out / "confusions.png")


def common_benchmarks(configs, out):
    device = setup_runtime(TrainConfig(**configs[0]))
    results = []
    for config in configs:
        checkpoint = torch.load(Path(config["out"]) / "best.pt", map_location="cpu", weights_only=True)
        model = build_model(config["model"], task=config["task"], pretrained=False,
                            dropout=config["dropout"]).to(device).eval()
        model.load_state_dict(checkpoint["model_state"], strict=True)
        measured = benchmark(model, config["image_size"], device, warmup=10, iterations=50)
        results.append({"model": config["model"], "task": config["task"], "seed": config["seed"], **measured})
        del model, checkpoint
        if device.type == "cuda":
            torch.cuda.empty_cache()
    write_json(out / "common_forward_benchmarks.json", {"runs": results,
                "note": "Sequential measurements in one reporting session; other applications may share the GPU. Model forward only, no preprocessing or transfer."})
    return {(row["model"], row["task"], row["seed"]): row for row in results}


def report(root, qualitative=True):
    root = Path(root)
    queue = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    if queue.get("status") != "completed":
        raise ValueError("Complete every queued training job before reporting")
    configs = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    compatibility_path = root / "source_compatibility.json"
    compatibility = json.loads(compatibility_path.read_text()) if compatibility_path.exists() else None
    rows, protocol = collect_runs([config["out"] for config in configs], source_compatibility=compatibility)
    if len({row["seed"] for row in rows}) != 1:
        raise ValueError("This report is for a single-seed comparison")
    full = [json.loads((Path(config["out"]) / "summary.json").read_text(encoding="utf-8")) for config in configs]
    out = root / "report"
    out.mkdir(exist_ok=True)
    audit = audit_completed_runs(configs)
    write_json(out / "completion_audit.json", audit)
    timings = common_benchmarks(configs, out)
    for row in rows:
        row["training_end_forward_ms"] = row["forward_median_ms"]
        row["forward_median_ms"] = timings[(row["model"], row["task"], row["seed"])]["median_ms"]
    classified = [row for row in rows if row["task"] == "classification"]
    joint = [row for row in rows if row["task"] == "joint"]
    baselines = roi_baselines(configs[0])
    write_json(out / "roi_baselines.json", baselines)
    with (out / "validation.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, subset, key, title, unit in (
        (axes[0], classified, "macro_f1", "Classification-only controls", "Macro-F1 [0-1]"),
        (axes[1], joint, "dice_macro_class", "Joint classification + segmentation", "Class-macro Dice [0-1]"),
        (axes[2], rows, "forward_median_ms", f"Forward only, B=1, FP32, {configs[0]['image_size']} px", "Median time [ms]"),
    ):
        values = [row[key] for row in subset]
        labels = [display_name(row["model"], row["task"]) + ("\n(joint)" if row["task"] == "joint" else "") for row in subset]
        ax.bar(range(len(subset)), values, color=[COLORS[row["model"]] for row in subset], width=0.65)
        ax.set_xticks(range(len(subset)), labels, rotation=25 if len(subset)>3 else 0, ha="right" if len(subset)>3 else "center")
        ax.set_ylabel(unit)
        ax.set_title(title)
        ax.set_ylim(0, max(values) * 1.25 if key.endswith("ms") else 1)
        for index, value in enumerate(values):
            ax.text(index, value + (max(values) * 0.025 if key.endswith("ms") else .015), f"{value:.3f}" if not key.endswith("ms") else f"{value:.2f}", ha="center", fontsize=9)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
        if baselines and key == "macro_f1":
            ax.axhline(baselines["majority_macro_f1"], color="gray", ls="--", label="Train majority class")
            ax.legend(fontsize=8, loc="lower left")
        elif baselines and key == "dice_macro_class":
            ax.axhline(baselines["segmentation"]["fixed_central_box"]["dice_macro_class"], color="gray", ls="--", label="Fixed ROI box, no RGB")
            ax.legend(fontsize=8, loc="lower left")
    fig.suptitle(f"DSAD target-ROI validation, seed {rows[0]['seed']} (not test performance)", y=1.02)
    fig.tight_layout()
    save_figure(fig, out / "comparison.png")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for config in configs:
        history = [json.loads(line) for line in (Path(config["out"]) / "history.jsonl").read_text().splitlines()]
        column = int(config["task"] == "joint")
        key = "dice_macro_class" if column else "macro_f1"
        color, name = COLORS[config["model"]], display_name(config["model"], config["task"])
        epochs = [row["epoch"] for row in history]
        axes[0, column].plot(epochs, [row["validation"][key] for row in history], label=name, color=color)
        axes[1, column].plot(epochs, [row["train"]["loss"] for row in history], label=name, color=color)
    for column, title in enumerate(("Classification-only", "Joint")):
        axes[0, column].set_title(title)
        axes[0, column].set_ylabel("Validation Macro-F1 [0-1]" if column == 0 else "Validation class-macro Dice [0-1]")
        axes[0, column].set_ylim(0, 1)
        axes[1, column].set_ylabel("Train loss [dimensionless]")
        for ax in axes[:, column]:
            ax.set_xlabel("Epoch [count]")
            ax.grid(alpha=.2)
            ax.legend()
    fig.tight_layout()
    save_figure(fig, out / "learning_curves.png")

    confusion_figure(full, out)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(LABELS))
    for i, summary in enumerate(row for row in full if row["task"] == "joint"):
        metrics = summary["best_validation"]["segmentation_per_class"]
        values = [metrics[label]["dice"] for label in LABELS]
        positions = x + (i - .5) * .28
        ax.bar(positions, values, width=.28, color=COLORS[summary["model"]],
               label=display_name(summary["model"], "joint"))
        for position, value in zip(positions, values):
            ax.text(position, value + .015, f"{value:.3f}", ha="center", fontsize=8)
    ax.plot(x, [baselines["segmentation"]["fixed_central_box"]["per_class_dice"][label] for label in LABELS],
            "x--", color="gray", label="Fixed ROI box, no RGB")
    ax.set_xticks(x, LABELS)
    ax.set_ylabel("Mean per-sample Dice [0-1]")
    ax.set_ylim(0, 1)
    ax.set_title("Validation segmentation by target class (Dice-selected checkpoints)")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save_figure(fig, out / "segmentation_by_class.png")

    result = {"scope": "single_seed_validation", "seed": rows[0]["seed"], "test_evaluated": False,
              "selection_scope": "dsad_validation_only", "simulation_evaluated": False, "deployment_ready": False,
              "roi_gt_assisted": True, "rows": rows, "data_context": audit["data_context"],
              "best_classification": max(classified, key=lambda row: row["macro_f1"]),
              "best_joint_dice": max(joint, key=lambda row: row["dice_macro_class"]),
              "protocol": protocol, "roi_geometry_baselines": baselines}
    write_json(out / "summary.json", result)
    if qualitative:
        qualitative_masks(configs, out)
    write_markdown(out, result)
    return result


@torch.no_grad()
def qualitative_masks(configs, out):
    selected = [config for config in configs if config["task"] == "joint"]
    size = selected[0]["image_size"]
    dataset = DSADROIDataset(selected[0]["root"], "validation", image_size=size)
    indices = [next(i for i, row in enumerate(dataset.records) if row["label_id"] == label) for label in range(4)]
    samples = [dataset[index] for index in indices]
    image = torch.stack([normalize_image(torch.from_numpy(row["image"])) for row in samples])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictions = []
    torch.set_num_threads(4)
    for config in selected:
        checkpoint = torch.load(Path(config["out"]) / "best.pt", map_location="cpu", weights_only=True)
        model = build_model(config["model"], task="joint", pretrained=False, dropout=config["dropout"]).to(device).eval()
        model.load_state_dict(checkpoint["model_state"], strict=True)
        output = model(image.to(device))
        if any(not torch.isfinite(value).all().item() for value in output.values() if value is not None):
            raise FloatingPointError("Nonfinite FP32 qualitative prediction")
        predictions.append({"mask": (output["mask_logits"] >= 0).cpu().numpy()[:,0],
                            "label": output["class_logits"].argmax(1).cpu().tolist()})
        del model, checkpoint, output
    fig, axes = plt.subplots(4, 4, figsize=(13, 12))
    example_results = []
    for i, sample in enumerate(samples):
        rgb = sample["image"].transpose(1,2,0)
        left, top, right, bottom = sample["padding_ltrb"]
        valid = np.zeros((size,size), dtype=bool)
        valid[top:size-bottom, left:size-right] = True
        example = {"sample_id": sample["sample_id"], "true_class": LABELS[i], "predictions": []}
        for j in range(4):
            ax = axes[i,j]
            ax.imshow(rgb)
            if j:
                mask = sample["mask"][0].astype(bool) if j == 1 else predictions[j-2]["mask"][i] & valid
                overlay = np.zeros((size,size,4), dtype=float)
                overlay[mask] = (0.1, 1, 0.3, .42)
                ax.imshow(overlay)
            ax.set_xticks([0,size//2,size-1])
            ax.set_yticks([0,size//2,size-1])
            if i == 3:
                ax.set_xlabel("u [px]")
            if j == 0:
                ax.set_ylabel(f"{LABELS[i]}\nv [px]")
            if i == 0:
                ax.set_title(("Input target ROI", "Ground truth", "SegFormer-B0", "MobileNetV4 + U-Net")[j])
            if j >= 2:
                truth = sample["mask"][0].astype(bool) & valid
                denominator = int(mask.sum() + truth.sum())
                dice = 2 * int((mask & truth).sum()) / denominator if denominator else 1.0
                predicted_class = LABELS[predictions[j-2]["label"][i]]
                ax.text(.02, .98, f"Pred: {predicted_class} | Dice {dice:.3f}",
                        transform=ax.transAxes, va="top", color="white", fontsize=8,
                        bbox={"facecolor": "black", "alpha": .65, "edgecolor": "none"})
                example["predictions"].append({"model": selected[j-2]["model"],
                                               "class": predicted_class, "dice": dice})
        example_results.append(example)
    fig.suptitle("Fixed validation examples: first target ROI in each class; threshold 0.5", y=1.005)
    fig.tight_layout()
    fig.text(.5, -.01, "Images: DSAD (Carstens et al., 2023), CC BY 4.0. ROI crops and mask overlays: HAPTIC.",
             ha="center", fontsize=8)
    save_figure(fig, out / "qualitative_validation.png")
    write_json(out / "qualitative_samples.json", {"split": "validation", "selection": "first_record_per_class",
                                                  "sample_ids": [row["sample_id"] for row in samples],
                                                  "examples": example_results, "precision": "float32",
                                                  "test_accessed": False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="results/perception_vision/full_seed0_20261120")
    parser.add_argument("--no-qualitative", action="store_true")
    args = parser.parse_args()
    result = report(args.root, not args.no_qualitative)
    print(json.dumps({"classification": result["best_classification"], "joint": result["best_joint_dice"]}))


if __name__ == "__main__":
    main()
