"""Four-class classification and padding-aware binary segmentation metrics."""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from perception.dsad_data import LABELS


def vision_loss(outputs, batch, weights, lambda_seg=1.0):
    classification = F.cross_entropy(outputs["class_logits"].float(), batch["label"], weight=weights)
    bce = dice = classification.new_zeros(())
    logits = outputs["mask_logits"]
    if logits is not None:
        logits, target, valid = logits.float(), batch["mask"], batch["valid_pixels"]
        if logits.shape != target.shape or target.shape != valid.shape:
            raise ValueError("Segmentation logits, targets and validity masks must match")
        area = valid.sum((1, 2, 3))
        if torch.any(area <= 0):
            raise ValueError("Every image needs valid ROI pixels")
        bce = ((F.binary_cross_entropy_with_logits(logits, target, reduction="none") * valid)
               .sum((1, 2, 3)) / area).mean()
        probability = logits.sigmoid() * valid
        target = target * valid
        overlap = (probability * target).sum((1, 2, 3))
        dice = (1 - (2 * overlap + 1e-6) /
                (probability.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1e-6)).mean()
    total = classification + lambda_seg * (bce + dice)
    return total, {"loss": float(total.detach()), "classification_loss": float(classification.detach()),
                   "bce_loss": float(bce.detach()), "dice_loss": float(dice.detach())}


class VisionMetrics:
    def __init__(self):
        self.confusion = np.zeros((len(LABELS), len(LABELS)), dtype=np.int64)
        self.n = 0
        self.losses = {}
        self.segmentation = []

    @torch.no_grad()
    def update(self, outputs, batch, losses):
        target = batch["label"].detach().cpu().numpy()
        predicted = outputs["class_logits"].argmax(1).detach().cpu().numpy()
        np.add.at(self.confusion, (target, predicted), 1)
        self.n += len(target)
        for key, value in losses.items():
            self.losses[key] = self.losses.get(key, 0.0) + value * len(target)
        if outputs["mask_logits"] is not None:
            valid = batch["valid_pixels"].bool()
            predicted_mask = (outputs["mask_logits"].float() >= 0) & valid
            target_mask = batch["mask"].bool() & valid
            intersection = (predicted_mask & target_mask).sum((1, 2, 3)).cpu().numpy()
            p = predicted_mask.sum((1, 2, 3)).cpu().numpy()
            t = target_mask.sum((1, 2, 3)).cpu().numpy()
            dice = np.divide(2 * intersection, p + t, out=np.ones(len(t)), where=p + t > 0)
            union = p + t - intersection
            iou = np.divide(intersection, union, out=np.ones(len(t)), where=union > 0)
            for i, label in enumerate(target):
                self.segmentation.append((int(label), str(batch["surgery_id"][i]), float(dice[i]), float(iou[i])))

    def compute(self):
        if not self.n:
            raise ValueError("Cannot report an empty epoch")
        cm = self.confusion
        tp, support, predicted = cm.diagonal(), cm.sum(1), cm.sum(0)
        recall = np.divide(tp, support, out=np.zeros(len(LABELS)), where=support > 0)
        precision = np.divide(tp, predicted, out=np.zeros(len(LABELS)), where=predicted > 0)
        f1 = np.divide(2 * tp, support + predicted, out=np.zeros(len(LABELS)), where=support + predicted > 0)
        report = {key: value / self.n for key, value in self.losses.items()}
        report.update(samples=self.n, accuracy=float(tp.sum() / self.n),
                      macro_f1=float(f1.mean()), balanced_accuracy=float(recall.mean()),
                      rows_true_cols_pred=cm.tolist(),
                      per_class={label: {"support": int(support[i]), "precision": float(precision[i]),
                                         "recall": float(recall[i]), "f1": float(f1[i])}
                                 for i, label in enumerate(LABELS)})
        if self.segmentation:
            per_class = {}
            for label, name in enumerate(LABELS):
                values = [r[2:] for r in self.segmentation if r[0] == label]
                if values:
                    per_class[name] = {"samples": len(values), "dice": float(np.mean(values, axis=0)[0]),
                                       "iou": float(np.mean(values, axis=0)[1])}
            per_surgery = {}
            for surgery in sorted({r[1] for r in self.segmentation}):
                values = [r[2:] for r in self.segmentation if r[1] == surgery]
                per_surgery[surgery] = {"samples": len(values), "dice": float(np.mean(values, axis=0)[0]),
                                        "iou": float(np.mean(values, axis=0)[1])}
            report.update(dice=float(np.mean([r[2] for r in self.segmentation])),
                          iou=float(np.mean([r[3] for r in self.segmentation])),
                          dice_macro_class=float(np.mean([r["dice"] for r in per_class.values()])),
                          iou_macro_class=float(np.mean([r["iou"] for r in per_class.values()])),
                          segmentation_per_class=per_class, segmentation_per_surgery=per_surgery)
        return report
