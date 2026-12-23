"""Class-agnostic full-frame box detector followed by the fixed RGB organ classifier/segmenter."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torchvision.models import resnet18
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.backbone_utils import BackboneWithFPN
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor, TwoMLPHead
from torchvision.ops import FrozenBatchNorm2d, MultiScaleRoIAlign, nms

from perception.dsad_data import LABELS, SOURCE_ORGANS, expand_roi, prepare_rgb_roi
from perception.dense_locator import DenseLocator, FORMAT as DENSE_FORMAT, mask_proposals, review_boxes
from perception.evaluate_organ_rgb import checkpoint
from perception.train_vision import write_json
from perception.vision_data import normalize_image

SHORT_SIDE, MAX_SIDE = 320, 512
SCORE_THRESHOLD, MAX_BOXES = .30, 3


def build_detector(weights=None, *, structure_aware=False):
    encoder = resnet18(weights=None, norm_layer=FrozenBatchNorm2d)
    if weights is not None:
        encoder.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    layers = {f"layer{i+1}": str(i) for i in range(4)}
    backbone = BackboneWithFPN(encoder, layers, [64, 128, 256, 512], 128)
    anchors = AnchorGenerator(tuple((s,) for s in (24, 48, 96, 192, 320)), ((.25, .5, 1., 2., 4.),)*5)
    classes = 1 + len(SOURCE_ORGANS) if structure_aware else 2
    return FasterRCNN(backbone, num_classes=None, min_size=SHORT_SIDE, max_size=MAX_SIDE,
                      rpn_anchor_generator=anchors, rpn_pre_nms_top_n_train=600, rpn_pre_nms_top_n_test=400,
                      rpn_post_nms_top_n_train=240, rpn_post_nms_top_n_test=160, box_batch_size_per_image=128,
                      box_roi_pool=MultiScaleRoIAlign(list(layers.values()), 5, 2),
                      box_head=TwoMLPHead(128*5*5, 256), box_predictor=FastRCNNPredictor(256, classes),
                      box_score_thresh=SCORE_THRESHOLD, box_nms_thresh=.5,
                      box_detections_per_img=30 if structure_aware else MAX_BOXES)


def resize_frame(image):
    factor = min(SHORT_SIDE/min(image.size), MAX_SIDE/max(image.size))
    size = tuple(max(1, round(v*factor)) for v in image.size)
    return image.convert("RGB").resize(size, Image.Resampling.BILINEAR)


def rgb_tensor(image):
    return torch.from_numpy(np.array(image)).permute(2, 0, 1).float().div_(255)


def restore_mask(mask, transform):
    """Return a binary mask in native frame coordinates, including the area outside the ROI."""
    x0, y0, x1, y1 = transform.crop_xyxy
    l, t, _, _ = transform.padding
    h, w = transform.resized_shape
    inside = Image.fromarray(mask[t:t+h, l:l+w].astype(np.uint8))
    result = np.zeros(transform.source_shape, dtype=bool)
    result[y0:y1, x0:x1] = np.asarray(inside.resize((x1-x0, y1-y0), Image.Resampling.NEAREST)) != 0
    return result


def box_batch(image, boxes, device):
    inputs, transforms = [], []
    for box in boxes:
        roi = expand_roi(box, *image.size, margin=.25)
        canvas, transform = prepare_rgb_roi(image, roi, 512)
        inputs.append(normalize_image(rgb_tensor(canvas)))
        transforms.append(transform)
    return torch.stack(inputs).to(device), transforms


@torch.inference_mode()
def segment_boxes(model, image, boxes, device):
    if not boxes:
        return []
    inputs, transforms = box_batch(image, boxes, device)
    outputs = model(inputs)
    if not all(torch.isfinite(t).all() for t in outputs.values()):
        raise ValueError("Non-finite organ model predictions")
    probabilities = outputs["class_logits"].softmax(1).cpu().numpy()
    masks = (outputs["mask_logits"][:, 0] >= 0).cpu().numpy()
    return [{"box": box, "roi": tr.crop_xyxy, "label": LABELS[int(p.argmax())],
             "probabilities": p.tolist(), "mask": restore_mask(mask, tr)}
            for box, tr, p, mask in zip(boxes, transforms, probabilities, masks)]


class FullFrameOrgans:
    def __init__(self, detector_path, segmenter_dir, device, *, combine_class_evidence=False, grouping="union"):
        self.device = device
        self.detector_path = Path(detector_path).resolve()
        saved = torch.load(detector_path, weights_only=True, map_location="cpu")
        self.structure_aware = saved["format"] == "resnet18-fpn-structure-box-v1"
        dense = saved["format"] == DENSE_FORMAT
        if grouping not in ("union", "split", "hybrid") or (grouping != "union" and not dense):
            raise ValueError("Component grouping requires a dense mask locator")
        self.grouping = grouping
        if combine_class_evidence and not dense:
            raise ValueError("Full-frame class evidence requires a dense structure locator")
        self.combine_class_evidence = combine_class_evidence
        if (self.structure_aware or dense) and saved["structures"] != list(SOURCE_ORGANS):
            raise ValueError("Unexpected detector structure order")
        if not (self.structure_aware or dense) and saved["format"] != "resnet18-fpn-organ-box-v1":
            raise ValueError("Unknown organ detector checkpoint")
        self.detector = (DenseLocator(saved["backbone"]) if dense else
                         build_detector(structure_aware=self.structure_aware))
        self.detector.load_state_dict(saved["model"], strict=True)
        self.detector.eval().to(device)
        self.segmenter, _, self.segmenter_sha = checkpoint(Path(segmenter_dir), device)

    @torch.inference_mode()
    def predict(self, image):
        image = image.convert("RGB")
        evidence = None
        if isinstance(self.detector, DenseLocator) and self.combine_class_evidence:
            boxes, scores, evidence = self.detector.proposals(image, self.device, threshold=SCORE_THRESHOLD,
                                                             max_boxes=MAX_BOXES, with_evidence=True, grouping=self.grouping)
        elif isinstance(self.detector, DenseLocator):
            boxes, scores = self.detector.proposals(image, self.device, threshold=SCORE_THRESHOLD, max_boxes=MAX_BOXES,
                                                   grouping=self.grouping)
        else:
            boxes, scores = self._region_proposals(image)
        return self.label_candidates(segment_boxes(self.segmenter, image, boxes, self.device), scores, evidence)

    @staticmethod
    def label_candidates(segments, scores, evidence):
        predictions = [dict(p, score=s) for p, s in zip(segments, scores, strict=True)]
        if evidence is not None:
            for pred, frame_probs in zip(predictions, evidence, strict=True):
                crop_probs = pred["probabilities"]
                combined = np.sqrt(np.maximum(crop_probs, 1e-8) * np.maximum(frame_probs, 1e-8))
                pred.update(probabilities=(combined/combined.sum()).tolist(), label=LABELS[int(combined.argmax())],
                            roi_probabilities=crop_probs, full_frame_probabilities=frame_probs)
        return predictions

    @torch.inference_mode()
    def predict_with_review_boxes(self, image):
        """Return the usual automatic predictions plus up to three native-frame boxes for review."""
        if not isinstance(self.detector, DenseLocator) or self.grouping != "union":
            raise ValueError("Review alternatives require a dense locator with union grouping")
        image = image.convert("RGB")
        maps, posterior = self.detector.probability_maps(image, self.device)
        union = mask_proposals(maps, posterior, image.size, SCORE_THRESHOLD, MAX_BOXES,
                               with_evidence=self.combine_class_evidence)
        boxes, scores = union[:2]
        segments = segment_boxes(self.segmenter, image, boxes, self.device)
        predictions = self.label_candidates(segments, scores, union[2] if self.combine_class_evidence else None)
        alternatives, _ = mask_proposals(maps, posterior, image.size, SCORE_THRESHOLD, MAX_BOXES, grouping="hybrid")
        return predictions, review_boxes(boxes, alternatives, MAX_BOXES)

    @torch.inference_mode()
    def predict_ranked(self, image, selection):
        """Apply a validation-selected order to the fixed review shortlist."""
        from perception.candidate_ranking import features, review_predictions
        from perception.candidate_pairwise import candidate_order

        if not isinstance(self.detector, DenseLocator) or self.grouping != "union" or not self.combine_class_evidence:
            raise ValueError("Ranked review candidates require a dense union locator and class evidence")
        predictions = review_predictions(self, image)
        order = candidate_order(features(predictions, image.size), selection["rule"], selection["model"])
        return [dict(predictions[i], original_review_rank=i+1, ranking_rule=selection["rule"]) for i in order]

    def load_ranking(self, path):
        import json
        from perception.candidate_ranking import RULES
        from perception.candidate_pairwise import PAIR_RULES
        from perception.vision_cache import sha256

        selection = json.loads(Path(path).read_text(encoding="utf-8"))
        rule = selection["rule"]
        if (selection["detector_sha256"] != sha256(self.detector_path) or selection["segmenter_sha256"] != self.segmenter_sha
                or rule not in (*RULES, *PAIR_RULES) or not selection["validation_only"]):
            raise ValueError("Ranking configuration does not match this validation-selected pipeline")
        if rule != "baseline" and not (selection["eligibility"].get(rule) and all(selection["eligibility"][rule].values())):
            raise ValueError("The requested rule failed its validation criteria")
        return selection

    def _region_proposals(self, image):
        small = resize_frame(image)
        out, = self.detector([rgb_tensor(small).to(self.device)])
        if self.structure_aware:
            # Merge competing structure names for the same ROI before the frozen model labels it.
            keep = nms(out["boxes"], out["scores"], .5)[:MAX_BOXES]
            out = {k: v[keep] for k,v in out.items()}
        boxes, scores = [], []
        scale = np.array([image.width/small.width, image.height/small.height]*2)
        for coords, score in zip(out["boxes"].cpu().numpy(), out["scores"].tolist()):
            if not np.isfinite(coords).all() or not np.isfinite(score):
                raise ValueError("Non-finite detector prediction")
            x0, y0, x1, y1 = coords*scale
            box = (max(0, int(np.floor(x0))), max(0, int(np.floor(y0))),
                   min(image.width, int(np.ceil(x1))), min(image.height, int(np.ceil(y1))))
            if box[2] > box[0] and box[3] > box[1]:
                boxes.append(box)
                scores.append(score)
        return boxes, scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--segmenter", type=Path, required=True)
    parser.add_argument("--combine-class-evidence", action="store_true", help="Combine full-frame and ROI class probabilities")
    parser.add_argument("--review-boxes", action="store_true", help="Also export up to three native boxes with the primary detection kept first")
    parser.add_argument("--candidate-ranking", type=Path, help="Rank the frozen review boxes using a validated selection.json")
    parser.add_argument("--proposal-selection", type=Path, help="Apply validated geometry/auxiliary proposals to the ranked boxes")
    parser.add_argument("--aux-detector", type=Path, help="Structure-aware Faster R-CNN checkpoint for a two-detector proposal policy")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.proposal_selection and not args.candidate_ranking:
        parser.error("--proposal-selection requires --candidate-ranking")
    if args.aux_detector and not args.proposal_selection:
        parser.error("--aux-detector requires --proposal-selection")
    pipeline = FullFrameOrgans(args.detector, args.segmenter, "cuda" if torch.cuda.is_available() else "cpu",
                               combine_class_evidence=args.combine_class_evidence or args.candidate_ranking is not None)
    with Image.open(args.image) as image:
        if args.candidate_ranking:
            selection = pipeline.load_ranking(args.candidate_ranking)
            if args.proposal_selection:
                import json
                from perception.proposal_geometry import METHODS, predict_proposals
                from perception.vision_cache import sha256

                config = json.loads(args.proposal_selection.read_text("utf-8"))
                method = config["method"]
                if (not config["validation_only"] or config["ranking_sha256"] != sha256(args.candidate_ranking)
                        or method not in METHODS
                        or (method != "ranked" and not (config["checks"].get(method) and all(config["checks"][method].values())))):
                    parser.error("Proposal policy does not match the selected ranking and validation criteria")
                auxiliary = None
                if METHODS[method][1] != "off":
                    if not args.aux_detector or sha256(args.aux_detector) != config["auxiliary_sha256"]:
                        parser.error("Provide the matching auxiliary checkpoint with --aux-detector")
                    auxiliary = FullFrameOrgans(args.aux_detector,args.segmenter,pipeline.device)
                predictions = predict_proposals(image,pipeline,selection,auxiliary,method)
            else:
                predictions = pipeline.predict_ranked(image, selection)
            boxes = [p["box"] for p in predictions]
        elif args.review_boxes:
            predictions, boxes = pipeline.predict_with_review_boxes(image)
        else:
            predictions = pipeline.predict(image)
    args.out.mkdir(parents=True, exist_ok=False)
    for i, prediction in enumerate(predictions):
        file = f"mask_{i+1}.png"
        Image.fromarray(prediction.pop("mask").astype(np.uint8)*255).save(args.out/file)
        prediction["mask"] = file
    write_json(args.out/"predictions.json", predictions)
    if args.review_boxes:
        write_json(args.out/"review_boxes.json", {"coordinate_system": "native xyxy, exclusive right/bottom",
                   "first": "automatic prediction", "boxes": boxes})
