"""Localize designated organs from full-frame RGB using structure-specific mask predictions."""

from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import nms

from perception.dsad_data import LABELS, SOURCE_ORGANS, target_bbox, target_label
from perception.vision_models import IMAGENET_MEAN, IMAGENET_STD, build_model

SIZE = (384, 320)  # width, height
FORMAT = "full-frame-structure-masks-v1"
BACKBONES = ("segformer_b0", "mobilenetv4_unet", "deeplabv3_resnet50")


class DenseLocator(nn.Module):
    def __init__(self, backbone, initial=None):
        super().__init__()
        if backbone not in BACKBONES:
            raise ValueError(f"Unsupported dense locator {backbone}")
        base = build_model(backbone, task="joint")
        if initial is not None:
            state = torch.load(Path(initial), map_location="cpu", weights_only=True)
            cfg = state["config"]
            if cfg["model"] != backbone or cfg["smoke"] or state["model_metadata"]["task"] != "joint":
                raise ValueError("Expected matching DSAD joint training checkpoint")
            base.load_state_dict(state["model_state"], strict=True)
        self.backbone_name = backbone
        self.encoder, self.decoder, self.classifier = base.encoder, base.decoder, base.classifier
        if backbone == "deeplabv3_resnet50":
            head_name = str(len(self.decoder)-1)
        else:
            head_name = "classifier" if backbone == "segformer_b0" else "output"
        old = getattr(self.decoder, head_name)
        head = nn.Conv2d(old.in_channels, len(SOURCE_ORGANS), 1)
        old_class = self.classifier[-1]
        new_class = nn.Linear(old_class.in_features, len(SOURCE_ORGANS))
        ids = [LABELS.index(target_label(k)) for k in SOURCE_ORGANS]
        with torch.no_grad():
            head.weight.copy_(old.weight.expand_as(head.weight))
            head.bias.copy_(old.bias.expand_as(head.bias))
            new_class.weight.copy_(old_class.weight[ids])
            counts = torch.tensor([ids.count(i) for i in ids])
            new_class.bias.copy_(old_class.bias[ids] - counts.log())
        setattr(self.decoder, head_name, head)
        self.classifier[-1] = new_class
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN)[None,:,None,None])
        self.register_buffer("std", torch.tensor(IMAGENET_STD)[None,:,None,None])

    def forward(self, images):
        x = (images - self.mean) / self.std
        if self.backbone_name == "deeplabv3_resnet50":
            features = self.encoder(x)
            return self.classifier(features), self.decoder(features)
        if self.backbone_name == "segformer_b0":
            features = self.encoder(x, output_hidden_states=True).hidden_states
        else:
            features = self.encoder(x)
        return self.classifier(features[-1]), self.decoder(features)

    @torch.inference_mode()
    def probability_maps(self, image, device):
        pixels = np.array(image.convert("RGB").resize(SIZE, Image.Resampling.BILINEAR))
        x = torch.from_numpy(pixels).permute(2,0,1)[None].to(device).float().div_(255)
        classes, masks = self(x)
        if not torch.isfinite(classes).all() or not torch.isfinite(masks).all():
            raise ValueError("Non-finite dense locator output")
        posterior = classes.softmax(1)[0].cpu().numpy()
        masks = F.interpolate(masks, size=(SIZE[1], SIZE[0]), mode="bilinear", align_corners=False)
        return masks[0].sigmoid().cpu().numpy(), posterior

    def proposals(self, image, device, *, threshold, max_boxes, with_evidence=False, grouping="union"):
        probabilities, posterior = self.probability_maps(image, device)
        return mask_proposals(probabilities, posterior, image.size, threshold, max_boxes,
                              with_evidence=with_evidence, grouping=grouping)


def component_masks(components, keep, grouping):
    ids = np.flatnonzero(keep)
    if len(ids) and (grouping != "split" or len(ids) == 1):
        yield keep[components]
    if grouping != "union" and len(ids) > 1:
        for i in ids:
            yield components == i


def review_boxes(union, hybrid, limit):
    """Keep the automatic target first, followed by distinct ranked alternatives."""
    if not union:
        return []
    ordered = union[:1] + hybrid + union[1:]
    # Suppress in priority order even when an individual fragment scored above the union.
    priority = torch.arange(len(ordered), 0, -1, dtype=torch.float32)
    indices = nms(torch.tensor(ordered, dtype=torch.float32), priority, .5)[:limit]
    return [ordered[i] for i in indices.tolist()]


def mask_proposals(probabilities, posterior, native_size, threshold, max_boxes, *, with_evidence=False, grouping="union"):
    """Group retained fragments per structure before scoring and global nonmaximum suppression."""
    if grouping not in ("union", "split", "hybrid"):
        raise ValueError(f"Unknown component grouping: {grouping}")
    h, w = probabilities.shape[-2:]
    scale = np.array([native_size[0]/w, native_size[1]/h]*2)
    boxes, scores, evidence = [], [], []
    for probs, prior in zip(probabilities, posterior):
        if prior < threshold**2:
            continue
        components, count = ndimage.label(probs >= .5)
        if not count:
            continue
        areas = np.bincount(components.ravel(), minlength=count+1)
        areas[0] = 0
        keep = areas >= max(4, .02*areas.max())
        for foreground in component_masks(components, keep, grouping):
            box = target_bbox(foreground)
            score = float(np.sqrt(prior * probs[foreground].mean()))
            if score < threshold:
                continue
            x0,y0,x1,y1 = np.array(box)*scale
            boxes.append((int(np.floor(x0)), int(np.floor(y0)), min(native_size[0], int(np.ceil(x1))),
                          min(native_size[1], int(np.ceil(y1)))))
            scores.append(score)
            if with_evidence:
                # Several structures can be visible. Condition the frame posterior on support in this proposal.
                weights = posterior * probabilities[:,foreground].mean(axis=1)
                organ = np.zeros(len(LABELS), dtype=np.float64)
                for structure, weight in zip(SOURCE_ORGANS, weights, strict=True):
                    organ[LABELS.index(target_label(structure))] += weight
                evidence.append((organ/organ.sum()).tolist())
    if not boxes:
        return ([], [], []) if with_evidence else ([], [])
    indices = nms(torch.tensor(boxes, dtype=torch.float32), torch.tensor(scores), .5)[:max_boxes].tolist()
    selected = [boxes[i] for i in indices], [scores[i] for i in indices]
    return (*selected, [evidence[i] for i in indices]) if with_evidence else selected
