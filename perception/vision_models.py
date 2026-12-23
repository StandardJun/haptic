"""Real vision candidates; importing baseline perception never imports these ML dependencies."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from perception.dsad_data import LABELS

MIT_REPO = "nvidia/mit-b0"
MIT_REVISION = "80983a413c30d36a39c20203974ae7807835e2b4"
SEGFORMER_VARIANTS = {
    "segformer_b0": (MIT_REPO, MIT_REVISION, (32, 64, 160, 256), (2, 2, 2, 2), 256),
    "segformer_b1": ("nvidia/mit-b1", "13ddceec4e8bdf401e7cd7acf5aebc526222518c",
                     (64, 128, 320, 512), (2, 2, 2, 2), 256),
    "segformer_b2": ("nvidia/mit-b2", "3bb39e8739149c3777d0325349b2a6c32c6413db",
                     (64, 128, 320, 512), (3, 4, 6, 3), 768),
}
CANDIDATES = ("resnet18", "segformer_b0", "mobilenetv4_unet", "deeplabv3_resnet50",
              "segformer_b1", "segformer_b2")
MOBILE_REPO = "timm/mobilenetv4_conv_medium.e500_r224_in1k"
MOBILE_REVISION = "02a09fbfb82b289e871ba8255f9da58c056fb13b"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def resolve_task(model, task="auto"):
    if model not in CANDIDATES:
        raise ValueError(f"Unknown model {model!r}; choose from {CANDIDATES}")
    if task == "auto":
        task = "classification" if model == "resnet18" else "joint"
    if task not in ("classification", "joint"):
        raise ValueError("task must be auto, classification or joint")
    if model == "resnet18" and task != "classification":
        raise ValueError("ResNet-18 is the classification-only baseline")
    return task


def classification_head(channels, dropout):
    return nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(1), nn.LayerNorm(channels),
                         nn.Dropout(dropout), nn.Linear(channels, len(LABELS)))


class MaskClassResidual(nn.Module):
    """Refine the RGB logits using the organ's predicted silhouette in the same input ROI."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(16*16 + len(LABELS), 96), nn.ReLU(), nn.Linear(96, len(LABELS)))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, logits, silhouette):
        features = torch.cat((silhouette.flatten(1), logits.softmax(1)), dim=1)
        return logits + self.layers(features)

    @staticmethod
    def silhouette(mask_logits):
        return F.adaptive_avg_pool2d(mask_logits.float().sigmoid(), (16, 16))


class UNetBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.convs = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_channels), nn.ReLU(inplace=True),
        )

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.convs(torch.cat((x, skip), dim=1))


class UNetDecoder(nn.Module):
    """Four skip connections, widths 256/128/64/32, binary target output."""

    def __init__(self, channels):
        super().__init__()
        blocks, current = [], channels[-1]
        for skip, width in zip(reversed(channels[:-1]), (256, 128, 64, 32)):
            blocks.append(UNetBlock(current, skip, width))
            current = width
        self.blocks = nn.ModuleList(blocks)
        self.output = nn.Conv2d(current, 1, 1)

    def forward(self, features):
        x = features[-1]
        for block, skip in zip(self.blocks, reversed(features[:-1])):
            x = block(x, skip)
        return self.output(x)


class VisionModel(nn.Module):
    """Normalized RGB BCHW -> class logits Bx4 and optional mask logits Bx1xHxW.

    All pretrained backbones use ImageNet-1k initialization. DSAD heads/decoders
    start randomly; no ADE20K/Cityscapes segmentation initialization is mixed in.
    """

    def __init__(self, name, *, task="auto", pretrained=False, dropout=0.2,
                 cache_dir="models/perception/pretrained", mask_class_residual=False):
        super().__init__()
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0,1)")
        self.name, self.task = name, resolve_task(name, task)
        if mask_class_residual and self.task != "joint":
            raise ValueError("A mask-refined classifier needs a segmentation decoder")
        self.mask_class_residual = None
        self.decoder = None
        cache_dir = str(Path(cache_dir).resolve())
        source = None
        if name in ("resnet18", "deeplabv3_resnet50"):
            from torchvision.models import ResNet18_Weights, ResNet50_Weights, resnet18, resnet50

            if name == "resnet18":
                backbone, weights = resnet18(weights=None), ResNet18_Weights.IMAGENET1K_V1
                channels = [512]
            else:
                from torchvision.models.segmentation.deeplabv3 import DeepLabHead

                # Output stride 16; the matching ASPP dilation rates are 6/12/18.
                backbone = resnet50(weights=None, replace_stride_with_dilation=[False, False, True])
                weights = ResNet50_Weights.IMAGENET1K_V2
                channels = [2048]
                if self.task == "joint":
                    self.decoder = DeepLabHead(2048, 1, atrous_rates=(6, 12, 18))
            if pretrained:
                state = weights.get_state_dict(model_dir=cache_dir, check_hash=True,
                                               weights_only=True, progress=True)
                backbone.load_state_dict(state, strict=True)
            self.encoder = nn.Sequential(*list(backbone.children())[:-2])
            source = {"weights": str(weights), "url": weights.url,
                      "hash_prefix": Path(weights.url).stem.split("-")[-1]}
        elif name in SEGFORMER_VARIANTS:
            from transformers import SegformerConfig, SegformerModel
            from transformers.models.segformer.modeling_segformer import SegformerDecodeHead

            repo, revision, widths, depths, decoder_width = SEGFORMER_VARIANTS[name]
            if pretrained:
                self.encoder, loading = SegformerModel.from_pretrained(
                    repo, revision=revision, cache_dir=cache_dir,
                    attn_implementation="eager", output_loading_info=True,
                    use_safetensors=False, weights_only=True,
                )
                # The ImageNet classifier is intentionally unused; encoder gaps are errors.
                unexpected = set(loading.get("unexpected_keys", [])) - {"classifier.weight", "classifier.bias"}
                if loading.get("missing_keys") or loading.get("mismatched_keys") or unexpected:
                    raise RuntimeError(f"Incomplete pretrained MiT encoder: {loading}")
            else:
                self.encoder = SegformerModel(SegformerConfig(
                    hidden_sizes=list(widths), depths=list(depths), attn_implementation="eager"))
            channels = list(self.encoder.config.hidden_sizes)
            if tuple(channels) != widths or tuple(self.encoder.config.depths) != depths:
                raise RuntimeError(f"Unexpected encoder architecture for {name}")
            if self.task == "joint":
                config = SegformerConfig(
                    num_labels=1, hidden_sizes=channels, decoder_hidden_size=decoder_width)
                self.decoder = SegformerDecodeHead(config)
            source = {"repo": repo, "revision": revision, "file": "pytorch_model.bin"}
        else:
            import timm

            model_id = (f"hf-hub:{MOBILE_REPO}@{MOBILE_REVISION}" if pretrained
                        else "mobilenetv4_conv_medium.e500_r224_in1k")
            self.encoder = timm.create_model(model_id, pretrained=pretrained,
                                            features_only=True, cache_dir=cache_dir)
            channels = self.encoder.feature_info.channels()
            if channels != [32, 48, 80, 160, 960]:
                raise RuntimeError(f"Unexpected MobileNetV4-Conv-M features: {channels}")
            if self.task == "joint":
                self.decoder = UNetDecoder(channels)
            source = {"repo": MOBILE_REPO, "revision": MOBILE_REVISION}
        self.classifier = classification_head(channels[-1], dropout)
        if mask_class_residual:
            self.mask_class_residual = MaskClassResidual()
        self.metadata = {"model": name, "task": self.task, "feature_channels": channels,
                         "labels": list(LABELS), "pretrained": pretrained,
                         "initialization_source": source, "decoder_pretrained": False,
                         "mean": IMAGENET_MEAN, "std": IMAGENET_STD,
                         "mask_threshold": 0.5}

    def forward(self, image):
        if image.ndim != 4 or image.shape[1] != 3 or min(image.shape[-2:]) < 32:
            raise ValueError("Expected RGB BCHW input at least 32x32")
        if self.name in ("resnet18", "deeplabv3_resnet50"):
            features = [self.encoder(image)]
        elif self.name in SEGFORMER_VARIANTS:
            features = self.encoder(image, output_hidden_states=True).hidden_states
        else:
            features = self.encoder(image)
        logits = self.classifier(features[-1])
        mask = None
        if self.decoder is not None:
            decoder_input = features[-1] if self.name == "deeplabv3_resnet50" else features
            mask = F.interpolate(self.decoder(decoder_input), size=image.shape[-2:],
                                 mode="bilinear", align_corners=False)
            if self.mask_class_residual is not None:
                logits = self.mask_class_residual(logits, self.mask_class_residual.silhouette(mask))
        return {"class_logits": logits, "mask_logits": mask}


def build_model(name, **kwargs):
    return VisionModel(name, **kwargs)
