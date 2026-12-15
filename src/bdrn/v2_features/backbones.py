"""CLIP and DINOv2 image backbones."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class BackboneBundle:
    name: str
    model: nn.Module
    train_transform: object
    val_transform: object
    feature_dim: int

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        if self.name.startswith("clip_"):
            features = self.model.encode_image(images)
        else:
            features = self.model(images)
        if features.ndim > 2:
            features = features.mean(dim=tuple(range(1, features.ndim - 1)))
        return F.normalize(features.float(), dim=1)


def load_backbone(name: str, device: torch.device) -> BackboneBundle:
    if name in {"clip_b32", "clip_l14"}:
        import open_clip

        model_name = {
            "clip_b32": "ViT-B-32-quickgelu",
            "clip_l14": "ViT-L-14-quickgelu",
        }[name]
        model, train_transform, val_transform = open_clip.create_model_and_transforms(
            model_name,
            pretrained="openai",
            device=device,
        )
        feature_dim = int(model.visual.output_dim)
    elif name == "dinov2_small":
        import timm
        from timm.data import create_transform, resolve_model_data_config

        model = timm.create_model(
            "vit_small_patch14_dinov2.lvd142m",
            pretrained=True,
            num_classes=0,
        ).to(device)
        data_config = resolve_model_data_config(model)
        val_transform = create_transform(**data_config, is_training=False)
        train_transform = create_transform(**data_config, is_training=True)
        feature_dim = int(model.num_features)
    else:
        raise ValueError(f"unknown backbone: {name}")
    return BackboneBundle(name, model, train_transform, val_transform, feature_dim)


def configure_partial_finetuning(bundle: BackboneBundle, blocks: int) -> list[nn.Parameter]:
    for parameter in bundle.model.parameters():
        parameter.requires_grad = False

    if bundle.name.startswith("clip_"):
        sequence = bundle.model.visual.transformer.resblocks
        tail_prefixes = ("visual.ln_post.", "visual.proj")
    else:
        sequence = bundle.model.blocks
        tail_prefixes = ("norm.", "fc_norm.")

    for block in list(sequence)[-blocks:]:
        for parameter in block.parameters():
            parameter.requires_grad = True
    for name, parameter in bundle.model.named_parameters():
        if name.startswith(tail_prefixes):
            parameter.requires_grad = True
    return [parameter for parameter in bundle.model.parameters() if parameter.requires_grad]
