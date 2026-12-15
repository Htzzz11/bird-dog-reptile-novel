"""Configuration for V2 experiments."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


BACKBONES = ("clip_b32", "clip_l14", "dinov2_small")
ADAPTATIONS = ("frozen", "partial")
BACKBONE_VARIANTS = {
    "clip_b32": "clip_b32_openai_quickgelu",
    "clip_l14": "clip_l14_openai_quickgelu",
    "dinov2_small": "dinov2_small_lvd142m",
}


@dataclass(frozen=True)
class V2Config:
    backbone: str = "clip_b32"
    adaptation: str = "frozen"
    seed: int = 4776
    batch_size: int = 64
    classifier_c: float = 1.0
    knn_k: int = 10
    covariance_floor: float = 1e-4
    epochs: int = 5
    learning_rate: float = 1e-5
    weight_decay: float = 1e-4
    unfreeze_blocks: int = 1
    num_workers: int = 0

    def __post_init__(self) -> None:
        if self.backbone not in BACKBONES:
            raise ValueError(f"backbone must be one of {BACKBONES}")
        if self.adaptation not in ADAPTATIONS:
            raise ValueError(f"adaptation must be one of {ADAPTATIONS}")
        if self.batch_size < 1 or self.knn_k < 1 or self.epochs < 1:
            raise ValueError("batch_size, knn_k, and epochs must be positive")
        if self.unfreeze_blocks < 1:
            raise ValueError("unfreeze_blocks must be positive")

    @classmethod
    def from_json(cls, path: Path | str) -> "V2Config":
        with open(path) as f:
            return cls(**json.load(f))

    def to_dict(self) -> dict:
        return asdict(self)
