"""Configuration for V4 open-vocabulary experiments."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


BACKBONES = ("clip_b32", "clip_l14")
BACKBONE_VARIANTS = {
    "clip_b32": "clip_b32_openai_quickgelu",
    "clip_l14": "clip_l14_openai_quickgelu",
}


@dataclass(frozen=True)
class V4Config:
    model: str
    backbone: str = "clip_b32"
    vocabulary: str = "configs/v4_open_vocabulary/vocabulary.json"
    prompt_templates: tuple[str, ...] = ("a photo of a {}.",)
    seed: int = 4776
    batch_size: int = 64
    text_batch_size: int = 256
    alias_limit: int = 3
    num_workers: int = 0
    logit_scale: float | None = None

    def __post_init__(self) -> None:
        if self.backbone not in BACKBONES:
            raise ValueError(f"backbone must be one of {BACKBONES}")
        if not self.model.startswith("v4_"):
            raise ValueError("model must start with 'v4_'")
        if not self.prompt_templates:
            raise ValueError("at least one prompt template is required")
        if any(template.count("{}") != 1 for template in self.prompt_templates):
            raise ValueError("each prompt template must contain exactly one '{}' placeholder")
        if min(self.batch_size, self.text_batch_size, self.alias_limit) < 1:
            raise ValueError("batch sizes and alias_limit must be positive")
        if self.logit_scale is not None and self.logit_scale <= 0:
            raise ValueError("logit_scale must be positive")

    @classmethod
    def from_json(cls, path: Path | str) -> "V4Config":
        with open(path) as stream:
            values = json.load(stream)
        values["prompt_templates"] = tuple(values["prompt_templates"])
        return cls(**values)

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def backbone_variant(self) -> str:
        return BACKBONE_VARIANTS[self.backbone]
