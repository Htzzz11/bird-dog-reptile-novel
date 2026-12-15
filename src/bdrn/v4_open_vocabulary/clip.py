"""OpenAI CLIP image and prompt encoders."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class ClipBundle:
    name: str
    model: torch.nn.Module
    val_transform: object
    tokenizer: object
    feature_dim: int

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.model.encode_image(images).float(), dim=1)

    @property
    def learned_logit_scale(self) -> float:
        value = float(self.model.logit_scale.detach().float().exp().cpu())
        return min(value, 100.0)

    def encode_prompt_groups(
        self,
        groups: list[tuple[str, ...]],
        device: torch.device,
        batch_size: int,
    ) -> np.ndarray:
        flat = [prompt for group in groups for prompt in group]
        counts = [len(group) for group in groups]
        output = []
        self.model.eval()
        with torch.inference_mode():
            for start in range(0, len(flat), batch_size):
                tokens = self.tokenizer(flat[start:start + batch_size]).to(device)
                encoded = F.normalize(self.model.encode_text(tokens).float(), dim=1)
                output.append(encoded.cpu())
        encoded = torch.cat(output).numpy().astype(np.float32)
        groups_out, offset = [], 0
        for count in counts:
            mean = encoded[offset:offset + count].mean(axis=0)
            norm = np.linalg.norm(mean)
            if not np.isfinite(norm) or norm <= 0:
                raise ValueError("CLIP produced an invalid prompt embedding")
            groups_out.append(mean / norm)
            offset += count
        return np.asarray(groups_out, dtype=np.float32)


def load_clip(name: str, device: torch.device) -> ClipBundle:
    import open_clip

    model_name = {
        "clip_b32": "ViT-B-32-quickgelu",
        "clip_l14": "ViT-L-14-quickgelu",
    }.get(name)
    if model_name is None:
        raise ValueError(f"unknown CLIP backbone: {name}")
    model, _, val_transform = open_clip.create_model_and_transforms(
        model_name,
        pretrained="openai",
        device=device,
    )
    tokenizer = open_clip.get_tokenizer(model_name)
    return ClipBundle(name, model, val_transform, tokenizer, int(model.visual.output_dim))
