"""Construct the cached CLIP prompt bank."""

from __future__ import annotations

import numpy as np
import torch

from bdrn.v4_open_vocabulary.cache import TextBank
from bdrn.v4_open_vocabulary.config import V4Config
from bdrn.v4_open_vocabulary.prompts import SUPER_NAMES, prompt_groups


def build_text_bank(bundle, config: V4Config, vocabulary: dict, super_names, sub_names,
                    device: torch.device) -> TextBank:
    templates = config.prompt_templates

    def encode(labels) -> np.ndarray:
        groups = prompt_groups(labels, templates, config.alias_limit)
        return bundle.encode_prompt_groups(groups, device, config.text_batch_size)

    novel_sub_names = tuple(
        np.asarray(vocabulary["novel_subclass"][name], dtype=str) for name in SUPER_NAMES
    )
    return TextBank(
        super_names=np.asarray(super_names[:3], dtype=str),
        sub_names=np.asarray(sub_names[:87], dtype=str),
        novel_super_names=np.asarray(vocabulary["novel_superclass"], dtype=str),
        novel_sub_names=novel_sub_names,
        super_features=encode(super_names[:3]),
        sub_features=encode(sub_names[:87]),
        novel_super_features=encode(vocabulary["novel_superclass"]),
        novel_sub_features=tuple(encode(names) for names in novel_sub_names),
    )
