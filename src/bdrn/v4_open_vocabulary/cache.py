"""Validated caches for V4 image and text features."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class TextBank:
    super_names: np.ndarray
    sub_names: np.ndarray
    novel_super_names: np.ndarray
    novel_sub_names: tuple[np.ndarray, np.ndarray, np.ndarray]
    super_features: np.ndarray
    sub_features: np.ndarray
    novel_super_features: np.ndarray
    novel_sub_features: tuple[np.ndarray, np.ndarray, np.ndarray]


def text_signature(config: dict, vocabulary: dict) -> str:
    payload = json.dumps({"config": config, "vocabulary": vocabulary}, sort_keys=True,
                         separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def save_text_bank(path: Path, signature: str, bank: TextBank) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        signature=np.asarray(signature),
        super_names=bank.super_names.astype(str),
        sub_names=bank.sub_names.astype(str),
        novel_super_names=bank.novel_super_names.astype(str),
        novel_sub_names_0=bank.novel_sub_names[0].astype(str),
        novel_sub_names_1=bank.novel_sub_names[1].astype(str),
        novel_sub_names_2=bank.novel_sub_names[2].astype(str),
        super_features=bank.super_features.astype(np.float32),
        sub_features=bank.sub_features.astype(np.float32),
        novel_super_features=bank.novel_super_features.astype(np.float32),
        novel_sub_features_0=bank.novel_sub_features[0].astype(np.float32),
        novel_sub_features_1=bank.novel_sub_features[1].astype(np.float32),
        novel_sub_features_2=bank.novel_sub_features[2].astype(np.float32),
    )


def load_text_bank(path: Path, expected_signature: str) -> TextBank | None:
    if not path.is_file():
        return None
    with np.load(path) as saved:
        if str(saved["signature"].item()) != expected_signature:
            return None
        return TextBank(
            super_names=saved["super_names"].astype(str),
            sub_names=saved["sub_names"].astype(str),
            novel_super_names=saved["novel_super_names"].astype(str),
            novel_sub_names=tuple(saved[f"novel_sub_names_{i}"].astype(str) for i in range(3)),
            super_features=saved["super_features"].astype(np.float32),
            sub_features=saved["sub_features"].astype(np.float32),
            novel_super_features=saved["novel_super_features"].astype(np.float32),
            novel_sub_features=tuple(saved[f"novel_sub_features_{i}"].astype(np.float32)
                                     for i in range(3)),
        )


def save_image_cache(path: Path, names: np.ndarray, features: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, image=names.astype(str), features=features.astype(np.float32))


def load_image_cache(path: Path, expected_names: np.ndarray) -> np.ndarray | None:
    if not path.is_file():
        return None
    with np.load(path) as saved:
        if not np.array_equal(saved["image"].astype(str), expected_names.astype(str)):
            return None
        features = saved["features"].astype(np.float32)
    if features.ndim != 2 or len(features) != len(expected_names) or not np.isfinite(features).all():
        return None
    return features
