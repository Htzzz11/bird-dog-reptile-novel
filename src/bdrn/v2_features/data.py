"""Prepared-data and fold access for V2."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from bdrn.folds import load_folds


@dataclass(frozen=True)
class PreparedData:
    images: np.ndarray
    names: np.ndarray
    super_labels: np.ndarray | None
    sub_labels: np.ndarray | None
    super_names: np.ndarray
    sub_names: np.ndarray

    def rows(self, names: list[str]) -> np.ndarray:
        index = {str(name): i for i, name in enumerate(self.names)}
        missing = [name for name in names if name not in index]
        if missing:
            raise ValueError(f"{len(missing)} images are missing, including {missing[:3]}")
        return np.asarray([index[name] for name in names], dtype=np.int64)


def load_prepared(path: Path | str, require_labels: bool) -> PreparedData:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"prepared data not found: {path}")
    with np.load(path) as z:
        required = {"images", "image", "super_names", "sub_names"}
        if require_labels:
            required |= {"super", "sub"}
        missing = required - set(z.files)
        if missing:
            raise ValueError(f"{path.name} is missing arrays: {sorted(missing)}")
        images = z["images"]
        names = z["image"].astype(str)
        super_labels = z["super"].astype(np.int64) if "super" in z.files else None
        sub_labels = z["sub"].astype(np.int64) if "sub" in z.files else None
        super_names = z["super_names"].astype(str)
        sub_names = z["sub_names"].astype(str)
    if images.dtype != np.uint8 or images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError(f"{path.name} images must be uint8 NHWC RGB")
    if len(images) != len(names):
        raise ValueError(f"{path.name} image and name counts differ")
    return PreparedData(images, names, super_labels, sub_labels, super_names, sub_names)


def get_fold(folds_path: Path | str, fold: int | str) -> dict:
    folds = load_folds(folds_path)
    if fold == "full":
        return folds["full"]
    fold_id = int(fold)
    if not 0 <= fold_id < len(folds["folds"]):
        raise ValueError("fold must be 0 through 5, or full")
    return folds["folds"][fold_id]


class ImageRows(Dataset):
    def __init__(
        self,
        images: np.ndarray,
        rows: np.ndarray,
        transform: Callable,
        super_labels: np.ndarray | None = None,
        sub_labels: np.ndarray | None = None,
    ) -> None:
        self.images = images
        self.rows = np.asarray(rows, dtype=np.int64)
        self.transform = transform
        self.super_labels = super_labels
        self.sub_labels = sub_labels

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, item: int):
        row = int(self.rows[item])
        image = self.transform(Image.fromarray(self.images[row], mode="RGB"))
        if self.super_labels is None or self.sub_labels is None:
            return image, row
        return image, row, int(self.super_labels[row]), int(self.sub_labels[row])


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
