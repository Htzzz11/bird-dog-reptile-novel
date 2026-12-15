"""Load the prepared data by fold and split (docs/interface.md, sections 1-3).

    from bdrn.shared.data import load_split, fold_info, sub_to_super, targets

    tr = load_split(0, "train")          # images uint8 (N,64,64,3), image, super, sub
    va = load_split(0, "val")
    info = fold_info(0)                  # known/held-out classes of fold 0
    y_super, y_sub, y_leaf = targets(info, va.super, va.sub)
    te = load_split("full", "test")      # super/sub are None

Data dir: ``$BDRN_DATA`` if set, else ``<repo>/data/prepared``. Folds: ``$BDRN_FOLDS`` if set, else
``<repo>/splits/folds.json``.
Arrays are loaded once per process and cached.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from bdrn.folds import load_folds, sort_names

N_SUPER = 3  # known superclasses; official index 3 = novel superclass
N_SUB = 87  # known subclasses; official index 87 = novel subclass
NOVEL_SUPER = 3
NOVEL_SUB = 87
N_LEAF = 91  # 0-86 known subclass, 87+k novel subclass of superclass k, 90 novel superclass
NOVEL_SUPER_LEAF = 90
FOLDS = (0, 1, 2, 3, 4, 5)
SPLITS = ("train", "val", "test")


def repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    return Path.cwd()


def data_dir() -> Path:
    env = os.environ.get("BDRN_DATA")
    return Path(env) if env else repo_root() / "data" / "prepared"


# ---------------------------------------------------------------- raw arrays (cached)


@lru_cache(maxsize=None)
def _labels(path: str) -> dict[str, np.ndarray]:
    """Everything in the npz except ``images`` (cheap: npz members decompress lazily)."""
    with np.load(path) as z:
        return {k: z[k] for k in z.files if k != "images"}


@lru_cache(maxsize=None)
def _images(path: str) -> np.ndarray:
    with np.load(path) as z:
        return z["images"]


def _npz(name: str) -> str:
    p = data_dir() / f"{name}.npz"
    if not p.is_file():
        raise FileNotFoundError(f"{p} not found; run `uv run python -m bdrn.prepare_data` or set BDRN_DATA")
    return str(p)


def all_images(name: str) -> tuple[np.ndarray, np.ndarray]:
    """(image names, images (N, 64, 64, 3) uint8) of the whole ``train`` or ``test`` file, in file order."""
    if name not in ("train", "test"):
        raise ValueError(f"name must be 'train' or 'test', got {name!r}")
    path = _npz(name)
    return _labels(path)["image"], _images(path)


def clear_cache() -> None:
    _labels.cache_clear()
    _images.cache_clear()
    _folds.cache_clear()


# ---------------------------------------------------------------- hierarchy


def class_names() -> tuple[np.ndarray, np.ndarray]:
    """(super_names (4,), sub_names (88,)), indexed by official class index."""
    lab = _labels(_npz("train"))
    return lab["super_names"], lab["sub_names"]


def sub_to_super() -> np.ndarray:
    """(87,) int64: parent superclass of every known subclass, from the training labels."""
    lab = _labels(_npz("train"))
    out = np.full(N_SUB, -1, dtype=np.int64)
    out[lab["sub"]] = lab["super"]
    if (out < 0).any():
        raise ValueError(f"subclasses without training images: {np.flatnonzero(out < 0).tolist()}")
    return out


# ---------------------------------------------------------------- folds


@dataclass(frozen=True)
class FoldInfo:
    fold: int | str
    held_out_super: int | None
    held_out_subs: tuple[int, ...]
    known_supers: tuple[int, ...]
    known_subs: tuple[int, ...]
    train: tuple[str, ...]
    val: tuple[str, ...]

    @property
    def super_mask(self) -> np.ndarray:
        """(3,) bool, True for superclasses the fold trains on."""
        m = np.zeros(N_SUPER, dtype=bool)
        m[list(self.known_supers)] = True
        return m

    @property
    def sub_mask(self) -> np.ndarray:
        """(87,) bool, True for subclasses the fold trains on."""
        m = np.zeros(N_SUB, dtype=bool)
        m[list(self.known_subs)] = True
        return m


@lru_cache(maxsize=None)
def _folds(path: str | None) -> dict:
    return load_folds(path)


def fold_info(fold: int | str, folds_path: Path | str | None = None) -> FoldInfo:
    """Folds file: ``folds_path``, else ``$BDRN_FOLDS``, else ``<repo>/splits/folds.json``."""
    folds_path = folds_path or os.environ.get("BDRN_FOLDS")
    obj = _folds(str(folds_path) if folds_path else None)
    if fold == "full":
        e = obj["full"]
    elif fold in FOLDS:
        e = obj["folds"][fold]
        assert e["fold"] == fold
    else:
        raise ValueError(f"fold must be 0-5 or 'full', got {fold!r}")
    return FoldInfo(
        fold=e["fold"],
        held_out_super=e["held_out_super"],
        held_out_subs=tuple(e["held_out_subs"]),
        known_supers=tuple(e["known_supers"]),
        known_subs=tuple(e["known_subs"]),
        train=tuple(e["train"]),
        val=tuple(e["val"]),
    )


# ---------------------------------------------------------------- splits


@dataclass
class Split:
    fold: int | str
    split: str
    image: np.ndarray  # (N,) str
    images: np.ndarray | None  # (N, 64, 64, 3) uint8, None if with_images=False
    super: np.ndarray | None  # (N,) int64 official labels (None for test)
    sub: np.ndarray | None

    def __len__(self) -> int:
        return len(self.image)


def split_names(fold: int | str, split: str, folds_path: Path | str | None = None) -> np.ndarray:
    """Image names of a split in the order every output file must use."""
    if split == "test":
        if fold != "full":
            raise ValueError("test outputs come from the 'full' model (interface.md 6.4): use fold='full'")
        return _labels(_npz("test"))["image"]
    if split not in ("train", "val"):
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    info = fold_info(fold, folds_path)
    return np.array(getattr(info, split), dtype=str)


def load_split(
    fold: int | str, split: str, with_images: bool = True, folds_path: Path | str | None = None
) -> Split:
    names = split_names(fold, split, folds_path)
    if split == "test":
        imgs = _images(_npz("test")) if with_images else None
        return Split(fold, split, names, imgs, None, None)

    path = _npz("train")
    lab = _labels(path)
    row = {n: i for i, n in enumerate(lab["image"].tolist())}
    missing = [n for n in names if n not in row]
    if missing:
        raise KeyError(f"{len(missing)} fold images not in train.npz, e.g. {missing[:3]}")
    idx = np.fromiter((row[n] for n in names), dtype=np.int64, count=len(names))
    imgs = _images(path)[idx] if with_images else None
    return Split(fold, split, names, imgs, lab["super"][idx], lab["sub"][idx])


# ---------------------------------------------------------------- evaluation targets


def targets(info: FoldInfo, sup: np.ndarray, sub: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map true training labels to what a fold model should predict.

    Returns (y_super, y_sub, y_leaf):

    - y_super: the superclass, or 3 if it is the fold's held-out superclass;
    - y_sub: the subclass, or 87 if the subclass or its superclass is held out;
    - y_leaf: the subclass (0-86) if known, 87+k if a held-out subclass of known superclass k,
      90 if the held-out superclass.
    """
    sup, sub = np.asarray(sup, dtype=np.int64), np.asarray(sub, dtype=np.int64)
    nov_super = np.zeros(len(sup), dtype=bool) if info.held_out_super is None else sup == info.held_out_super
    nov_sub = np.isin(sub, info.held_out_subs) & ~nov_super
    y_super = np.where(nov_super, NOVEL_SUPER, sup)
    y_sub = np.where(nov_super | nov_sub, NOVEL_SUB, sub)
    y_leaf = np.where(nov_super, NOVEL_SUPER_LEAF, np.where(nov_sub, N_SUB + sup, sub))
    return y_super, y_sub, y_leaf


__all__ = [
    "N_SUPER", "N_SUB", "NOVEL_SUPER", "NOVEL_SUB", "N_LEAF", "NOVEL_SUPER_LEAF", "FOLDS", "SPLITS",
    "repo_root", "data_dir", "all_images", "clear_cache", "class_names", "sub_to_super",
    "FoldInfo", "fold_info", "Split", "split_names", "load_split", "targets", "load_folds", "sort_names",
]
