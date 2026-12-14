"""Data access for V1/V3: prepared npz files, fold subsets, label remapping and torch datasets.

Reads ``train.npz`` / ``test.npz`` written by ``bdrn.prepare_data`` and ``splits/folds.json``
(docs/interface.md, sections 2-3). Nothing here is fitted to data.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bdrn.folds import load_folds

N_SUPERS = 3
N_SUBS = 87
ES_FRAC = 0.1  # share of each fold's train images held back for early stopping and temperature


@dataclass
class Prepared:
    images: np.ndarray  # uint8 (N, 64, 64, 3)
    image: np.ndarray  # str (N,)
    sup: np.ndarray | None = None
    sub: np.ndarray | None = None

    def take(self, names) -> "Prepared":
        pos = {n: i for i, n in enumerate(self.image.tolist())}
        idx = np.array([pos[n] for n in names], dtype=np.int64)
        return Prepared(
            self.images[idx],
            self.image[idx],
            None if self.sup is None else self.sup[idx],
            None if self.sub is None else self.sub[idx],
        )


def load_prepared(data_dir: Path | str, split: str) -> Prepared:
    with np.load(Path(data_dir) / f"{split}.npz") as z:
        if split == "train":
            return Prepared(z["images"], z["image"].astype(str), z["super"].astype(np.int64), z["sub"].astype(np.int64))
        return Prepared(z["images"], z["image"].astype(str))


def sub_to_super(train: Prepared) -> np.ndarray:
    """(87,) parent superclass of every subclass, from the training labels."""
    out = np.full(N_SUBS, -1, dtype=np.int64)
    out[train.sub] = train.sup
    assert (out >= 0).all(), "every subclass must appear in train.npz"
    return out


@dataclass
class FoldData:
    name: str  # "fold0" ... "fold5" or "full"
    known_supers: list[int]
    known_subs: list[int]
    fit: Prepared  # images the weights are trained on
    es: Prepared  # held-back seen images: early stopping and temperature fitting
    evals: dict[str, Prepared]  # split name ("val" / "test") -> images to predict


def es_split(sub: np.ndarray, rng: np.random.Generator, frac: float = ES_FRAC) -> tuple[np.ndarray, np.ndarray]:
    """Stratified (by subclass) split of row indices into (fit, early-stopping)."""
    fit, es = [], []
    for s in np.unique(sub):
        idx = rng.permutation(np.flatnonzero(sub == s))
        n_es = int(round(frac * len(idx))) if len(idx) >= 5 else 0
        es += idx[:n_es].tolist()
        fit += idx[n_es:].tolist()
    return np.sort(np.array(fit, dtype=np.int64)), np.sort(np.array(es, dtype=np.int64))


def fold_data(train: Prepared, test: Prepared | None, fold, seed: int, folds_path=None) -> FoldData:
    """``fold`` is an int 0-5 or ``"full"``. Fold runs predict the fold's val; full predicts test."""
    folds = load_folds(folds_path)
    entry = folds["full"] if fold == "full" else folds["folds"][int(fold)]
    tr = train.take(entry["train"])
    fit_idx, es_idx = es_split(tr.sub, np.random.default_rng([seed, 991]))
    sel = lambda p, i: Prepared(p.images[i], p.image[i], p.sup[i], p.sub[i])  # noqa: E731
    if fold == "full":
        evals = {} if test is None else {"test": test}
        name = "full"
    else:
        evals = {"val": train.take(entry["val"])}
        name = f"fold{int(fold)}"
    return FoldData(name, list(entry["known_supers"]), list(entry["known_subs"]), sel(tr, fit_idx), sel(tr, es_idx), evals)


class LabelMap:
    """Contiguous model indices <-> official indices for a fold's known classes."""

    def __init__(self, known_supers, known_subs):
        self.supers = np.array(sorted(known_supers), dtype=np.int64)
        self.subs = np.array(sorted(known_subs), dtype=np.int64)
        self._sup = {c: i for i, c in enumerate(self.supers.tolist())}
        self._sub = {c: i for i, c in enumerate(self.subs.tolist())}

    def encode(self, sup: np.ndarray, sub: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (np.array([self._sup[int(s)] for s in sup], dtype=np.int64),
                np.array([self._sub[int(s)] for s in sub], dtype=np.int64))

    def widen(self, x: np.ndarray, level: str) -> np.ndarray:
        """(..., n_known) -> (..., 3 or 87) with zeros in unknown columns."""
        cols, width = (self.supers, N_SUPERS) if level == "super" else (self.subs, N_SUBS)
        out = np.zeros(x.shape[:-1] + (width,), dtype=np.float32)
        out[..., cols] = x
        return out


# ---------------------------------------------------------------- torch side

def make_dataset(p: Prepared, labels: tuple[np.ndarray, np.ndarray] | None, transform):
    import torch
    from torch.utils.data import Dataset

    images = torch.from_numpy(np.ascontiguousarray(p.images)).permute(0, 3, 1, 2)  # uint8 NCHW

    class _DS(Dataset):
        def __len__(self):
            return len(images)

        def __getitem__(self, i):
            x = transform(images[i])
            if labels is None:
                return x
            return x, int(labels[0][i]), int(labels[1][i])

    return _DS()


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def make_transforms(img_size: int, augment: str):
    """``augment``: "none", "basic" (crop+flip) or "strong" (basic + colour jitter, RandAugment, erasing)."""
    import torch
    from torchvision.transforms import v2 as T

    tail = [T.ToDtype(torch.float32, scale=True), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    resize = [] if img_size == 64 else [T.Resize(img_size, antialias=True)]
    eval_tf = T.Compose(resize + tail)
    if augment == "none":
        return eval_tf, eval_tf
    aug = [T.RandomResizedCrop(64, scale=(0.6, 1.0), antialias=True), T.RandomHorizontalFlip()]
    if augment == "strong":
        aug += [T.RandAugment(num_ops=2, magnitude=9), T.ColorJitter(0.3, 0.3, 0.3, 0.05)]
    elif augment != "basic":
        raise ValueError(f"unknown augment {augment!r}")
    erase = [T.RandomErasing(p=0.25)] if augment == "strong" else []
    return T.Compose(aug + resize + tail + erase), eval_tf
