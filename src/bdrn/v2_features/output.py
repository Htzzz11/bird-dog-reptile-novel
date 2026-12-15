"""Validation and writing of standard V2 outputs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def validate_output(arrays: dict[str, np.ndarray]) -> None:
    required = {"image", "p_super", "p_sub"}
    missing = required - set(arrays)
    if missing:
        raise ValueError(f"output is missing arrays: {sorted(missing)}")
    n = len(arrays["image"])
    if arrays["p_super"].shape != (n, 3) or arrays["p_sub"].shape != (n, 87):
        raise ValueError("p_super must be N x 3 and p_sub must be N x 87")
    for key in ("p_super", "p_sub"):
        values = arrays[key]
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"{key} contains invalid probabilities")
        if not np.allclose(values.sum(1), 1.0, atol=1e-5):
            raise ValueError(f"{key} rows must sum to one")
    super_scores = [key for key in arrays if key.startswith("nov_super__")]
    sub_scores = [key for key in arrays if key.startswith("nov_sub__")]
    if not super_scores or not sub_scores:
        raise ValueError("at least one superclass and subclass novelty score is required")
    for key in super_scores:
        if arrays[key].shape != (n,):
            raise ValueError(f"{key} must have shape N")
    for key in sub_scores:
        if arrays[key].shape != (n, 3):
            raise ValueError(f"{key} must have shape N x 3")


def write_output(path: Path, arrays: dict[str, np.ndarray]) -> None:
    normalized = {
        key: value.astype(str) if key == "image" else value.astype(np.float32)
        for key, value in arrays.items()
    }
    validate_output(normalized)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **normalized)


def write_meta(path: Path, metadata: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
