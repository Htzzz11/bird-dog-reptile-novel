"""Feature extraction and caching."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from bdrn.v2_features.backbones import BackboneBundle
from bdrn.v2_features.data import ImageRows


def extract_features(
    bundle: BackboneBundle,
    images: np.ndarray,
    rows: np.ndarray,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> np.ndarray:
    dataset = ImageRows(images, rows, bundle.val_transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    output = np.empty((len(rows), bundle.feature_dim), dtype=np.float32)
    bundle.model.eval()
    offset = 0
    with torch.inference_mode():
        for batch, _ in loader:
            features = bundle.encode(batch.to(device, non_blocking=True)).cpu().numpy()
            output[offset : offset + len(features)] = features
            offset += len(features)
    return output


def load_cache(path: Path, expected_names: np.ndarray) -> np.ndarray | None:
    if not path.is_file():
        return None
    with np.load(path) as z:
        if z["image"].astype(str).tolist() != expected_names.astype(str).tolist():
            return None
        return z["features"].astype(np.float32)


def save_cache(path: Path, names: np.ndarray, features: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, image=names.astype(str), features=features.astype(np.float32))
