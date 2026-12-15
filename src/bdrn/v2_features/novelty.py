"""Mahalanobis and k-nearest-neighbor novelty scores."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.neighbors import NearestNeighbors


def _squared_distances(features: np.ndarray, means: np.ndarray, precision: np.ndarray) -> np.ndarray:
    delta = features[:, None, :] - means[None, :, :]
    return np.einsum("ncd,df,ncf->nc", delta, precision, delta, optimize=True)


@dataclass
class MahalanobisNovelty:
    super_classes: np.ndarray
    super_means: np.ndarray
    sub_classes: np.ndarray
    sub_means: np.ndarray
    sub_parents: np.ndarray
    precision: np.ndarray

    @classmethod
    def fit(
        cls,
        features: np.ndarray,
        super_labels: np.ndarray,
        sub_labels: np.ndarray,
        covariance_floor: float,
    ) -> "MahalanobisNovelty":
        super_classes = np.unique(super_labels)
        sub_classes = np.unique(sub_labels)
        super_means = np.stack([features[super_labels == label].mean(0) for label in super_classes])
        sub_means = np.stack([features[sub_labels == label].mean(0) for label in sub_classes])
        sub_parents = np.asarray(
            [np.unique(super_labels[sub_labels == label]).item() for label in sub_classes], dtype=np.int64
        )
        sub_index = {int(label): i for i, label in enumerate(sub_classes)}
        residuals = np.stack(
            [feature - sub_means[sub_index[int(label)]] for feature, label in zip(features, sub_labels)]
        )
        precision = LedoitWolf().fit(residuals).precision_.astype(np.float32)
        precision += np.eye(precision.shape[0], dtype=np.float32) * covariance_floor
        return cls(super_classes, super_means, sub_classes, sub_means, sub_parents, precision)

    def score(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        super_distance = _squared_distances(features, self.super_means, self.precision)
        sub_distance = _squared_distances(features, self.sub_means, self.precision)
        novel_super = np.sqrt(np.maximum(super_distance.min(1), 0)).astype(np.float32)
        novel_sub = np.zeros((len(features), 3), dtype=np.float32)
        for parent in self.super_classes:
            columns = self.sub_parents == parent
            novel_sub[:, parent] = np.sqrt(np.maximum(sub_distance[:, columns].min(1), 0))
        return novel_super, novel_sub


@dataclass
class KNNNovelty:
    all_neighbors: NearestNeighbors
    by_super: dict[int, NearestNeighbors]
    k: int

    @classmethod
    def fit(cls, features: np.ndarray, super_labels: np.ndarray, k: int) -> "KNNNovelty":
        all_neighbors = NearestNeighbors(n_neighbors=min(k, len(features))).fit(features)
        by_super = {}
        for label in np.unique(super_labels):
            subset = features[super_labels == label]
            by_super[int(label)] = NearestNeighbors(n_neighbors=min(k, len(subset))).fit(subset)
        return cls(all_neighbors, by_super, k)

    def score(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        novel_super = self.all_neighbors.kneighbors(features, return_distance=True)[0].mean(1).astype(np.float32)
        novel_sub = np.zeros((len(features), 3), dtype=np.float32)
        for parent, neighbors in self.by_super.items():
            novel_sub[:, parent] = neighbors.kneighbors(features, return_distance=True)[0].mean(1)
        return novel_super, novel_sub


def fit_and_score_all(
    train_features: np.ndarray,
    eval_features: np.ndarray,
    super_labels: np.ndarray,
    sub_labels: np.ndarray,
    covariance_floor: float,
    knn_k: int,
) -> dict[str, np.ndarray]:
    mahalanobis = MahalanobisNovelty.fit(
        train_features, super_labels, sub_labels, covariance_floor
    )
    knn = KNNNovelty.fit(train_features, super_labels, knn_k)
    mah_super, mah_sub = mahalanobis.score(eval_features)
    knn_super, knn_sub = knn.score(eval_features)
    return {
        "nov_super__mahalanobis": mah_super,
        "nov_sub__mahalanobis": mah_sub,
        f"nov_super__knn{knn_k}": knn_super,
        f"nov_sub__knn{knn_k}": knn_sub,
    }
