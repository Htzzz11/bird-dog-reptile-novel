"""Closed-set classifiers for pretrained features."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from torch import nn
from torch.utils.data import DataLoader

from bdrn.v2_features.backbones import BackboneBundle, configure_partial_finetuning
from bdrn.v2_features.config import V2Config
from bdrn.v2_features.data import ImageRows


def _expand_probabilities(probabilities: np.ndarray, classes: np.ndarray, width: int) -> np.ndarray:
    output = np.zeros((len(probabilities), width), dtype=np.float32)
    output[:, classes.astype(int)] = probabilities.astype(np.float32)
    return output


def _decision_matrix(model: LogisticRegression, features: np.ndarray) -> np.ndarray:
    decision = model.decision_function(features)
    if decision.ndim == 1:
        decision = np.column_stack([np.zeros_like(decision), decision])
    return decision


@dataclass
class FrozenClassifiers:
    super_model: LogisticRegression
    sub_model: LogisticRegression

    @classmethod
    def fit(
        cls,
        features: np.ndarray,
        super_labels: np.ndarray,
        sub_labels: np.ndarray,
        config: V2Config,
    ) -> "FrozenClassifiers":
        options = dict(C=config.classifier_c, max_iter=2000, random_state=config.seed)
        super_model = LogisticRegression(**options).fit(features, super_labels)
        sub_model = LogisticRegression(**options).fit(features, sub_labels)
        return cls(super_model, sub_model)

    def predict(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        super_prob = _expand_probabilities(
            self.super_model.predict_proba(features), self.super_model.classes_, 3
        )
        sub_prob = _expand_probabilities(self.sub_model.predict_proba(features), self.sub_model.classes_, 87)
        super_logits = _expand_probabilities(_decision_matrix(self.super_model, features), self.super_model.classes_, 3)
        sub_logits = _expand_probabilities(_decision_matrix(self.sub_model, features), self.sub_model.classes_, 87)
        return super_prob, sub_prob, super_logits, sub_logits


class PartialHeads(nn.Module):
    def __init__(self, feature_dim: int, super_classes: np.ndarray, sub_classes: np.ndarray) -> None:
        super().__init__()
        self.register_buffer("super_classes", torch.as_tensor(super_classes, dtype=torch.long))
        self.register_buffer("sub_classes", torch.as_tensor(sub_classes, dtype=torch.long))
        self.super_head = nn.Linear(feature_dim, len(super_classes))
        self.sub_head = nn.Linear(feature_dim, len(sub_classes))

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.super_head(features), self.sub_head(features)

    def predict(self, features: np.ndarray, device: torch.device):
        self.eval()
        with torch.inference_mode():
            tensor = torch.from_numpy(features).to(device)
            super_logits, sub_logits = self(tensor)
            super_prob = F.softmax(super_logits, dim=1).cpu().numpy()
            sub_prob = F.softmax(sub_logits, dim=1).cpu().numpy()
            super_logits = super_logits.cpu().numpy()
            sub_logits = sub_logits.cpu().numpy()
        super_classes = self.super_classes.cpu().numpy()
        sub_classes = self.sub_classes.cpu().numpy()
        return (
            _expand_probabilities(super_prob, super_classes, 3),
            _expand_probabilities(sub_prob, sub_classes, 87),
            _expand_probabilities(super_logits, super_classes, 3),
            _expand_probabilities(sub_logits, sub_classes, 87),
        )


def fit_partial(
    bundle: BackboneBundle,
    images: np.ndarray,
    train_rows: np.ndarray,
    super_labels: np.ndarray,
    sub_labels: np.ndarray,
    config: V2Config,
    device: torch.device,
) -> PartialHeads:
    known_supers = np.unique(super_labels[train_rows])
    known_subs = np.unique(sub_labels[train_rows])
    super_lookup = np.full(3, -1, dtype=np.int64)
    sub_lookup = np.full(87, -1, dtype=np.int64)
    super_lookup[known_supers] = np.arange(len(known_supers))
    sub_lookup[known_subs] = np.arange(len(known_subs))

    trainable = configure_partial_finetuning(bundle, config.unfreeze_blocks)
    heads = PartialHeads(bundle.feature_dim, known_supers, known_subs).to(device)
    optimizer = torch.optim.AdamW(
        [*trainable, *heads.parameters()],
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    dataset = ImageRows(
        images,
        train_rows,
        bundle.train_transform,
        super_labels,
        sub_labels,
    )
    generator = torch.Generator().manual_seed(config.seed)
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        generator=generator,
    )

    for epoch in range(config.epochs):
        bundle.model.train()
        heads.train()
        total_loss = 0.0
        total_rows = 0
        for batch, _, super_y, sub_y in loader:
            batch = batch.to(device)
            super_y = torch.as_tensor(super_lookup[super_y.numpy()], device=device)
            sub_y = torch.as_tensor(sub_lookup[sub_y.numpy()], device=device)
            optimizer.zero_grad(set_to_none=True)
            features = bundle.encode(batch)
            super_logits, sub_logits = heads(features)
            loss = F.cross_entropy(super_logits, super_y) + F.cross_entropy(sub_logits, sub_y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(batch)
            total_rows += len(batch)
        print(f"      epoch {epoch + 1}/{config.epochs}  loss {total_loss / total_rows:.4f}")
    return heads
