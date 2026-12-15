"""Fast V2 tests that do not download pretrained weights."""

from pathlib import Path
from dataclasses import replace

import numpy as np
import pytest
import torch
from torch import nn

from bdrn.v2_features.backbones import BackboneBundle, configure_partial_finetuning
from bdrn.v2_features.classifiers import FrozenClassifiers
from bdrn.v2_features.config import BACKBONE_VARIANTS, V2Config
from bdrn.v2_features.features import load_cache, save_cache
from bdrn.v2_features.novelty import fit_and_score_all
from bdrn.v2_features.output import validate_output, write_output


def synthetic_features(seed=4776):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(6, 8))
    features, super_labels, sub_labels = [], [], []
    for sub, center in enumerate(centers):
        features.append(center + 0.15 * rng.normal(size=(12, 8)))
        super_labels.extend([sub // 3] * 12)
        sub_labels.extend([sub] * 12)
    return (
        np.concatenate(features).astype(np.float32),
        np.asarray(super_labels),
        np.asarray(sub_labels),
    )


def test_configs_load():
    paths = sorted((Path(__file__).parents[1] / "configs/v2_features").glob("*.json"))
    assert len(paths) == 6
    configs = [V2Config.from_json(path) for path in paths]
    assert {config.backbone for config in configs} == {"clip_b32", "clip_l14", "dinov2_small"}
    assert {config.adaptation for config in configs} == {"frozen", "partial"}


def test_config_rejects_unknown_values():
    with pytest.raises(ValueError):
        V2Config(backbone="unknown")
    with pytest.raises(ValueError):
        V2Config(adaptation="unknown")


def test_backbone_variants_are_explicit():
    assert BACKBONE_VARIANTS["clip_b32"] == "clip_b32_openai_quickgelu"
    assert BACKBONE_VARIANTS["clip_l14"] == "clip_l14_openai_quickgelu"


def test_config_can_be_overridden_for_small_memory():
    config = replace(V2Config.from_json(Path(__file__).parents[1] / "configs/v2_features/clip_l14_partial.json"), batch_size=4)
    assert config.backbone == "clip_l14" and config.adaptation == "partial"
    assert config.batch_size == 4


def test_dinov2_partial_only_unfreezes_last_block_and_final_norm():
    class TinyDino(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([
                nn.Sequential(nn.LayerNorm(4), nn.Linear(4, 4)),
                nn.Sequential(nn.LayerNorm(4), nn.Linear(4, 4)),
            ])
            self.norm = nn.LayerNorm(4)

    model = TinyDino()
    bundle = BackboneBundle("dinov2_small", model, None, None, 4)
    configure_partial_finetuning(bundle, 1)
    names = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    assert not any(name.startswith("blocks.0") for name in names)
    assert any(name.startswith("blocks.1") for name in names)
    assert any(name.startswith("norm.") for name in names)


def test_frozen_classifiers_full_width():
    features, super_labels, sub_labels = synthetic_features()
    models = FrozenClassifiers.fit(features, super_labels, sub_labels, V2Config())
    p_super, p_sub, logit_super, logit_sub = models.predict(features[:7])
    assert p_super.shape == logit_super.shape == (7, 3)
    assert p_sub.shape == logit_sub.shape == (7, 87)
    assert np.allclose(p_super.sum(1), 1)
    assert np.allclose(p_sub.sum(1), 1)
    assert np.all(p_super[:, 2] == 0)
    assert np.all(p_sub[:, 6:] == 0)


def test_novelty_shapes_and_direction():
    features, super_labels, sub_labels = synthetic_features()
    eval_features = np.vstack([features[:4], np.full((1, features.shape[1]), 50, dtype=np.float32)])
    scores = fit_and_score_all(features, eval_features, super_labels, sub_labels, 1e-4, 5)
    assert set(scores) == {
        "nov_super__mahalanobis",
        "nov_sub__mahalanobis",
        "nov_super__knn5",
        "nov_sub__knn5",
    }
    assert scores["nov_super__mahalanobis"].shape == (5,)
    assert scores["nov_sub__mahalanobis"].shape == (5, 3)
    assert scores["nov_super__knn5"].shape == (5,)
    assert scores["nov_sub__knn5"].shape == (5, 3)
    assert scores["nov_super__mahalanobis"][-1] > scores["nov_super__mahalanobis"][:-1].max()
    assert scores["nov_super__knn5"][-1] > scores["nov_super__knn5"][:-1].max()


def test_cache_round_trip(tmp_path):
    names = np.array(["0.jpg", "2.jpg"])
    features = np.arange(12, dtype=np.float32).reshape(2, 6)
    path = tmp_path / "cache.npz"
    save_cache(path, names, features)
    assert np.array_equal(load_cache(path, names), features)
    assert load_cache(path, np.array(["2.jpg", "0.jpg"])) is None


def test_standard_output_round_trip(tmp_path):
    features, super_labels, sub_labels = synthetic_features()
    models = FrozenClassifiers.fit(features, super_labels, sub_labels, V2Config())
    p_super, p_sub, logit_super, logit_sub = models.predict(features[:5])
    scores = fit_and_score_all(features, features[:5], super_labels, sub_labels, 1e-4, 3)
    arrays = {
        "image": np.array([f"{i}.jpg" for i in range(5)]),
        "p_super": p_super,
        "p_sub": p_sub,
        "logit_super": logit_super,
        "logit_sub": logit_sub,
        **scores,
    }
    path = tmp_path / "fold0_val.npz"
    write_output(path, arrays)
    with np.load(path) as saved:
        assert set(saved.files) == set(arrays)
        validate_output({key: saved[key] for key in saved.files})


def test_output_rejects_bad_probabilities():
    arrays = {
        "image": np.array(["0.jpg"]),
        "p_super": np.array([[0.2, 0.2, 0.2]], dtype=np.float32),
        "p_sub": np.eye(1, 87, dtype=np.float32),
        "nov_super__x": np.zeros(1, dtype=np.float32),
        "nov_sub__x": np.zeros((1, 3), dtype=np.float32),
    }
    with pytest.raises(ValueError, match="sum to one"):
        validate_output(arrays)
