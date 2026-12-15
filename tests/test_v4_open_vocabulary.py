"""Fast V4 tests that do not download CLIP weights."""

from pathlib import Path

import numpy as np
import pytest

from bdrn.shared import data as dm
from bdrn.shared.outputs import validate_arrays
from bdrn.v4_open_vocabulary.cache import (
    TextBank,
    load_image_cache,
    load_text_bank,
    save_image_cache,
    save_text_bank,
    text_signature,
)
from bdrn.v4_open_vocabulary.config import V4Config
from bdrn.v4_open_vocabulary.prompts import (
    aliases,
    load_vocabulary,
    prompt_groups,
    validate_external_vocabulary,
)
from bdrn.v4_open_vocabulary.run import parse_folds
from bdrn.v4_open_vocabulary.scoring import masked_softmax, score_open_vocabulary


ROOT = Path(__file__).parents[1]


def normalized(rows):
    rows = np.asarray(rows, dtype=np.float32)
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def fake_bank(parents, dimension=8):
    super_features = np.eye(dimension, dtype=np.float32)[:3]
    sub_features = normalized([
        np.eye(dimension, dtype=np.float32)[parent] + 0.02 * np.eye(dimension)[3 + sub % 5]
        for sub, parent in enumerate(parents)
    ])
    novel_super = np.eye(dimension, dtype=np.float32)[[3, 4, 5]]
    novel_sub = tuple(normalized([
        np.eye(dimension)[super_index] + np.eye(dimension)[6],
        np.eye(dimension)[super_index] + np.eye(dimension)[7],
    ]) for super_index in range(3))
    return TextBank(
        super_names=np.array(["bird", "dog", "reptile"]),
        sub_names=np.array([f"s{i}" for i in range(87)]),
        novel_super_names=np.array(["cat", "car", "flower"]),
        novel_sub_names=tuple(np.array([f"novel{k}a", f"novel{k}b"]) for k in range(3)),
        super_features=super_features,
        sub_features=sub_features,
        novel_super_features=novel_super,
        novel_sub_features=novel_sub,
    )


def test_configs_load_and_are_distinct():
    paths = sorted((ROOT / "configs/v4_open_vocabulary").glob("clip_*.json"))
    configs = [V4Config.from_json(path) for path in paths]
    assert len(configs) == 3
    assert len({config.model for config in configs}) == 3
    assert {config.backbone for config in configs} == {"clip_b32", "clip_l14"}


def test_config_rejects_bad_template():
    with pytest.raises(ValueError, match="placeholder"):
        V4Config(model="v4_bad", prompt_templates=("a photo",))


def test_alias_and_prompt_ensembling():
    assert aliases("robin, American robin, Robin", 5) == ("robin", "American robin")
    groups = prompt_groups(["robin, American robin"], ("a {}", "the {}"), 2)
    assert groups == [("a robin", "the robin", "a American robin", "the American robin")]


def test_vocabulary_is_valid_and_disjoint_from_official_names():
    vocabulary = load_vocabulary(ROOT / "configs/v4_open_vocabulary/vocabulary.json")
    official = np.array(["robin, American robin", "beagle", "agama"])
    validate_external_vocabulary(vocabulary, official)
    broken = {**vocabulary, "novel_superclass": [*vocabulary["novel_superclass"], "beagle"]}
    with pytest.raises(ValueError, match="overlaps"):
        validate_external_vocabulary(broken, official)


def test_text_cache_round_trip_and_signature_guard(tmp_path):
    parents = np.repeat(np.arange(3), 29)
    bank = fake_bank(parents)
    signature = text_signature({"model": "v4_test"}, {"words": ["cat"]})
    path = tmp_path / "text.npz"
    save_text_bank(path, signature, bank)
    loaded = load_text_bank(path, signature)
    assert loaded is not None
    assert np.array_equal(loaded.sub_names, bank.sub_names)
    assert np.allclose(loaded.novel_sub_features[2], bank.novel_sub_features[2])
    assert load_text_bank(path, "different") is None


def test_image_cache_rejects_wrong_order(tmp_path):
    path = tmp_path / "images.npz"
    names = np.array(["1.jpg", "2.jpg"])
    features = np.eye(2, 4, dtype=np.float32)
    save_image_cache(path, names, features)
    assert np.array_equal(load_image_cache(path, names), features)
    assert load_image_cache(path, names[::-1]) is None


def test_masked_softmax_zeros_unknown_columns():
    logits = np.array([[1.0, 2.0, 50.0]], dtype=np.float32)
    probabilities = masked_softmax(logits, np.array([True, True, False]))
    assert probabilities[0, 2] == 0
    assert np.allclose(probabilities.sum(1), 1)


def test_prompt_margin_direction_and_shapes(synthetic):
    info = dm.fold_info(0, synthetic["folds_path"])
    parents = dm.sub_to_super()
    bank = fake_bank(parents)
    features = normalized([
        np.eye(8)[1],
        np.eye(8)[3],
        np.eye(8)[1] + 1.4 * np.eye(8)[6],
    ])
    output = score_open_vocabulary(features, bank, info, parents, 10.0)
    assert output["p_super"].shape == (3, 3)
    assert output["p_sub"].shape == (3, 87)
    assert output["nov_sub__prompt_lme_margin"].shape == (3, 3)
    assert np.all(output["p_super"][:, 0] == 0)
    assert np.all(output["nov_sub__prompt_lme_margin"][:, 0] == 0)
    assert output["nov_super__prompt_max_margin"][1] > output["nov_super__prompt_max_margin"][0]
    assert output["nov_sub__prompt_max_margin"][2, 1] > output["nov_sub__prompt_max_margin"][0, 1]


def test_scores_satisfy_shared_output_contract(synthetic):
    info = dm.fold_info(1, synthetic["folds_path"])
    parents = dm.sub_to_super()
    bank = fake_bank(parents)
    names = dm.split_names(1, "val", synthetic["folds_path"])
    rng = np.random.default_rng(7)
    features = normalized(rng.normal(size=(len(names), 8)))
    output = {"image": names, **score_open_vocabulary(features, bank, info, parents, 20.0)}
    assert validate_arrays(output, 1, synthetic["folds_path"]) == []


def test_fold_parser():
    assert parse_folds(["all"]) == (dm.FOLDS, False)
    assert parse_folds(["0", "2", "full"]) == ((0, 2), True)
    with pytest.raises(ValueError):
        parse_folds(["0", "0"])
