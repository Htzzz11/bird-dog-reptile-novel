import json

import numpy as np
import pytest

from bdrn import folds as fm
from bdrn.shared import data as dm


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    """A tiny prepared-data dir (3 supers x 29 subs x 4 images) and its folds.json."""
    rng = np.random.default_rng(0)
    sub = np.repeat(np.arange(87), 4)
    s2s = rng.permutation(np.arange(87) % 3)  # interleaved parents, like the real data
    sup = s2s[sub]
    order = rng.permutation(len(sub))
    sub, sup = sub[order], sup[order]
    names = np.array([f"{i}.jpg" for i in range(len(sub))])
    images = (np.arange(len(sub))[:, None, None, None] % 256 * np.ones((1, 64, 64, 3))).astype(np.uint8)
    super_names = np.array(["bird", "dog", "reptile", "novel"])
    sub_names = np.array([f"s{i}" for i in range(87)] + ["novel"])
    np.savez(tmp_path / "train.npz", images=images, image=names, super=sup, sub=sub,
             super_names=super_names, sub_names=sub_names)
    np.savez(tmp_path / "test.npz", images=images[:10], image=names[:10],
             super_names=super_names, sub_names=sub_names)
    folds_path = tmp_path / "folds.json"
    folds_path.write_text(json.dumps(fm.make_folds(names, sup, sub, seed=1)))

    monkeypatch.setenv("BDRN_DATA", str(tmp_path))
    dm.clear_cache()
    yield dict(names=names, sup=sup, sub=sub, s2s=s2s, images=images, folds_path=folds_path)
    dm.clear_cache()


def test_sub_to_super(synthetic):
    np.testing.assert_array_equal(dm.sub_to_super(), synthetic["s2s"])


def test_load_split_matches_rows(synthetic):
    fp = synthetic["folds_path"]
    for fold in [0, 3, "full"]:
        for split in ["train", "val"] if fold != "full" else ["train"]:
            s = dm.load_split(fold, split, folds_path=fp)
            assert list(s.image) == list(getattr(dm.fold_info(fold, fp), split))
            rows = np.array([int(n.split(".")[0]) for n in s.image])
            np.testing.assert_array_equal(s.super, synthetic["sup"][rows])
            np.testing.assert_array_equal(s.sub, synthetic["sub"][rows])
            np.testing.assert_array_equal(s.images, synthetic["images"][rows])


def test_without_images(synthetic):
    s = dm.load_split(1, "val", with_images=False, folds_path=synthetic["folds_path"])
    assert s.images is None and len(s) == len(s.sub)


def test_test_split_only_from_full(synthetic):
    te = dm.load_split("full", "test")
    assert te.super is None and te.images.shape == (10, 64, 64, 3)
    with pytest.raises(ValueError):
        dm.load_split(0, "test")


def test_bad_fold_or_split(synthetic):
    with pytest.raises(ValueError):
        dm.fold_info(6, synthetic["folds_path"])
    with pytest.raises(ValueError):
        dm.load_split(0, "holdout", folds_path=synthetic["folds_path"])


def test_masks(synthetic):
    info = dm.fold_info(2, synthetic["folds_path"])
    assert info.super_mask.tolist() == [True, True, False]
    assert info.sub_mask.sum() == len(info.known_subs)


def test_targets(synthetic):
    fp = synthetic["folds_path"]
    for fold in range(6):
        info = dm.fold_info(fold, fp)
        va = dm.load_split(fold, "val", with_images=False, folds_path=fp)
        y_super, y_sub, y_leaf = dm.targets(info, va.super, va.sub)
        nov_super = va.super == info.held_out_super
        nov_sub = np.isin(va.sub, info.held_out_subs)
        assert np.all(y_super[nov_super] == 3) and np.all(y_super[~nov_super] == va.super[~nov_super])
        assert np.all(y_sub[nov_super | nov_sub] == 87)
        seen = ~nov_super & ~nov_sub
        assert np.all(y_sub[seen] == va.sub[seen]) and np.all(y_leaf[seen] == va.sub[seen])
        assert np.all(y_leaf[nov_super] == 90)
        assert np.all(y_leaf[nov_sub] == 87 + va.super[nov_sub])
        assert seen.any() and nov_sub.any() and nov_super.any()
    # full fold: nothing is novel
    info = dm.fold_info("full", fp)
    y_super, y_sub, y_leaf = dm.targets(info, synthetic["sup"], synthetic["sub"])
    np.testing.assert_array_equal(y_leaf, synthetic["sub"])


real = pytest.mark.skipif(not (dm.repo_root() / "data/prepared/train.npz").is_file(), reason="no prepared data")


@real
def test_real_data(monkeypatch):
    monkeypatch.delenv("BDRN_DATA", raising=False)
    dm.clear_cache()
    s2s = dm.sub_to_super()
    assert np.bincount(s2s).tolist() == [29, 29, 29]
    for fold in range(6):
        info = dm.fold_info(fold)
        tr = dm.load_split(fold, "train", with_images=False)
        assert set(tr.sub.tolist()) == set(info.known_subs)
    assert len(dm.load_split("full", "test", with_images=False)) == 11180
    dm.clear_cache()
