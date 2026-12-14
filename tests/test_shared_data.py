import numpy as np
import pytest

from bdrn.shared import data as dm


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
