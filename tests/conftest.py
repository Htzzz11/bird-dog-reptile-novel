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
