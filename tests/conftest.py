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
    monkeypatch.setenv("BDRN_FOLDS", str(folds_path))
    dm.clear_cache()
    yield dict(names=names, sup=sup, sub=sub, s2s=s2s, images=images, folds_path=folds_path)
    dm.clear_cache()


def make_model_run(run_dir, folds_path, seed=0, signal=2.0, folds=range(6), test=True):
    """Write a fake but informative run: the true known subclass gets a logit bonus, ``good``
    novelty scores are shifted by ``signal`` for novel images, ``noise`` scores are pure noise."""
    from bdrn.shared import outputs as om

    rng = np.random.default_rng(seed)
    lab = np.load(dm.data_dir() / "train.npz")
    row = {n: i for i, n in enumerate(lab["image"].tolist())}
    for f in list(folds) + (["full"] if test else []):
        info = dm.fold_info(f, folds_path)
        split = "test" if f == "full" else "val"
        names = dm.split_names(f, split, folds_path)
        n = len(names)
        if f == "full":  # test images: pretend they are training images 0..n-1 with no novelty
            idx = np.arange(n) % len(lab["image"])
        else:
            idx = np.array([row[x] for x in names])
        sup, sub = lab["super"][idx], lab["sub"][idx]
        y_super, y_sub, _ = dm.targets(info, sup, sub)
        logit_sub = rng.normal(size=(n, 87)).astype(np.float32)
        seen = y_sub != 87
        logit_sub[np.flatnonzero(seen), sub[seen]] += 4
        logit_sub[:, ~info.sub_mask] = 0
        p_sub = np.exp(logit_sub) * info.sub_mask
        p_sub /= p_sub.sum(1, keepdims=True)
        p_super = p_sub @ np.eye(3)[dm.sub_to_super()]
        logit_super = np.log(np.maximum(p_super, 1e-12)).astype(np.float32)
        logit_super[:, ~info.super_mask] = 0
        nov_super = rng.normal(size=n) + signal * (y_super == 3)
        nov_sub = (rng.normal(size=(n, 3)) + signal * (y_sub == 87)[:, None]) * info.super_mask
        om.write_output(run_dir / om.output_filename(f), names, p_super, p_sub, logit_super, logit_sub,
                        nov_super__good=nov_super, nov_super__noise=rng.normal(size=n),
                        nov_sub__good=nov_sub, nov_sub__noise=rng.normal(size=(n, 3)) * info.super_mask)
    om.write_meta(run_dir, model=run_dir.parent.name, owner="test", backbone="none", hyperparameters={},
                  seed=seed, folds=list(folds), novelty_scores=["good", "noise"], note="synthetic")
    return run_dir


@pytest.fixture
def fake_cache(synthetic, tmp_path, monkeypatch):
    """CLIP feature cache without CLIP: each image lies near the prompt of its true subclass."""
    from bdrn.v0_baseline import features as fe

    def norm(x):
        return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)

    d = 32
    monkeypatch.setenv("BDRN_CACHE", str(tmp_path / "cache"))
    fe.cache_dir().mkdir()
    rng = np.random.default_rng(0)
    meta = dict(model=fe.MODEL, pretrained=fe.PRETRAINED, open_clip="fake", logit_scale=100.0)
    text = {}
    for t in fe.TEMPLATES:
        text[f"sub__{t}"] = norm(rng.normal(size=(87, d)))
        text[f"super__{t}"] = norm(rng.normal(size=(3, d)))
    np.savez(fe.cache_path("text"), **text, **meta)
    T = norm(np.mean([text[f"sub__{t}"] for t in fe.TEMPLATES], axis=0))
    feat = norm(T[synthetic["sub"]] + 0.3 * rng.normal(size=(len(synthetic["sub"]), d)))
    np.savez(fe.cache_path("train"), image=synthetic["names"], feat=feat, **meta)
    np.savez(fe.cache_path("test"), image=synthetic["names"][:10], feat=feat[:10], **meta)
    return synthetic
