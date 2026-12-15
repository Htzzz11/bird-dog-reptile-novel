import json

import numpy as np
import pytest
from scipy.special import softmax

from bdrn.shared import data as dm
from bdrn.shared import outputs as om
from bdrn.shared.scoring import score_run
from bdrn.v0_baseline import features as fe
from bdrn.v0_baseline import linear as lin
from bdrn.v0_baseline.zeroshot import text_embeddings

pytest.importorskip("sklearn")


def test_choose_c_prefers_some_grid_value():
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(4), 15)
    X = rng.normal(size=(60, 5)) + 2 * np.eye(5)[y]
    C, losses = lin.choose_c(X, y, grid=(0.01, 1.0))
    assert C in (0.01, 1.0) and set(losses) == {0.01, 1.0}
    # too few images per class: falls back to the middle of the grid without fitting
    C, losses = lin.choose_c(X[:4], y[:4] * 0 + np.arange(4), grid=(0.1, 1.0, 10.0))
    assert C == 1.0 and losses == {}


def test_fit_and_predict_fold(fake_cache):
    info = dm.fold_info(1)
    model, C, losses, protos = lin.fit_fold(info, grid=(0.1, 1.0))
    assert sorted(model.classes_) == sorted(info.known_subs)
    assert np.allclose(np.linalg.norm(protos[list(info.known_subs)], axis=1), 1)
    assert (protos[~info.sub_mask] == 0).all()

    names = dm.split_names(1, "val")
    X = fe.image_features(names)
    T, _ = text_embeddings(lin.TEMPLATE)
    out = lin.predict(model, protos, T, X, info, dm.sub_to_super())
    known = info.sub_mask
    # softmax of the stored logits is the classifier's own probability
    np.testing.assert_allclose(out["p_sub"][:, model.classes_], model.predict_proba(X), atol=1e-8)
    np.testing.assert_allclose(softmax(out["logit_sub"][:, known], axis=1), out["p_sub"][:, known], atol=1e-10)
    assert (out["p_sub"][:, ~known] == 0).all()
    assert {f"nov_super__{s}" for s in lin.SCORES} <= set(out)


def test_run_validates_and_scores(fake_cache, tmp_path):
    run_dir = lin.run(folds=(0, 1, 2), root=tmp_path / "outputs", grid=(0.1, 1.0))
    assert not any(om.validate_run(run_dir).values())
    meta = json.loads((run_dir / "meta.json").read_text())
    assert set(meta["hyperparameters"]["per_fold"]) == {"0", "1", "2", "full"}
    df = score_run(run_dir, pairs=["protocos:protocos"], temperature="both", n_draws=5)
    assert np.isfinite(df[["ce_super", "ce_sub"]].values).all()
