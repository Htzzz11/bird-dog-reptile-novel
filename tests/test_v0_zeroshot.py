import numpy as np
import pytest
from scipy.special import softmax

from bdrn.shared import data as dm
from bdrn.shared import outputs as om
from bdrn.shared.scoring import score_run
from bdrn.v0_baseline import features as fe
from bdrn.v0_baseline import zeroshot as zs


def test_predict_consistent(fake_cache):
    s2s = dm.sub_to_super()
    info = dm.fold_info(0)
    T, scale = zs.text_embeddings("photo")
    names = dm.split_names(0, "val")
    X = fe.image_features(names)
    out = zs.predict(X, T, scale, info, s2s)

    known, sup_known = info.sub_mask, info.super_mask
    assert np.allclose(out["p_sub"].sum(1), 1) and np.allclose(out["p_super"].sum(1), 1)
    assert (out["p_sub"][:, ~known] == 0).all() and (out["p_super"][:, ~sup_known] == 0).all()
    # softmax of logit_super reproduces p_super, so temperature scaling is consistent
    np.testing.assert_allclose(softmax(out["logit_super"][:, sup_known], axis=1), out["p_super"][:, sup_known],
                               atol=1e-10)
    for s in zs.SCORES:
        assert (out[f"nov_sub__{s}"][:, ~sup_known] == 0).all()
        assert out[f"nov_super__{s}"].shape == (len(names),)

    # images of held-out subclasses look more novel by maxcos than seen ones
    lab = dm.load_split(0, "val", with_images=False)
    _, y_sub, _ = dm.targets(info, lab.super, lab.sub)
    novel = y_sub == dm.NOVEL_SUB
    assert out["nov_super__maxcos"][novel].mean() > out["nov_super__maxcos"][~novel].mean()


def test_run_validates_and_scores(fake_cache, tmp_path):
    run_dir = zs.run("ensemble", folds=(0, 1, 2), root=tmp_path / "outputs")
    assert run_dir.parent.name == "clip_b32_zeroshot_ensemble"
    report = om.validate_run(run_dir)
    assert not any(report.values()), report
    df = score_run(run_dir, pairs=["maxcos:maxcos"], temperature="both", n_draws=5)
    assert set(df.scenario) == {"val", "baseline_mix", "dirichlet"}
    assert np.isfinite(df[["ce_super", "ce_sub"]].values).all()


def test_bad_template(fake_cache, tmp_path):
    with pytest.raises(ValueError):
        zs.run("nope", root=tmp_path / "outputs")
