import json

import numpy as np
import pandas as pd
import pytest
from conftest import make_model_run

from bdrn.shared import data as dm
from bdrn.shared import submission as sb
from bdrn.v5_prior_correction import ensemble as en


def test_fit_weights_prefers_the_better_member():
    rng = np.random.default_rng(0)
    n = 400
    good = rng.uniform(0.6, 0.95, size=n)
    bad = rng.uniform(0.05, 0.4, size=n)
    w = np.full(n, 1 / n)
    lam = en.fit_weights(np.stack([bad, good]), np.stack([bad, good]), w)
    assert lam.sum() == pytest.approx(1) and lam[1] > 0.95
    # two complementary members: the mixture beats either alone, so both get weight
    a = np.r_[np.full(n // 2, 0.9), np.full(n // 2, 0.01)]
    b = a[::-1].copy()
    lam = en.fit_weights(np.stack([a, b]), np.stack([a, b]), w)
    assert lam == pytest.approx([0.5, 0.5], abs=0.02)
    assert en.fit_weights(a[None], b[None], w) == pytest.approx([1.0])


def test_image_weights_sum_per_fold(synthetic, tmp_path):
    run = make_model_run(tmp_path / "o" / "m" / "r", synthetic["folds_path"], folds=(0, 1, 2))
    folds, _ = en.om.load_run(run)
    for obj in en.OBJECTIVES:
        w = en.image_weights(folds, obj, n_draws=5)
        assert all(v.sum() == pytest.approx(1) and (v >= 0).all() for v in w.values())
    with pytest.raises(ValueError):
        en.image_weights(folds, "nope")


def test_build_and_submit(synthetic, tmp_path):
    fp = synthetic["folds_path"]
    r1 = make_model_run(tmp_path / "o" / "m1" / "r", fp, seed=0, signal=2.0, folds=(0, 1, 2))
    r2 = make_model_run(tmp_path / "o" / "m2" / "r", fp, seed=1, signal=0.5, folds=(0, 1, 2))
    cfg = tmp_path / "ens.json"
    cfg.write_text(json.dumps({"members": [
        {"run": str(r1), "super_score": "good", "sub_score": "good", "temperature": True},
        {"run": str(r2), "super_score": "good", "sub_score": "noise", "temperature": False}]}))
    run_dir = en.build(cfg, n_draws=5, root=tmp_path / "outputs", table_dir=tmp_path / "tables")
    meta = json.loads((run_dir / "meta.json").read_text())
    lam = list(meta["weights_all_folds"].values())
    assert sum(lam) == pytest.approx(1, abs=1e-3) and set(meta["weights_lofo"]) == {"0", "1", "2"}
    with np.load(run_dir / "full_test_leaves.npz") as z:
        assert z["P"].shape == (10, dm.N_LEAF) and np.allclose(z["P"].sum(1), 1, atol=1e-5)
    table = pd.read_csv(tmp_path / "tables" / f"ensemble__{run_dir.name}.csv")
    assert {"ensemble_lofo", "ensemble_lofo+C", "ensemble_equal"} <= set(table.variant)
    assert np.isfinite(table[["ce_super", "ce_sub"]].values).all()

    a = en.submit(run_dir, "none", tmp_path / "subs", n_expected=10)
    c = en.submit(run_dir, "baseline", tmp_path / "subs", n_expected=10)
    assert a.name.endswith("__priorA.csv") and c.name.endswith("__priorC.csv")
    for p in (a, c):
        assert sb.check(pd.read_csv(p), n_expected=10) == []
    with pytest.raises(sb.SubmissionError, match="exists"):
        en.submit(run_dir, "none", tmp_path / "subs", n_expected=10)
