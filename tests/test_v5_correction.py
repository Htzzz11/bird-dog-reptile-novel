import json

import numpy as np
import pytest
from conftest import make_model_run

from bdrn.shared import data as dm
from bdrn.shared import metrics as mm
from bdrn.shared.outputs import load_run
from bdrn.v5_prior_correction import correction as pc
from bdrn.v5_prior_correction import run as v5run


def test_correct_is_group_reweighting():
    rng = np.random.default_rng(0)
    P = rng.dirichlet(np.ones(dm.N_LEAF), size=5)
    w = np.array([2.0, 1.0, 0.5])
    Q = pc.correct(P, w)
    np.testing.assert_allclose(Q.sum(1), 1)
    # ratios inside a group are unchanged; across groups they move by the weight ratio
    np.testing.assert_allclose(Q[:, 3] / Q[:, 7], P[:, 3] / P[:, 7])
    np.testing.assert_allclose((Q[:, 0] / Q[:, 90]) / (P[:, 0] / P[:, 90]), 4.0)
    # pi_t == pi_v (or alpha 0) changes nothing
    pv = np.array([0.2, 0.3, 0.5])
    np.testing.assert_allclose(pc.Prior(tuple(pv), 1.0).apply(P, pv), P)
    np.testing.assert_allclose(pc.Prior((0.6, 0.2, 0.2), 0.0).apply(P, pv), P)
    with pytest.raises(ValueError):
        pc.group_weights((0.5, 0.5), pv, 1.0)


def test_bayes_correction_matches_target_prior():
    """For a calibrated predictor (P = posterior under pi_v), correcting to pi_t gives the
    posterior under pi_t: check on a single image whose likelihood is equal for all groups."""
    pv = np.array([0.2, 0.3, 0.5])
    lik = np.ones(dm.N_LEAF)
    n_in = np.bincount(pc.GROUP_OF_LEAF, minlength=3)
    P = (lik * (pv / n_in)[pc.GROUP_OF_LEAF])[None]
    P /= P.sum()
    pt = np.array([0.5, 0.4, 0.1])
    Q = pc.Prior(tuple(pt), 1.0).apply(P, pv)
    np.testing.assert_allclose(np.bincount(pc.GROUP_OF_LEAF, weights=Q[0], minlength=3), pt)


def test_grid_and_from_masses():
    g = pc.grid(m0s=(0.1, 0.5), m1s=(0.2, 0.6), alphas=(1.0,))
    assert all(min(p.pi_t) >= 0 and sum(p.pi_t) == pytest.approx(1) for p in g)
    assert len(g) == 3  # 0.5 + 0.6 leaves no seen mass
    assert pc.Prior.from_masses(0.3, 0.2, 0.5).pi_t == (0.5, 0.2, 0.3)
    assert pc.BASELINE.pi_t == tuple(mm.BASELINE_MIX)


def test_ablation_end_to_end(synthetic, tmp_path):
    run = make_model_run(tmp_path / "outputs" / "fake" / "run", synthetic["folds_path"], folds=(0, 1, 2))
    folds, _ = load_run(run)
    masses = pc.calibration_masses(folds)
    np.testing.assert_allclose(masses[0], pc.group_masses(folds[1:]))

    priors = pc.grid(m0s=(0.1, 0.4), m1s=(0.2, 0.5), alphas=(0.5, 1.0))
    df, chosen = v5run.ablation(run, "good", "good", True, n_draws=5, priors=priors)
    assert set(df.correction) == {"A_none", "B_fold_lofo", "B_fold_all", "C_baseline_mix"}
    assert len(df) == 12 and np.isfinite(df[["ce_super", "ce_sub"]].values).all()
    assert set(chosen["B_fold_lofo"]) == {"0", "1", "2"}
    json.dumps(chosen)
    s2s = dm.sub_to_super()
    leaves = v5run.lofo_leaves(folds, v5run.CalConfig("good", "good", True), s2s)
    best = priors[pc.select(pc.sweep(folds, leaves, s2s, priors, n_draws=5))]
    assert chosen["B_fold_all"] == {"pi_t": list(best.pi_t), "alpha": best.alpha}

