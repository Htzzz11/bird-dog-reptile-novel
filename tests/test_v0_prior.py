import numpy as np
import pytest

from bdrn.shared import data as dm
from bdrn.shared import metrics as mm
from bdrn.v0_baseline import prior as pr


def test_fold_prior_spreads_group_mass(synthetic):
    info = dm.fold_info(0)
    pi = pr.fold_prior(info, (0.2, 0.5, 0.3))
    assert pi.sum() == pytest.approx(1)
    known = list(info.known_subs)
    assert pi[known] == pytest.approx(np.full(len(known), 0.2 / len(known)))
    nu = [dm.N_SUB + k for k in info.known_supers]
    assert pi[nu] == pytest.approx(np.full(len(nu), 0.5 / len(nu)))
    assert pi[dm.NOVEL_SUPER_LEAF] == pytest.approx(0.3)
    # no mass on subclasses the fold holds out, or on the novel leaf of the held-out superclass
    assert pi[list(info.held_out_subs)].sum() == 0 and pi[dm.N_SUB + info.held_out_super] == 0

    full = dm.fold_info("full")
    pf = pr.fold_prior(full, (0.2, 0.5, 0.3))  # no held-out superclass: its mass is dropped
    assert pf[dm.NOVEL_SUPER_LEAF] == 0 and pf.sum() == pytest.approx(1)


def test_variants(synthetic):
    folds = pr.fold_labels((0, 1, 2))
    f = folds[0]
    uni = pr.fold_prior(f.info, pr.variant_masses("prior_uniform", f, folds))
    valid = uni > 0
    assert np.allclose(uni[valid], 1 / valid.sum())
    # prior_val uses only the other folds' val labels
    m = pr.variant_masses("prior_val", f, folds)
    np.testing.assert_array_equal(m, pr.group_counts(folds[1:]))
    np.testing.assert_array_equal(pr.variant_masses("prior_baseline", f, folds), mm.BASELINE_MIX)
    with pytest.raises(ValueError):
        pr.variant_masses("nope", f, folds)


def test_score_priors(synthetic):
    df = pr.score_priors((0, 1, 2), n_draws=5)
    assert set(df.model) == set(pr.VARIANTS) and len(df) == 9
    assert np.isfinite(df[["ce_super", "ce_sub"]].values).all()
    # under the baseline mix, knowing the mix beats a uniform guess
    base = df[df.scenario == "baseline_mix"].set_index("model")
    assert base.loc["prior_baseline", "ce_super"] < base.loc["prior_uniform", "ce_super"]
