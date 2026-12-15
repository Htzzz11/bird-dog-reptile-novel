import numpy as np
import pytest
from conftest import make_model_run
from scipy.special import softmax

from bdrn.shared import calibration as cm
from bdrn.shared import data as dm
from bdrn.shared.outputs import load_run


@pytest.fixture
def run(synthetic, tmp_path):
    d = tmp_path / "outputs" / "fake" / "r1"
    d.mkdir(parents=True)
    make_model_run(d, synthetic["folds_path"])
    folds, test = load_run(d)
    return dict(dir=d, folds=folds, test=test, s2s=synthetic["s2s"])


def test_platt_recovers_logistic():
    rng = np.random.default_rng(0)
    x = rng.normal(size=20000)
    y = rng.random(20000) < 1 / (1 + np.exp(-(2 * x - 1)))
    p = cm.Platt.fit(x, y)
    assert p.a / p.sd == pytest.approx(2, rel=0.1)
    assert p.b - p.a * p.mu / p.sd == pytest.approx(-1, abs=0.1)
    out = p(np.array([-5.0, 0.0, 5.0]))
    assert np.all(np.diff(out) > 0) and out[1] == pytest.approx(1 / (1 + np.e), abs=0.03)


def test_platt_single_class_and_empty():
    assert np.all(cm.Platt.fit([1, 2, 3], [0, 0, 0])([5, 6]) == 0)
    assert np.all(cm.Platt.fit([], [])([1.0]) == 0.5)


def test_fit_temperature_recovers_scale():
    rng = np.random.default_rng(1)
    z = rng.normal(size=(5000, 5)) * 2
    y = np.array([rng.choice(5, p=p) for p in softmax(z, axis=1)])
    assert cm.fit_temperature([(z * 3, y)]) == pytest.approx(3, rel=0.1)
    assert cm.fit_temperature([]) == 1.0


def test_novelty_calibrator_learns_signal(run):
    cal = cm.NoveltyCalibrator.fit(run["folds"], "good", "good")
    f = run["folds"][0]
    g0, gk = cal.apply(f.out)
    assert g0[f.y_super == 3].mean() > g0[f.y_super != 3].mean() + 0.3
    assert gk.shape == (len(f), 3) and np.all((gk >= 0) & (gk <= 1))
    k = f.info.known_supers[0]
    m = f.sup == k
    assert gk[m & (f.y_sub == 87), k].mean() > gk[m & (f.y_sub != 87), k].mean() + 0.3


def test_lofo_excludes_own_fold(run):
    folds, s2s = run["folds"], run["s2s"]
    cfg = cm.CalConfig("good", "good")
    P = cm.lofo_leaves(folds, cfg, s2s)
    f0 = folds[0]
    expected = cm.Calibration.fit(folds[1:], cfg).leaves(f0.out, f0.info, s2s)
    np.testing.assert_allclose(P[f0.fold], expected)
    with pytest.raises(ValueError):
        cm.lofo_leaves(folds[:1], cfg, s2s)


@pytest.mark.parametrize("temperature", [False, True])
def test_leaves_valid(run, temperature):
    cfg = cm.CalConfig("good", "noise", temperature)
    for f in run["folds"]:
        P = cm.lofo_leaves(run["folds"], cfg, run["s2s"])[f.fold]
        np.testing.assert_allclose(P.sum(1), 1, atol=1e-9)
        assert np.all(P[:, :87][:, ~f.info.sub_mask] == 0)


def test_temperature_apply_zero_columns(run):
    T = cm.Temperature.fit(run["folds"])
    assert T.t_super > 0 and T.t_sub > 0
    f = run["folds"][2]
    ps, pb = T.apply(f.out, f.info)
    assert np.all(ps[:, ~f.info.super_mask] == 0) and np.all(pb[:, ~f.info.sub_mask] == 0)
    np.testing.assert_allclose(pb.sum(1), 1)


def test_temperature_needs_logits(run):
    for f in run["folds"]:
        del f.out["logit_sub"]
    assert not cm.has_logits(run["folds"])
    with pytest.raises(ValueError):
        cm.Temperature.fit(run["folds"])


def test_full_test_leaves(run):
    P, cal = cm.full_test_leaves(run["folds"], run["test"], cm.CalConfig("good", "good"), run["s2s"],
                                 dm.fold_info("full"))
    assert P.shape == (10, 91) and cal.fitted_on == list(range(6))
    np.testing.assert_allclose(P.sum(1), 1)


def test_validation_prior_and_pairs(run):
    pi = cm.validation_prior(run["folds"])
    assert pi.shape == (91,) and pi.sum() == pytest.approx(1) and pi[90] > 0
    assert cm.score_pairs(run["folds"]) == [("good", "good"), ("good", "noise"), ("noise", "good"),
                                             ("noise", "noise")]
