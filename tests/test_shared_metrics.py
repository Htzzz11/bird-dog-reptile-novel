import numpy as np
import pytest

from bdrn.shared import metrics as mm
from bdrn.shared.leaf import compose

S2S = np.arange(87) % 3


def toy_val(rng, n_per_class=5):
    """A fold-like val set: known supers 0,1; subclasses of super 0 split known/held out;
    super 2 held out entirely. Returns true sub, super, y_super, y_sub, y_leaf."""
    subs = np.arange(87)
    sub = np.repeat(subs, n_per_class)
    sup = S2S[sub]
    held_subs = set(subs[(S2S == 0)][:10].tolist()) | set(subs[(S2S == 1)][:10].tolist())
    nov_super = sup == 2
    nov_sub = np.isin(sub, list(held_subs)) & ~nov_super
    y_super = np.where(nov_super, 3, sup)
    y_sub = np.where(nov_super | nov_sub, 87, sub)
    y_leaf = np.where(nov_super, 90, np.where(nov_sub, 87 + sup, sub))
    return sub, sup, y_super, y_sub, y_leaf


def onehot(y, k):
    return np.eye(k)[y]


def test_perfect_and_eps():
    y_super = np.array([0, 3, 1])
    y_sub = np.array([5, 87, 87])
    m = mm.official_metrics(onehot(y_super, 4), onehot(y_sub, 88), y_super, y_sub, y_super, y_sub)
    assert m["ce_super"] == pytest.approx(0) and m["ce_sub"] == pytest.approx(0)
    assert all(m[k] == 1 for k in mm.METRICS if k.startswith("acc"))
    wrong = mm.official_metrics(onehot([1, 0, 0], 4), onehot([0, 0, 0], 88), [1, 0, 0], [0, 0, 0], y_super, y_sub)
    assert wrong["ce_super"] == pytest.approx(-np.log(1e-7))
    assert wrong["acc_super"] == 0


def test_seen_unseen_split():
    y_super = np.array([0, 0, 3, 3])
    pred = np.array([0, 1, 3, 0])
    m = mm.official_metrics(onehot(pred, 4), onehot([87] * 4, 88), pred, [87] * 4, y_super, [87] * 4)
    assert m["acc_super"] == 0.5 and m["acc_super_seen"] == 0.5 and m["acc_super_unseen"] == 0.5
    assert m["acc_sub_unseen"] == 1 and np.isnan(m["acc_sub_seen"])


def test_weights():
    rng = np.random.default_rng(0)
    n = 40
    y = rng.integers(0, 4, n)
    q = rng.dirichlet(np.ones(4), n)
    per = mm.per_image(q, onehot(np.full(n, 87), 88), q.argmax(1), np.full(n, 87), y, np.full(n, 87))
    assert mm.aggregate(per, np.ones(n)) == pytest.approx(mm.aggregate(per), nan_ok=True)
    w = rng.random(n)
    single = mm.aggregate(per, w)
    batch = mm.aggregate(per, np.stack([w, np.ones(n)]))
    assert batch["ce_super"][0] == pytest.approx(single["ce_super"])
    assert single["ce_super"] == pytest.approx(np.average(per["ce_super"], weights=w))


def test_scenario_weights_hit_target_mix():
    sub, sup, y_super, y_sub, y_leaf = toy_val(np.random.default_rng(0))
    sub = sub.copy()
    # make class counts uneven so the weights have something to correct
    keep = np.ones(len(sub), bool)
    keep[::7] = False
    sub, y_leaf = sub[keep], y_leaf[keep]
    w = mm.scenario_weights(y_leaf, sub, mm.BASELINE_MIX)
    assert w.mean() == pytest.approx(1)
    g = mm.group_of(y_leaf)
    mass = np.array([w[g == k].sum() for k in range(3)]) / w.sum()
    np.testing.assert_allclose(mass, mm.BASELINE_MIX, atol=1e-12)
    # equal class mass within the seen group
    seen = g == 0
    per_class = [w[seen & (sub == c)].sum() for c in np.unique(sub[seen])]
    np.testing.assert_allclose(per_class, per_class[0])


def test_scenario_drops_missing_groups():
    y_leaf = np.array([0, 1, 87])
    w = mm.scenario_weights(y_leaf, np.array([0, 1, 9]), (0.2, 0.3, 0.5))  # no novel-super images
    g = mm.group_of(y_leaf)
    assert w[g == 0].sum() / w.sum() == pytest.approx(0.4)


def test_dirichlet_draws():
    sub, sup, y_super, y_sub, y_leaf = toy_val(np.random.default_rng(0))
    W, mixes = mm.dirichlet_weights(y_leaf, sub, n_draws=50, seed=3)
    assert W.shape == (50, len(sub)) and np.allclose(W.mean(1), 1)
    assert (mixes[:, 1] + mixes[:, 2] <= 0.8 + 1e-9).all()
    g = mm.group_of(y_leaf)
    np.testing.assert_allclose(W[:, g == 2].sum(1) / W.sum(1), mixes[:, 2], atol=1e-9)
    W2, _ = mm.dirichlet_weights(y_leaf, sub, n_draws=50, seed=3)
    np.testing.assert_array_equal(W, W2)


def test_evaluate_and_baseline_reproduction():
    """A model with the baseline's seen/unseen accuracies scores the baseline's overall
    accuracies under BASELINE_MIX (which is how the mix was derived)."""
    rng = np.random.default_rng(1)
    sub, sup, y_super, y_sub, y_leaf = toy_val(rng, n_per_class=40)
    n = len(sub)
    P = compose(np.full((n, 3), 1 / 3), np.full((n, 87), 1 / 87), np.full(n, 0.3), np.full((n, 3), 0.5), S2S)
    res = mm.evaluate(P, S2S, y_super, y_sub, y_leaf, sub, n_draws=20)
    assert set(res) == {"raw", "baseline_mix", "dirichlet_mean", "dirichlet_std", "dirichlet_draws"}
    assert set(res["raw"]) == set(mm.METRICS)
    assert res["dirichlet_draws"]["ce_sub"].shape == (20,)

    w = mm.scenario_weights(y_leaf, sub, mm.BASELINE_MIX)
    hit_super = np.where(y_super == 3, rng.random(n) < 0.3291, rng.random(n) < 0.9914)
    unseen = (y_super == 3).astype(float)
    seen_acc = np.average(hit_super, weights=w * (1 - unseen))
    unseen_acc = np.average(hit_super, weights=w * unseen)
    overall = np.average(hit_super, weights=w)
    assert overall == pytest.approx(0.72 * seen_acc + 0.28 * unseen_acc)


def test_novel_fraction_mix():
    m = mm.novel_fraction_mix(0.79)
    assert sum(m) == pytest.approx(1)
    np.testing.assert_allclose(m, mm.BASELINE_MIX, atol=1e-9)


def test_auroc_and_ece():
    assert mm.novelty_auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert np.isnan(mm.novelty_auroc([0.1, 0.2], [1, 1]))
    q = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert mm.ece(q, [0, 1]) == 0
    assert mm.ece(np.array([[0.9, 0.1]] * 10), [1] * 10) == pytest.approx(0.9)


def test_constant_leaves():
    pi = np.full(91, 1 / 91)
    assert mm.constant_leaves(pi, 4).shape == (4, 91)
    with pytest.raises(ValueError):
        mm.constant_leaves(np.ones(91), 2)
