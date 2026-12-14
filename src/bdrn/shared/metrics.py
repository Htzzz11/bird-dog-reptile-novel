"""Official metrics, label-shift simulation and diagnostics: the one scorer every version uses.

Official metrics (competition PDF, section 3a), at both levels:

- ``ce_super``, ``ce_sub``: categorical cross-entropy -log max(q[y], EPS). The official epsilon is
  not published; we use EPS = 1e-7 and say so in the report.
- ``acc_super`` / ``acc_super_seen`` / ``acc_super_unseen``: superclass accuracy over all images,
  images of a known superclass, and images of the novel superclass (true label 3).
- ``acc_sub`` / ``acc_sub_seen`` / ``acc_sub_unseen``: the same for subclasses; "unseen" = true label 87
  (a novel subclass of a known superclass, or any image of the novel superclass).

Accuracies are fractions in [0, 1]; tables multiply by 100.

Label shift (docs/interface.md, section 3): rather than resampling images, each scenario gives every
val image an importance weight so the weighted val set has a target mix of

    group 0: seen subclasses, group 1: novel subclass of a known superclass, group 2: novel superclass

and target class frequencies inside each group. ``dirichlet_weights`` draws random scenarios
(novel fraction capped at 0.8); ``BASELINE_MIX`` is the single scenario the official CLIP baseline
implies for the test set (79% novel subclass, 28% novel superclass).

    from bdrn.shared.metrics import evaluate
    res = evaluate(P, s2s, y_super, y_sub, y_leaf, sub_true)   # P: (N, 91) leaves of one fold's val
    res["dirichlet_mean"]["ce_sub"], res["baseline_mix"]["acc_super"]
"""

from __future__ import annotations

import numpy as np

from bdrn.shared.data import N_SUB, NOVEL_SUB, NOVEL_SUPER, NOVEL_SUPER_LEAF
from bdrn.shared.leaf import decode, marginals

EPS = 1e-7
METRICS = ("ce_super", "ce_sub", "acc_super", "acc_super_seen", "acc_super_unseen",
           "acc_sub", "acc_sub_seen", "acc_sub_unseen")
# (seen, novel subclass of a known superclass, novel superclass). Baseline accuracies give
# 80.42 = 99.14 (1-u) + 32.91 u  ->  u = 0.283 novel superclass, and
# 13.10 = 60.75 (1-v) + 0.24 v   ->  v = 0.787 novel subclass (including novel superclass).
BASELINE_MIX = (0.21, 0.51, 0.28)
N_DRAWS = 200
MAX_NOVEL = 0.8


# ---------------------------------------------------------------- per-image quantities


def per_image(q_super, q_sub, sup_hat, sub_hat, y_super, y_sub) -> dict[str, np.ndarray]:
    """Per-image losses, hits and masks; every official metric is a (weighted) mean of these."""
    y_super, y_sub = np.asarray(y_super), np.asarray(y_sub)
    idx = np.arange(len(y_super))
    return {
        "ce_super": -np.log(np.maximum(np.asarray(q_super)[idx, y_super], EPS)),
        "ce_sub": -np.log(np.maximum(np.asarray(q_sub)[idx, y_sub], EPS)),
        "hit_super": (np.asarray(sup_hat) == y_super).astype(np.float64),
        "hit_sub": (np.asarray(sub_hat) == y_sub).astype(np.float64),
        "unseen_super": (y_super == NOVEL_SUPER).astype(np.float64),
        "unseen_sub": (y_sub == NOVEL_SUB).astype(np.float64),
    }


def aggregate(per: dict[str, np.ndarray], weights=None) -> dict[str, np.ndarray | float]:
    """Weighted official metrics. ``weights`` (N,) gives floats; (R, N) gives arrays of length R.
    A seen/unseen accuracy with no images (zero weight) is NaN."""
    n = len(per["ce_super"])
    W = np.ones(n) if weights is None else np.asarray(weights, dtype=np.float64)
    single = W.ndim == 1
    W = np.atleast_2d(W)

    def mean(x, mask=None):
        m = np.ones(n) if mask is None else mask
        num, den = W @ (x * m), W @ m
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)

    out = {
        "ce_super": mean(per["ce_super"]),
        "ce_sub": mean(per["ce_sub"]),
        "acc_super": mean(per["hit_super"]),
        "acc_super_seen": mean(per["hit_super"], 1 - per["unseen_super"]),
        "acc_super_unseen": mean(per["hit_super"], per["unseen_super"]),
        "acc_sub": mean(per["hit_sub"]),
        "acc_sub_seen": mean(per["hit_sub"], 1 - per["unseen_sub"]),
        "acc_sub_unseen": mean(per["hit_sub"], per["unseen_sub"]),
    }
    return {k: float(v[0]) for k, v in out.items()} if single else out


def official_metrics(q_super, q_sub, sup_hat, sub_hat, y_super, y_sub, weights=None) -> dict:
    return aggregate(per_image(q_super, q_sub, sup_hat, sub_hat, y_super, y_sub), weights)


def leaf_per_image(P, s2s, y_super, y_sub) -> dict[str, np.ndarray]:
    q_super, q_sub = marginals(P, s2s)
    sup_hat, sub_hat = decode(P, s2s)
    return per_image(q_super, q_sub, sup_hat, sub_hat, y_super, y_sub)


def score_leaves(P, s2s, y_super, y_sub, weights=None) -> dict:
    """Official metrics of a leaf distribution P (N, 91), via marginals and top-down decoding."""
    return aggregate(leaf_per_image(P, s2s, y_super, y_sub), weights)


# ---------------------------------------------------------------- label-shift scenarios


def group_of(y_leaf) -> np.ndarray:
    """0 seen, 1 novel subclass of a known superclass, 2 novel superclass."""
    y_leaf = np.asarray(y_leaf)
    return np.where(y_leaf == NOVEL_SUPER_LEAF, 2, np.where(y_leaf >= N_SUB, 1, 0))


def scenario_weights(y_leaf, sub_true, mix, class_mass=None) -> np.ndarray:
    """Importance weights (N,), mean 1, for one scenario.

    mix: (3,) target mass of (seen, novel sub, novel super). class_mass: optional (87,) relative
    mass of each true subclass within its group (default: every class equal). Image weight =
    target mass of its class / number of val images of that class. Groups with target mass but no
    images are dropped and the mix renormalised over the groups present.
    """
    g = group_of(y_leaf)
    sub_true = np.asarray(sub_true)
    mix = np.asarray(mix, dtype=np.float64)
    present = np.array([(g == k).any() for k in range(3)])
    mix = np.where(present, mix, 0.0)
    if mix.sum() <= 0:
        raise ValueError("scenario puts no mass on any group present in the data")
    mix = mix / mix.sum()
    theta = np.ones(N_SUB) if class_mass is None else np.asarray(class_mass, dtype=np.float64)

    w = np.zeros(len(g))
    for k in range(3):
        in_k = g == k
        if not in_k.any() or mix[k] == 0:
            continue
        classes, counts = np.unique(sub_true[in_k], return_counts=True)
        t = theta[classes]
        if t.sum() <= 0:
            raise ValueError(f"group {k}: class_mass is zero for every class present")
        target = mix[k] * t / t.sum()  # target mass per class
        per_img = dict(zip(classes.tolist(), (target / counts).tolist()))
        w[in_k] = [per_img[c] for c in sub_true[in_k].tolist()]
    return w * len(w) / w.sum()


def sample_mixes(n_draws=N_DRAWS, seed=0, max_novel=MAX_NOVEL, group_alpha=(1.0, 1.0, 1.0)) -> np.ndarray:
    """(R, 3) group mixes from Dirichlet(group_alpha), rejected until novel mass <= max_novel."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n_draws:
        m = rng.dirichlet(group_alpha, size=4 * n_draws)
        out.extend(m[m[:, 1] + m[:, 2] <= max_novel + 1e-12])
    return np.array(out[:n_draws])


def dirichlet_weights(y_leaf, sub_true, n_draws=N_DRAWS, seed=0, max_novel=MAX_NOVEL, alpha=1.0,
                      group_alpha=(1.0, 1.0, 1.0)) -> tuple[np.ndarray, np.ndarray]:
    """Random label-shift scenarios: returns (weights (R, N), mixes (R, 3)). Group mixes as in
    ``sample_mixes``; class masses inside every group from Dirichlet(alpha). Same seed, same
    scenarios, so every model is scored on identical draws."""
    mixes = sample_mixes(n_draws, seed, max_novel, group_alpha)
    rng = np.random.default_rng([seed, 1])
    W = np.empty((n_draws, len(y_leaf)))
    for r in range(n_draws):
        W[r] = scenario_weights(y_leaf, sub_true, mixes[r], rng.gamma(alpha, size=N_SUB))
    return W, mixes


def novel_fraction_mix(f: float, super_share: float = BASELINE_MIX[2] / sum(BASELINE_MIX[1:])) -> tuple:
    """Mix with novel fraction f, split between novel sub/super like the baseline scenario."""
    return (1 - f, f * (1 - super_share), f * super_share)


def evaluate(P, s2s, y_super, y_sub, y_leaf, sub_true, n_draws=N_DRAWS, seed=0) -> dict:
    """Score one fold's val leaves under: the raw val mix, the baseline-implied mix, and Dirichlet
    draws. Returns {"raw": {...}, "baseline_mix": {...}, "dirichlet_mean": {...},
    "dirichlet_std": {...}, "dirichlet_draws": {metric: (R,)}}."""
    per = leaf_per_image(P, s2s, y_super, y_sub)
    W, _ = dirichlet_weights(y_leaf, sub_true, n_draws, seed)
    draws = aggregate(per, W)
    return {
        "raw": aggregate(per),
        "baseline_mix": aggregate(per, scenario_weights(y_leaf, sub_true, BASELINE_MIX)),
        "dirichlet_mean": {k: float(np.nanmean(v)) for k, v in draws.items()},
        "dirichlet_std": {k: float(np.nanstd(v)) for k, v in draws.items()},
        "dirichlet_draws": draws,
    }


# ---------------------------------------------------------------- diagnostics


def novelty_auroc(score, is_novel, weights=None) -> float:
    """AUROC of a novelty score (higher = more novel); NaN if only one class is present."""
    from sklearn.metrics import roc_auc_score

    is_novel = np.asarray(is_novel, dtype=bool)
    if is_novel.all() or not is_novel.any():
        return float("nan")
    return float(roc_auc_score(is_novel, score, sample_weight=weights))


def ece(q, y, n_bins=15, weights=None) -> float:
    """Top-label expected calibration error with equal-width confidence bins."""
    q, y = np.asarray(q), np.asarray(y)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=np.float64)
    conf = q.max(1)
    hit = (q.argmax(1) == y).astype(np.float64)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    total = w.sum()
    err = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            wb = w[m].sum()
            err += wb / total * abs(np.average(hit[m], weights=w[m]) - np.average(conf[m], weights=w[m]))
    return float(err)


def constant_leaves(pi, n: int) -> np.ndarray:
    """Prior-only predictor: every image gets the same leaf distribution pi (91,)."""
    pi = np.asarray(pi, dtype=np.float64)
    if pi.shape != (91,) or (pi < 0).any() or abs(pi.sum() - 1) > 1e-6:
        raise ValueError("pi must be a (91,) probability vector")
    return np.tile(pi / pi.sum(), (n, 1))
