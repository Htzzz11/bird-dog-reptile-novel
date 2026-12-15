"""Calibration: raw novelty scores -> g0, gk (Platt), optional temperature scaling, leaves.

Every model is calibrated the same way, centrally, from its fold val outputs:

- **g0** = p(novel superclass | x): 1-D logistic regression (Platt) of ``nov_super__<s>`` on
  "image is from the fold's held-out superclass", fitted on all val images.
- **gk** = p(novel subclass | x, k), one Platt map per superclass k: column k of ``nov_sub__<b>`` on
  "subclass is held out", fitted on the val images whose true superclass is k and known in the fold.
- **Temperature** (optional, models with logits): one T per head minimising the NLL of the
  closed-set softmax on seen val images (superclass head: images of a known superclass; subclass
  head: images of a known subclass), softmax over each fold's known classes only. It *replaces*
  p_super/p_sub with softmax(logit / T), so leave it off for models whose probabilities are averages
  over samples (MC dropout, deep ensembles) or that are already temperature-scaled.

Two ways to fit:

- ``lofo_leaves``: fold f is calibrated on the *other* folds' val images (leave one fold out), so no
  fold is scored with a map fitted on its own labels. Use for every number we report.
- ``full_test_leaves``: fitted on all folds, applied to ``full_test.npz``. Use for submissions.

Scores of different folds' models are pooled as they are; the full model is assumed to produce
scores on the same scale as the fold models (a stated limitation).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax

from bdrn.shared.data import N_LEAF, N_SUB, N_SUPER, NOVEL_SUB, NOVEL_SUPER, FoldInfo
from bdrn.shared.leaf import compose
from bdrn.shared.outputs import NOV_SUB, NOV_SUPER, FoldOutput

PLATT_C = 100.0  # same as bdrn.v1_supervised.evaluate, so the pooled val numbers match V1/V3
T_BOUNDS = (0.01, 100.0)


# ---------------------------------------------------------------- Platt scaling


@dataclass
class Platt:
    """p = sigmoid(a * (x - mu) / sd + b). With a single class in the fit data, p = its rate."""

    a: float = 0.0
    b: float = 0.0
    mu: float = 0.0
    sd: float = 1.0
    const: float | None = None

    @classmethod
    def fit(cls, x, y, sample_weight=None) -> "Platt":
        from sklearn.linear_model import LogisticRegression

        x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=int)
        if len(y) == 0:
            return cls(const=0.5)
        if y.min() == y.max():
            return cls(const=float(y[0]))
        mu, sd = float(x.mean()), float(x.std()) + 1e-9
        lr = LogisticRegression(C=PLATT_C).fit(((x - mu) / sd)[:, None], y, sample_weight=sample_weight)
        return cls(a=float(lr.coef_[0, 0]), b=float(lr.intercept_[0]), mu=mu, sd=sd)

    def __call__(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if self.const is not None:
            return np.full(x.shape, self.const)
        z = self.a * (x - self.mu) / self.sd + self.b
        return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


@dataclass
class NoveltyCalibrator:
    super_score: str
    sub_score: str
    g0: Platt
    gk: list[Platt]

    @classmethod
    def fit(cls, folds: list[FoldOutput], super_score: str, sub_score: str) -> "NoveltyCalibrator":
        xs = np.concatenate([f.out[NOV_SUPER + super_score] for f in folds])
        ys = np.concatenate([f.y_super == NOVEL_SUPER for f in folds])
        gk = []
        for k in range(N_SUPER):
            xb, yb = [], []
            for f in folds:
                if k not in f.info.known_supers:
                    continue
                m = f.sup == k  # true superclass k, known in this fold
                xb.append(f.out[NOV_SUB + sub_score][m, k])
                yb.append(f.y_sub[m] == NOVEL_SUB)
            gk.append(Platt.fit(np.concatenate(xb), np.concatenate(yb)) if xb else Platt(const=0.5))
        return cls(super_score, sub_score, Platt.fit(xs, ys), gk)

    def apply(self, out: dict) -> tuple[np.ndarray, np.ndarray]:
        g0 = self.g0(out[NOV_SUPER + self.super_score])
        s = out[NOV_SUB + self.sub_score]
        gk = np.stack([self.gk[k](s[:, k]) for k in range(N_SUPER)], axis=1)
        return g0, gk


# ---------------------------------------------------------------- temperature scaling


def _nll(log_t: float, items) -> float:
    t = np.exp(log_t)
    total, n = 0.0, 0
    for logits, y in items:
        lp = log_softmax(logits / t, axis=1)
        total -= lp[np.arange(len(y)), y].sum()
        n += len(y)
    return total / max(n, 1)


def fit_temperature(items) -> float:
    """items: list of (logits over known classes (N, K), target column index (N,)). Returns T."""
    items = [(np.asarray(lg, dtype=np.float64), np.asarray(y)) for lg, y in items if len(y)]
    if not items:
        return 1.0
    res = minimize_scalar(_nll, bounds=tuple(np.log(T_BOUNDS)), args=(items,), method="bounded")
    return float(np.exp(res.x))


def _known_cols(info: FoldInfo, level: str) -> np.ndarray:
    return np.flatnonzero(info.super_mask if level == "super" else info.sub_mask)


def _temperature_items(folds: list[FoldOutput], level: str):
    items = []
    for f in folds:
        cols = _known_cols(f.info, level)
        if level == "super":
            m, y = f.y_super != NOVEL_SUPER, f.y_super
        else:
            m, y = f.y_sub != NOVEL_SUB, f.y_sub
        col_of = {c: i for i, c in enumerate(cols.tolist())}
        items.append((f.out[f"logit_{level}"][m][:, cols], np.array([col_of[c] for c in y[m].tolist()])))
    return items


@dataclass
class Temperature:
    t_super: float = 1.0
    t_sub: float = 1.0

    @classmethod
    def fit(cls, folds: list[FoldOutput]) -> "Temperature":
        missing = [f.fold for f in folds if "logit_super" not in f.out or "logit_sub" not in f.out]
        if missing:
            raise ValueError(f"temperature scaling needs logit_super and logit_sub (missing in folds {missing})")
        return cls(fit_temperature(_temperature_items(folds, "super")),
                   fit_temperature(_temperature_items(folds, "sub")))

    def apply(self, out: dict, info: FoldInfo) -> tuple[np.ndarray, np.ndarray]:
        """Closed-set probabilities from tempered logits (softmax over the known classes only)."""
        res = []
        for level, t, width in (("super", self.t_super, N_SUPER), ("sub", self.t_sub, N_SUB)):
            cols = _known_cols(info, level)
            p = np.zeros((len(out["image"]), width))
            p[:, cols] = softmax(out[f"logit_{level}"][:, cols].astype(np.float64) / t, axis=1)
            res.append(p)
        return res[0], res[1]


# ---------------------------------------------------------------- full pipeline


@dataclass(frozen=True)
class CalConfig:
    super_score: str
    sub_score: str
    temperature: bool = False

    @property
    def name(self) -> str:
        return f"{self.super_score}/{self.sub_score}" + ("/T" if self.temperature else "")


@dataclass
class Calibration:
    config: CalConfig
    novelty: NoveltyCalibrator
    temperature: Temperature | None = None
    fitted_on: list = field(default_factory=list)

    @classmethod
    def fit(cls, folds: list[FoldOutput], config: CalConfig) -> "Calibration":
        return cls(
            config,
            NoveltyCalibrator.fit(folds, config.super_score, config.sub_score),
            Temperature.fit(folds) if config.temperature else None,
            [f.fold for f in folds],
        )

    def leaves(self, out: dict, info: FoldInfo, s2s) -> np.ndarray:
        """P (N, 91) for one output file of a model trained on ``info``'s classes."""
        if self.temperature is not None:
            p_super, p_sub = self.temperature.apply(out, info)
        else:
            p_super = out["p_super"].astype(np.float64)
            p_sub = out["p_sub"].astype(np.float64)
        g0, gk = self.novelty.apply(out)
        return compose(p_super, p_sub, g0, gk, s2s)


def lofo_leaves(folds: list[FoldOutput], config: CalConfig, s2s) -> dict[int, np.ndarray]:
    """{fold: P (N, 91)} with fold f calibrated on all other folds (needs at least 2 folds)."""
    if len(folds) < 2:
        raise ValueError("leave-one-fold-out calibration needs at least 2 folds")
    res = {}
    for f in folds:
        cal = Calibration.fit([g for g in folds if g.fold != f.fold], config)
        res[f.fold] = cal.leaves(f.out, f.info, s2s)
    return res


def full_test_leaves(folds: list[FoldOutput], test_out: dict, config: CalConfig, s2s, full_info: FoldInfo):
    """P (N_test, 91) for ``full_test.npz``, calibrated on all folds. Returns (P, Calibration)."""
    cal = Calibration.fit(folds, config)
    return cal.leaves(test_out, full_info, s2s), cal


def validation_prior(folds: list[FoldOutput]) -> np.ndarray:
    """pi_v (91,): leaf frequencies of the pooled fold val sets, the mix Platt is fitted at."""
    counts = np.bincount(np.concatenate([f.y_leaf for f in folds]), minlength=N_LEAF).astype(np.float64)
    return counts / counts.sum()


def score_pairs(folds: list[FoldOutput]) -> list[tuple[str, str]]:
    """Every (superclass score, subclass score) pair present in all folds."""
    from bdrn.shared.outputs import novelty_names

    sup = set.intersection(*(set(novelty_names(f.out)[0]) for f in folds))
    sub = set.intersection(*(set(novelty_names(f.out)[1]) for f in folds))
    return [(s, b) for s in sorted(sup) for b in sorted(sub)]


def has_logits(folds: list[FoldOutput]) -> bool:
    return all("logit_super" in f.out and "logit_sub" in f.out for f in folds)


__all__ = ["Platt", "NoveltyCalibrator", "fit_temperature", "Temperature", "CalConfig", "Calibration",
           "lofo_leaves", "full_test_leaves", "validation_prior", "score_pairs", "has_logits"]
