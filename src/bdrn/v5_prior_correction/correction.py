"""Non-transductive prior correction of calibrated leaf probabilities.

Calibrated leaves P(l | x) carry the mix of the val images the calibration was fitted on (Platt
learns its base rates there): about half novel superclass, and most images of a known superclass
from a held-out subclass. The test mix differs. We may not estimate it from the test images (each
test image is predicted on its own), so a fixed target prior pi_t is chosen on the folds and every
image is corrected independently:

    p_t(l | x)  proportional to  (pi_t(l) / pi_v(l)) ** alpha  *  P(l | x)

Priors here are three group masses, (seen, novel subclass, novel superclass), spread equally over
each fold's leaves of that group (as the label-shift scenarios and the V0 prior-only rows do), so
the ratio is constant within a group and the correction is one weight per group.

pi_v = the group frequencies of the val images the calibration was fitted on: the other folds for a
fold's leave-one-fold-out leaves, all folds for the test file.

Target priors compared (``bdrn.v5_prior_correction.run``):

- A: none (pi_t = pi_v);
- B: fold-optimised: (novel-superclass mass, novel-subclass mass, alpha) on a grid, minimising the
  mean superclass + subclass CE over the Dirichlet label-shift draws of the folds; reported
  leave-one-fold-out (fold f scored with the setting chosen on the other folds);
- C: the baseline-implied mix (21% / 51% / 28%), alpha = 1. It comes from the published baseline
  numbers, not from test images, but is information about the test set: check with the mentor
  before using it for a final submission.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd

from bdrn.shared import data as dm
from bdrn.shared import metrics as mm
from bdrn.shared.outputs import FoldOutput

GROUPS = ("seen", "novel_sub", "novel_super")
GROUP_OF_LEAF = np.concatenate([np.zeros(dm.N_SUB, int), np.ones(dm.N_SUPER, int), [2]])  # (91,)

M0_GRID = tuple(np.round(np.arange(0.05, 0.651, 0.05), 3))  # novel-superclass mass
M1_GRID = tuple(np.round(np.arange(0.05, 0.851, 0.05), 3))  # novel-subclass mass
ALPHA_GRID = (0.25, 0.5, 0.75, 1.0)


def group_masses(folds: list[FoldOutput]) -> np.ndarray:
    """(3,) pooled group frequencies (seen, novel sub, novel super) of the folds' val images."""
    counts = np.bincount(np.concatenate([mm.group_of(f.y_leaf) for f in folds]), minlength=3).astype(float)
    return counts / counts.sum()


def group_weights(pi_t, pi_v, alpha: float) -> np.ndarray:
    pi_t, pi_v = np.asarray(pi_t, float), np.asarray(pi_v, float)
    if pi_t.shape != (3,) or pi_v.shape != (3,) or (pi_t < 0).any() or (pi_v <= 0).any():
        raise ValueError("pi_t, pi_v: (3,) group masses, pi_v > 0")
    return (pi_t / pi_v) ** alpha


def correct(P: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Multiply every leaf by its group's weight and renormalise each row."""
    Q = np.asarray(P, float) * np.asarray(w, float)[GROUP_OF_LEAF]
    s = Q.sum(1, keepdims=True)
    if (s <= 0).any():
        raise ValueError("a row has no mass left after correction")
    return Q / s


@dataclass(frozen=True)
class Prior:
    """A target prior: group masses (seen, novel sub, novel super) and the strength alpha."""

    pi_t: tuple[float, float, float]
    alpha: float = 1.0
    name: str = ""

    def apply(self, P: np.ndarray, pi_v) -> np.ndarray:
        return correct(P, group_weights(self.pi_t, pi_v, self.alpha))

    @classmethod
    def from_masses(cls, m0: float, m1: float, alpha: float, name: str = "") -> "Prior":
        """m0 = novel-superclass mass, m1 = novel-subclass mass."""
        return cls((round(1 - m0 - m1, 6), m1, m0), alpha, name)


BASELINE = Prior(tuple(mm.BASELINE_MIX), 1.0, "C_baseline_mix")


def grid(m0s=M0_GRID, m1s=M1_GRID, alphas=ALPHA_GRID, min_seen: float = 0.05) -> list[Prior]:
    return [Prior.from_masses(m0, m1, a) for m0, m1, a in product(m0s, m1s, alphas) if 1 - m0 - m1 >= min_seen]


def calibration_masses(folds: list[FoldOutput]) -> dict[int, np.ndarray]:
    """pi_v for each fold's leave-one-fold-out leaves: the group mix of the other folds."""
    return {f.fold: group_masses([g for g in folds if g.fold != f.fold]) for f in folds}


def sweep(folds: list[FoldOutput], leaves: dict, s2s, priors: list[Prior], n_draws=mm.N_DRAWS,
          seed=0) -> pd.DataFrame:
    """Every prior on every fold: mean metrics over the fold's Dirichlet draws and under the
    baseline mix. Rows: (prior index, fold, scenario) with the official metrics."""
    pv = calibration_masses(folds)
    rows = []
    for f in folds:
        W, _ = mm.dirichlet_weights(f.y_leaf, f.sub, n_draws, seed=seed)
        wb = mm.scenario_weights(f.y_leaf, f.sub, mm.BASELINE_MIX)
        for i, pr in enumerate(priors):
            per = mm.leaf_per_image(pr.apply(leaves[f.fold], pv[f.fold]), s2s, f.y_super, f.y_sub)
            d = mm.aggregate(per, W)
            rows.append({"prior": i, "fold": f.fold, "scenario": "dirichlet",
                         **{m: float(np.nanmean(d[m])) for m in mm.METRICS}})
            rows.append({"prior": i, "fold": f.fold, "scenario": "baseline_mix", **mm.aggregate(per, wb)})
    return pd.DataFrame(rows)


def objective(table: pd.DataFrame, scenario: str = "dirichlet") -> pd.DataFrame:
    """(prior x fold) matrix of superclass + subclass CE."""
    t = table[table.scenario == scenario]
    return t.assign(obj=t.ce_super + t.ce_sub).pivot(index="prior", columns="fold", values="obj")


def select(table: pd.DataFrame, exclude_fold=None, scenario: str = "dirichlet") -> int:
    """Index of the prior with the lowest mean objective over the folds (except ``exclude_fold``)."""
    obj = objective(table, scenario)
    cols = [c for c in obj.columns if c != exclude_fold]
    return int(obj[cols].mean(axis=1).idxmin())


def lofo_choice(table: pd.DataFrame, scenario: str = "dirichlet") -> dict[int, int]:
    """{fold: prior index chosen on the other folds}."""
    return {f: select(table, exclude_fold=f, scenario=scenario) for f in sorted(table.fold.unique())}


__all__ = ["GROUPS", "GROUP_OF_LEAF", "group_masses", "group_weights", "correct", "Prior", "BASELINE", "grid",
           "calibration_masses", "sweep", "objective", "select", "lofo_choice"]
