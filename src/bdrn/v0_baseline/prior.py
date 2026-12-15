"""V0 prior-only predictor: every image of a fold gets the same leaf distribution.

    uv run python -m bdrn.v0_baseline.prior        # writes results/tables/scores/prior_only__folds.csv

It shows how much of a score comes from knowing the class mix alone, and is the cross-entropy any
model has to beat. No output files are written: the leaves are built here and scored with
``bdrn.shared.scoring.score_fold_leaves`` under the same scenarios as every model.

Folds know different classes, so one global 91-leaf prior cannot be reused. The prior of fold f is
built from three group masses (seen, novel subclass, novel superclass), spread equally over the
fold's valid leaves of each group (the known subclasses; one novel-subclass leaf per known
superclass; the novel-superclass leaf), the way the label-shift scenarios spread mass:

- ``prior_uniform``: every valid leaf equally likely;
- ``prior_val``: group masses = the pooled group frequencies of the *other* folds' val sets
  (leave-one-fold-out, like the calibration of the models);
- ``prior_baseline``: group masses = the baseline-implied mix (21% / 51% / 28%), i.e. knowing the
  test set's novel fraction. Under the ``baseline_mix`` scenario this is the best constant predictor.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from bdrn.shared import data as dm
from bdrn.shared import metrics as mm
from bdrn.shared.outputs import FoldOutput
from bdrn.shared.scoring import default_out_dir, score_fold_leaves

VARIANTS = ("prior_uniform", "prior_val", "prior_baseline")


def fold_labels(folds=dm.FOLDS, folds_path=None) -> list[FoldOutput]:
    """Each fold's val labels and targets, in the shape the scorer expects (no model output)."""
    res = []
    for f in folds:
        info = dm.fold_info(f, folds_path)
        lab = dm.load_split(f, "val", with_images=False, folds_path=folds_path)
        res.append(FoldOutput(f, info, {}, lab.super, lab.sub, *dm.targets(info, lab.super, lab.sub)))
    return res


def fold_prior(info: dm.FoldInfo, group_mass) -> np.ndarray:
    """pi (91,) for a fold from (seen, novel sub, novel super) masses, equal within each group.
    Groups the fold cannot have (no held-out superclass) get no mass; the rest is renormalised."""
    leaves = [
        list(info.known_subs),
        [dm.N_SUB + k for k in info.known_supers],
        [dm.NOVEL_SUPER_LEAF] if info.held_out_super is not None else [],
    ]
    mass = np.array([m if lv else 0.0 for m, lv in zip(group_mass, leaves)], dtype=np.float64)
    if mass.sum() <= 0:
        raise ValueError("no mass on any group the fold has")
    mass /= mass.sum()
    pi = np.zeros(dm.N_LEAF)
    for m, lv in zip(mass, leaves):
        if lv:
            pi[lv] = m / len(lv)
    return pi


def group_counts(folds: list[FoldOutput]) -> np.ndarray:
    return np.bincount(np.concatenate([mm.group_of(f.y_leaf) for f in folds]), minlength=3).astype(np.float64)


def variant_masses(variant: str, fold: FoldOutput, folds: list[FoldOutput]) -> np.ndarray:
    if variant == "prior_uniform":
        info = fold.info
        return np.array([len(info.known_subs), len(info.known_supers), info.held_out_super is not None], float)
    if variant == "prior_val":
        rest = [g for g in folds if g.fold != fold.fold]
        if not rest:
            raise ValueError("prior_val needs at least 2 folds")
        return group_counts(rest)
    if variant == "prior_baseline":
        return np.array(mm.BASELINE_MIX)
    raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")


def prior_leaves(variant: str, folds: list[FoldOutput]) -> dict[int, np.ndarray]:
    return {f.fold: mm.constant_leaves(fold_prior(f.info, variant_masses(variant, f, folds)), len(f))
            for f in folds}


def score_priors(folds=dm.FOLDS, n_draws=mm.N_DRAWS, seed=0, folds_path=None, variants=VARIANTS) -> pd.DataFrame:
    fl = fold_labels(folds, folds_path)
    s2s = dm.sub_to_super()
    rows = []
    for v in variants:
        head = {"model": v, "run": "folds", "super_score": "-", "sub_score": "-", "temperature": False,
                "n_folds": len(fl), "auroc_super": np.nan, "auroc_sub": np.nan}
        rows += [{**head, **r} for r in score_fold_leaves(fl, prior_leaves(v, fl), s2s, n_draws, seed)]
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", nargs="*", type=int, default=list(dm.FOLDS))
    ap.add_argument("--draws", type=int, default=mm.N_DRAWS)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    df = score_priors(a.folds, a.draws, a.seed)
    out = default_out_dir() / "prior_only__folds.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, float_format="%.4f")
    cols = ["model", "scenario", "ce_super", "ce_sub", "acc_super", "acc_super_seen", "acc_super_unseen",
            "acc_sub", "acc_sub_seen", "acc_sub_unseen"]
    with pd.option_context("display.width", 250, "display.precision", 3):
        print(df[cols].to_string(index=False))
    print(json.dumps({"csv": str(out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
