"""V0 linear probe on frozen CLIP ViT-B/32 features.

    uv run python -m bdrn.v0_baseline.linear

For every fold (and ``full`` for the test file): standardise the cached image features, fit a
multinomial logistic regression over the fold's known subclasses on the fold's train images only,
with C chosen by stratified 3-fold cross-validated log loss on those same train images. Nothing
from the fold's val set is used, so the val outputs stay clean for calibration.

``logit_sub`` is the regression's decision function (softmax of it is ``predict_proba``);
``p_super``, ``logit_super`` and the base novelty scores come from ``bdrn.v0_baseline.heads``.
Two extra similarity scores:

- ``maxcos``: minus the max cosine to the known subclass prompts (template ``ensemble``, as the
  zero-shot head);
- ``protocos``: minus the max cosine to the normalised mean train feature of each known subclass.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np

from bdrn.shared import data as dm
from bdrn.shared import outputs as om
from bdrn.v0_baseline import features as fe
from bdrn.v0_baseline.heads import BASE_SCORES, build_arrays
from bdrn.v0_baseline.zeroshot import text_embeddings

MODEL = "clip_b32_linear"
OWNER = "Tianzhi Hou"
C_GRID = (0.03, 0.1, 0.3, 1.0, 3.0)
CV_FOLDS = 3
SEED = 0
TEMPLATE = "ensemble"
SCORES = BASE_SCORES + ("maxcos", "protocos")


def _pipeline(C: float):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def choose_c(X: np.ndarray, y: np.ndarray, grid=C_GRID, cv_folds: int = CV_FOLDS, seed: int = SEED):
    """(best C, {C: mean CV log loss}) by stratified k-fold on (X, y)."""
    from sklearn.model_selection import StratifiedKFold, cross_val_score

    k = min(cv_folds, int(np.bincount(y)[np.unique(y)].min())) if len(y) else 0
    if k < 2:  # too few images per class to cross-validate: middle of the grid
        return float(grid[len(grid) // 2]), {}
    cv = StratifiedKFold(k, shuffle=True, random_state=seed)
    losses = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for C in grid:
            losses[C] = -cross_val_score(_pipeline(C), X, y, cv=cv, scoring="neg_log_loss").mean()
    return min(losses, key=losses.get), losses


def fit_fold(info: dm.FoldInfo, folds_path=None, grid=C_GRID):
    """(fitted pipeline, C, cv losses, prototypes (87, D) with zero rows for unknown subclasses)."""
    tr = dm.load_split(info.fold, "train", with_images=False, folds_path=folds_path)
    X = fe.image_features(tr.image, kind="train")
    y = tr.sub
    unknown = set(np.unique(y).tolist()) - set(info.known_subs)
    if unknown:
        raise ValueError(f"fold {info.fold}: train images of untrained subclasses {sorted(unknown)[:5]}")
    C, losses = choose_c(X, y, grid)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = _pipeline(C).fit(X, y)
    protos = np.zeros((dm.N_SUB, X.shape[1]))
    for c in info.known_subs:
        m = X[y == c].mean(0)
        protos[c] = m / np.linalg.norm(m)
    return model, C, losses, protos


def predict(model, protos: np.ndarray, T: np.ndarray, X: np.ndarray, info: dm.FoldInfo, s2s: np.ndarray) -> dict:
    logit = np.zeros((len(X), dm.N_SUB))
    classes = model.classes_
    if not np.array_equal(np.sort(classes), np.sort(np.asarray(info.known_subs))):
        raise ValueError(f"fold {info.fold}: model classes differ from the fold's known subclasses")
    logit[:, classes] = model.decision_function(X)
    X64 = X.astype(np.float64)
    sims = {"maxcos": X64 @ T.T.astype(np.float64), "protocos": X64 @ protos.T}
    return build_arrays(logit, info, s2s, sims)


def run(folds=dm.FOLDS, test: bool = True, root: Path | None = None, folds_path=None, grid=C_GRID) -> Path:
    T, _ = text_embeddings(TEMPLATE)
    s2s = dm.sub_to_super()
    run_dir = om.new_run_dir(MODEL, root)
    chosen = {}
    jobs = [(f, "val") for f in folds] + ([("full", "test")] if test else [])
    for fold, split in jobs:
        info = dm.fold_info(fold, folds_path)
        model, C, losses, protos = fit_fold(info, folds_path, grid)
        chosen[str(fold)] = {"C": C, "cv_logloss": {str(c): round(v, 4) for c, v in losses.items()}}
        names = dm.split_names(fold, split, folds_path)
        X = fe.image_features(names, kind="test" if split == "test" else "train")
        om.write_output(run_dir / om.output_filename(fold), names, **predict(model, protos, T, X, info, s2s))

    om.write_meta(
        run_dir,
        model=MODEL,
        owner=OWNER,
        backbone=f"{fe.MODEL} ({fe.PRETRAINED}), frozen",
        hyperparameters={"classifier": "StandardScaler + multinomial LogisticRegression (lbfgs)",
                         "C_grid": list(grid), "cv_folds": CV_FOLDS, "selection": "CV log loss on fold train",
                         "per_fold": chosen, "maxcos_template": TEMPLATE, "p_super": "block sums of p_sub"},
        seed=SEED,
        folds=list(folds),
        novelty_scores={"super": list(SCORES), "sub": list(SCORES)},
        note="Linear probe on frozen CLIP features; fit on each fold's train images only.",
    )
    return run_dir


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", nargs="*", type=int, default=list(dm.FOLDS))
    ap.add_argument("--no-test", action="store_true", help="skip full_test.npz")
    a = ap.parse_args(argv)
    run_dir = run(a.folds, not a.no_test)
    report = om.validate_run(run_dir)
    problems = {k: v for k, v in report.items() if v}
    meta = json.loads((run_dir / "meta.json").read_text())
    print(json.dumps({"run": str(run_dir), "C": {f: v["C"] for f, v in meta["hyperparameters"]["per_fold"].items()},
                      "problems": problems}, indent=1))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
