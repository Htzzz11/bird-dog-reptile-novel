"""V0 zero-shot CLIP ViT-B/32 head: nothing is fitted, so no fold can leak.

    uv run python -m bdrn.v0_baseline.zeroshot                     # template 'photo'
    uv run python -m bdrn.v0_baseline.zeroshot --template ensemble

For a fold with known subclasses K (and known superclasses = their parents):

- ``logit_sub[:, c] = scale * cos(image, prompt_c)`` for c in K, 0 elsewhere; ``p_sub`` = softmax
  over K.
- ``p_super[:, k]`` = the sum of ``p_sub`` over the known subclasses of k (more accurate than the
  three superclass prompts: 99.9% vs 99.0% on train). ``logit_super[:, k]`` = logsumexp of the
  subclass logits of k, so ``softmax(logit_super) == p_super`` and temperature scaling stays
  consistent.

Novelty scores (raw, higher = more novel), each for the superclass level and, per known superclass
k, for the subclass level using only the subclasses of k:

- ``msp``: minus the max probability (p_super; p(c | k));
- ``entropy``: entropy of p_super; of p(c | k);
- ``maxcos``: minus the max cosine to a known subclass prompt (all of K; those of k);
- ``energy``: minus logsumexp of the logits (all of K; those of k).

Templates come from ``bdrn.v0_baseline.features.TEMPLATES``; ``ensemble`` averages the normalised
text embeddings of all of them. The model name is ``clip_b32_zeroshot_<template>``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp, softmax

from bdrn.shared import data as dm
from bdrn.shared import outputs as om
from bdrn.v0_baseline import features as fe

SCORES = ("msp", "entropy", "maxcos", "energy")
OWNER = "Tianzhi Hou"


def text_embeddings(template: str) -> tuple[np.ndarray, float]:
    """(87, D) normalised subclass prompt embeddings and CLIP's logit scale."""
    names = list(fe.TEMPLATES) if template == "ensemble" else [template]
    subs, scale = [], None
    for t in names:
        sub, _, scale = fe.text_features(t)
        subs.append(sub)
    T = np.mean(subs, axis=0)
    return T / np.linalg.norm(T, axis=1, keepdims=True), scale


def _entropy(p: np.ndarray) -> np.ndarray:
    return -(p * np.log(np.clip(p, 1e-12, None))).sum(1)


def predict(X: np.ndarray, T: np.ndarray, scale: float, info: dm.FoldInfo, s2s: np.ndarray) -> dict:
    """All output arrays (except ``image``) for features X (N, D) under fold ``info``."""
    n = len(X)
    known = info.sub_mask
    cos = X.astype(np.float64) @ T.T.astype(np.float64)  # (N, 87)
    logit_sub = np.zeros((n, dm.N_SUB))
    logit_sub[:, known] = scale * cos[:, known]
    p_sub = np.zeros((n, dm.N_SUB))
    p_sub[:, known] = softmax(logit_sub[:, known], axis=1)

    p_super = np.zeros((n, dm.N_SUPER))
    logit_super = np.zeros((n, dm.N_SUPER))
    nov_sub = {s: np.zeros((n, dm.N_SUPER)) for s in SCORES}
    for k in info.known_supers:
        cols = np.flatnonzero(known & (s2s == k))
        p_super[:, k] = p_sub[:, cols].sum(1)
        logit_super[:, k] = logsumexp(logit_sub[:, cols], axis=1)
        cond = softmax(logit_sub[:, cols], axis=1)
        nov_sub["msp"][:, k] = -cond.max(1)
        nov_sub["entropy"][:, k] = _entropy(cond)
        nov_sub["maxcos"][:, k] = -cos[:, cols].max(1)
        nov_sub["energy"][:, k] = -logit_super[:, k]

    out = dict(p_super=p_super, p_sub=p_sub, logit_super=logit_super, logit_sub=logit_sub)
    sup_known = p_super[:, info.super_mask]
    out["nov_super__msp"] = -sup_known.max(1)
    out["nov_super__entropy"] = _entropy(sup_known)
    out["nov_super__maxcos"] = -cos[:, known].max(1)
    out["nov_super__energy"] = -logsumexp(logit_sub[:, known], axis=1)
    out.update({f"nov_sub__{s}": v for s, v in nov_sub.items()})
    return out


def run(template: str = "photo", folds=dm.FOLDS, test: bool = True, root: Path | None = None,
        folds_path=None) -> Path:
    """Write ``fold<k>_val.npz`` for ``folds``, ``full_test.npz`` and ``meta.json``; return the run dir."""
    if template != "ensemble" and template not in fe.TEMPLATES:
        raise ValueError(f"template must be one of {sorted(fe.TEMPLATES) + ['ensemble']}, got {template!r}")
    T, scale = text_embeddings(template)
    s2s = dm.sub_to_super()
    model = f"clip_b32_zeroshot_{template}"
    run_dir = om.new_run_dir(model, root)

    jobs = [(f, "val") for f in folds] + ([("full", "test")] if test else [])
    for fold, split in jobs:
        info = dm.fold_info(fold, folds_path)
        names = dm.split_names(fold, split, folds_path)
        X = fe.image_features(names, kind="test" if split == "test" else "train")
        arrays = predict(X, T, scale, info, s2s)
        om.write_output(run_dir / om.output_filename(fold), names, **arrays)

    om.write_meta(
        run_dir,
        model=model,
        owner=OWNER,
        backbone=f"{fe.MODEL} ({fe.PRETRAINED}), frozen",
        hyperparameters={"template": template, "logit_scale": scale,
                         "prompts": "bdrn.v0_baseline.features.TEMPLATES", "p_super": "block sums of p_sub"},
        seed=None,
        folds=list(folds),
        novelty_scores={"super": list(SCORES), "sub": list(SCORES)},
        note="Zero-shot: nothing fitted; restricted to each fold's known subclasses.",
    )
    return run_dir


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--template", default="photo", help=f"{sorted(fe.TEMPLATES)} or ensemble")
    ap.add_argument("--folds", nargs="*", type=int, default=list(dm.FOLDS))
    ap.add_argument("--no-test", action="store_true", help="skip full_test.npz")
    a = ap.parse_args(argv)
    run_dir = run(a.template, a.folds, not a.no_test)
    report = om.validate_run(run_dir)
    problems = {k: v for k, v in report.items() if v}
    print(json.dumps({"run": str(run_dir), "problems": problems}, indent=1))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
