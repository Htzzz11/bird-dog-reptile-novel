"""Novelty scores, temperature scaling and standard output files (docs/interface.md, sections 4-5).

Everything works on sample stacks: ``S`` softmax samples per image (S = 1 for a deterministic
network, S = T for MC dropout, S = M for a deep ensemble). With S > 1 the epistemic scores
(mutual information, variation ratio) are added.
"""

from __future__ import annotations

import json
import subprocess
from datetime import date
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, logsumexp, softmax

from bdrn.v1_supervised.data import N_SUBS, N_SUPERS, LabelMap

EPS = 1e-12


def entropy(p: np.ndarray, axis: int = -1) -> np.ndarray:
    return -(p * np.log(np.clip(p, EPS, 1))).sum(axis)


def fit_temperature(logits: np.ndarray, y: np.ndarray, bounds=(0.05, 20.0)) -> float:
    """Scalar T minimising NLL of mean_s softmax(logits_s / T) on seen held-back images.

    ``logits`` is (N, K) or a sample stack (S, N, K); for S > 1 the probability that is scored is
    the average over samples, exactly as ``scores`` outputs it.
    """
    if len(y) == 0:
        return 1.0
    lg = logits[None] if logits.ndim == 2 else logits
    rows = np.arange(len(y))

    def nll(log_t):
        lp = log_softmax(lg / np.exp(log_t), axis=2)[:, rows, y]  # (S, N)
        return -(logsumexp(lp, axis=0) - np.log(len(lg))).mean()

    res = minimize_scalar(nll, bounds=tuple(np.log(bounds)), method="bounded")
    return float(np.exp(res.x))


def scores(lg_sup: np.ndarray, lg_sub: np.ndarray, lm: LabelMap, sub2sup: np.ndarray,
           t_sup: float = 1.0, t_sub: float = 1.0) -> dict[str, np.ndarray]:
    """Build every output array from logit samples (S, N, n_known_super) and (S, N, n_known_sub).

    Returns full-width ``p_super``, ``p_sub``, ``logit_super``, ``logit_sub`` and the novelty
    scores ``nov_super__*`` (N,) and ``nov_sub__*`` (N, 3). Higher score = more novel.
    """
    S, N, _ = lg_sup.shape
    ps_s = softmax(lg_sup / t_sup, axis=2)  # (S, N, Ks)
    pb_s = softmax(lg_sub / t_sub, axis=2)  # (S, N, Kb)
    ps, pb = ps_s.mean(0), pb_s.mean(0)
    ls_mean, lb_mean = lg_sup.mean(0), lg_sub.mean(0)

    out = {
        "p_super": lm.widen(ps, "super"),
        "p_sub": lm.widen(pb, "sub"),
        "logit_super": lm.widen(ls_mean, "super"),
        "logit_sub": lm.widen(lb_mean, "sub"),
    }

    # ---- novel superclass: from the superclass head and from the (finer) subclass head
    out["nov_super__msp"] = -ps.max(1)
    out["nov_super__entropy"] = entropy(ps)
    out["nov_super__maxlogit"] = -ls_mean.max(1)
    out["nov_super__energy"] = -t_sup * logsumexp(ls_mean / t_sup, axis=1)
    out["nov_super__sub_msp"] = -pb.max(1)
    out["nov_super__sub_entropy"] = entropy(pb)
    out["nov_super__sub_energy"] = -t_sub * logsumexp(lb_mean / t_sub, axis=1)
    if S > 1:
        out["nov_super__mi"] = entropy(ps) - entropy(ps_s).mean(0)
        out["nov_super__sub_mi"] = entropy(pb) - entropy(pb_s).mean(0)
        votes = ps_s.argmax(2)
        mode_count = np.array([np.bincount(votes[:, i]).max() for i in range(N)])
        out["nov_super__varratio"] = 1.0 - mode_count / S

    # ---- novel subclass given superclass k: conditional distribution over k's known subclasses
    parent = sub2sup[lm.subs]  # (Kb,)
    names = ["msp", "entropy", "maxlogit", "energy"] + (["mi"] if S > 1 else [])
    nov_sub = {n: np.zeros((N, N_SUPERS), dtype=np.float32) for n in names}
    for k in lm.supers.tolist():
        cols = np.flatnonzero(parent == k)
        cond_s = pb_s[:, :, cols]
        cond_s = cond_s / np.clip(cond_s.sum(2, keepdims=True), EPS, None)  # (S, N, |k|)
        cond = cond_s.mean(0)
        lk = lb_mean[:, cols]
        nov_sub["msp"][:, k] = -cond.max(1)
        nov_sub["entropy"][:, k] = entropy(cond)
        nov_sub["maxlogit"][:, k] = -lk.max(1)
        nov_sub["energy"][:, k] = -t_sub * logsumexp(lk / t_sub, axis=1)
        if S > 1:
            nov_sub["mi"][:, k] = entropy(cond) - entropy(cond_s).mean(0)
    for n, v in nov_sub.items():
        out[f"nov_sub__{n}"] = v
    return {k: np.asarray(v, dtype=np.float32) for k, v in out.items()}


def validate(arrs: dict, n: int) -> None:
    """Checks from docs/interface.md, section 4."""
    assert arrs["image"].shape == (n,)
    assert arrs["p_super"].shape == (n, N_SUPERS) and arrs["p_sub"].shape == (n, N_SUBS)
    for key in ("p_super", "p_sub"):
        assert np.allclose(arrs[key].sum(1), 1, atol=1e-4), f"{key} rows must sum to 1"
        assert np.isfinite(arrs[key]).all()
    assert any(k.startswith("nov_super__") for k in arrs) and any(k.startswith("nov_sub__") for k in arrs)
    for k, v in arrs.items():
        if k.startswith("nov_super__"):
            assert v.shape == (n,) and np.isfinite(v).all(), k
        if k.startswith("nov_sub__"):
            assert v.shape == (n, N_SUPERS) and np.isfinite(v).all(), k


def write_npz(path: Path, image: np.ndarray, arrs: dict) -> None:
    arrs = {"image": np.asarray(image).astype(str), **arrs}
    validate(arrs, len(image))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrs)


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       cwd=Path(__file__).parent, stderr=subprocess.DEVNULL).strip()
    except Exception:
        f = Path(__file__).resolve().parents[3] / "COMMIT"
        return f.read_text().strip() if f.exists() else "nogit"


def run_dir(out_root: Path, model: str, run: str | None = None) -> Path:
    """``<out_root>/<model>/<run>``, run defaulting to ``<date>_<commit>``.

    All folds of one run share the folder; ``write_npz`` callers refuse to overwrite a fold file.
    """
    return Path(out_root) / model / (run or f"{date.today().isoformat()}_{git_commit()}")


def update_meta(d: Path, **fields) -> dict:
    """Merge ``fields`` into ``meta.json`` (per-fold entries go under ``folds``)."""
    path = d / "meta.json"
    meta = json.loads(path.read_text()) if path.exists() else {}
    per_fold = fields.pop("fold_info", None)
    meta.update(fields)
    if per_fold:
        meta.setdefault("folds", {}).update(per_fold)
    d.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, indent=2, sort_keys=True, default=str))
    return meta
