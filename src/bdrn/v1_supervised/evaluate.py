"""Provisional fold evaluation for V1/V3 runs, until the shared scorer lands in ``bdrn.shared``.

    python -m bdrn.v1_supervised.evaluate --runs OUTPUTS/cnn_scratch/<run> OUTPUTS/resnet50_ft/<run> \
        --data-dir DATA/prepared --csv results/tables/v1_v3_folds.csv

For each run and each pair of novelty scores (one for "novel superclass", one for "novel
subclass"), it reports on the fold val sets:

- novelty AUROC: novel-superclass images vs. the rest, and novel-subclass vs. seen among images of
  known superclasses (subclass score taken at the true superclass);
- the competition metrics (accuracy overall / seen / unseen and cross-entropy, both levels).

For the competition metrics the raw scores are turned into probabilities with a 1-D logistic (Platt)
fit **leave-one-fold-out**: fold f is scored with a map fitted on the other folds' val images, so no
fold sees its own labels. Leaves are composed as in the proposal:

    p(novel super) = q,  p(super k) = (1-q) p_super[k],
    p(novel sub | k) = r_k,  p(sub s in k) = (1-q) p_super[k] (1-r_k) p_sub[s] / sum_{s' in k} p_sub[s']

and hard labels are decoded top-down. Class frequencies are the natural fold val ones (the shared
scorer adds the Dirichlet prior resampling).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from bdrn.folds import load_folds
from bdrn.v1_supervised.data import N_SUBS, N_SUPERS, load_prepared, sub_to_super

NOVEL_SUPER, NOVEL_SUB = 3, 87
EPS = 1e-7


def load_run(run: Path, train, folds) -> list[dict]:
    lab = {n: i for i, n in enumerate(train.image.tolist())}
    out = []
    for e in folds["folds"]:
        path = run / f"fold{e['fold']}_val.npz"
        if not path.exists():
            continue
        with np.load(path) as z:
            arr = {k: z[k] for k in z.files}
        idx = np.array([lab[n] for n in arr["image"].astype(str)])
        sup, sub = train.sup[idx], train.sub[idx]
        y_sup = np.where(sup == e["held_out_super"], NOVEL_SUPER, sup)
        y_sub = np.where((y_sup == NOVEL_SUPER) | np.isin(sub, e["held_out_subs"]), NOVEL_SUB, sub)
        out.append(dict(fold=e["fold"], arr=arr, sup=sup, y_sup=y_sup, y_sub=y_sub,
                        known_supers=e["known_supers"]))
    return out


def sub_score_at(f, name, k_idx):
    return f["arr"][f"nov_sub__{name}"][np.arange(len(k_idx)), k_idx]


def platt(x, y):
    if len(np.unique(y)) < 2:
        return lambda s: np.full(len(s), float(np.mean(y)) if len(y) else 0.5)
    mu, sd = x.mean(), x.std() + 1e-9
    lr = LogisticRegression(C=100.0).fit(((x - mu) / sd)[:, None], y)
    return lambda s: lr.predict_proba(((s - mu) / sd)[:, None])[:, 1]


def compose(f, q, r, sub2sup):
    """4-way superclass and 88-way subclass distributions from closed-set probs and novelty probs."""
    ps, pb = f["arr"]["p_super"], f["arr"]["p_sub"]
    n = len(ps)
    P_sup = np.zeros((n, N_SUPERS + 1))
    P_sub = np.zeros((n, N_SUBS + 1))
    P_sup[:, :N_SUPERS] = (1 - q)[:, None] * ps
    P_sup[:, NOVEL_SUPER] = q
    P_sub[:, NOVEL_SUB] = q
    for k in f["known_supers"]:
        cols = np.flatnonzero(sub2sup == k)
        cond = pb[:, cols] / np.clip(pb[:, cols].sum(1, keepdims=True), EPS, None)
        mass = (1 - q) * ps[:, k]
        P_sub[:, cols] = (mass * (1 - r[:, k]))[:, None] * cond
        P_sub[:, NOVEL_SUB] += mass * r[:, k]
    P_sub /= P_sub.sum(1, keepdims=True)
    # top-down decoding
    hat_sup = P_sup.argmax(1)
    hat_sub = np.full(n, NOVEL_SUB)
    for i in np.flatnonzero(hat_sup != NOVEL_SUPER):
        k = hat_sup[i]
        cols = np.flatnonzero(sub2sup == k)
        best = cols[P_sub[i, cols].argmax()]
        hat_sub[i] = best if P_sub[i, best] >= ps[i, k] * (1 - q[i]) * r[i, k] else NOVEL_SUB
    return P_sup, P_sub, hat_sup, hat_sub


def level_metrics(P, hat, y, novel, tag):
    seen = y != novel
    ce = -np.log(np.clip(P[np.arange(len(y)), y], EPS, 1)).mean()
    acc = lambda m: 100 * float((hat[m] == y[m]).mean()) if m.any() else float("nan")  # noqa: E731
    return {f"{tag}_ce": ce, f"{tag}_acc": acc(np.ones_like(seen)), f"{tag}_seen": acc(seen), f"{tag}_unseen": acc(~seen)}


def evaluate_pair(folds_data, s_name, b_name, sub2sup) -> dict:
    """Leave-one-fold-out Platt + metrics, pooled over all fold val images."""
    rows, aurocs = [], {"auroc_super": [], "auroc_sub": []}
    for i, f in enumerate(folds_data):
        rest = [g for j, g in enumerate(folds_data) if j != i]
        xs = np.concatenate([g["arr"][f"nov_super__{s_name}"] for g in rest])
        ys = np.concatenate([g["y_sup"] == NOVEL_SUPER for g in rest]).astype(int)
        q = platt(xs, ys)(f["arr"][f"nov_super__{s_name}"])
        r = np.zeros((len(q), N_SUPERS))
        for k in f["known_supers"]:
            xb, yb = [], []
            for g in rest:
                m = (g["sup"] == k) & (g["y_sup"] != NOVEL_SUPER)
                xb.append(g["arr"][f"nov_sub__{b_name}"][m, k])
                yb.append(g["y_sub"][m] == NOVEL_SUB)
            r[:, k] = platt(np.concatenate(xb), np.concatenate(yb).astype(int))(f["arr"][f"nov_sub__{b_name}"][:, k])
        P_sup, P_sub, hat_sup, hat_sub = compose(f, q, r, sub2sup)
        rows.append((P_sup, P_sub, hat_sup, hat_sub, f["y_sup"], f["y_sub"]))
        is_ns = f["y_sup"] == NOVEL_SUPER
        aurocs["auroc_super"].append(roc_auc_score(is_ns, f["arr"][f"nov_super__{s_name}"]))
        kn = ~is_ns
        sc = f["arr"][f"nov_sub__{b_name}"][np.flatnonzero(kn), f["sup"][kn]]
        aurocs["auroc_sub"].append(roc_auc_score(f["y_sub"][kn] == NOVEL_SUB, sc))
    cat = lambda j: np.concatenate([r[j] for r in rows])  # noqa: E731
    out = {"super_score": s_name, "sub_score": b_name, "n_folds": len(rows)}
    out.update(level_metrics(cat(0), cat(2), cat(4), NOVEL_SUPER, "super"))
    out.update(level_metrics(cat(1), cat(3), cat(5), NOVEL_SUB, "sub"))
    out.update({k: 100 * float(np.mean(v)) for k, v in aurocs.items()})
    return out


def closed_set_acc(folds_data, sub2sup) -> dict:
    """Accuracy of the closed-set heads on seen val images (sanity check of the classifier itself)."""
    hs, hb, n = 0, 0, 0
    for f in folds_data:
        seen = f["y_sub"] != NOVEL_SUB
        hs += (f["arr"]["p_super"][seen].argmax(1) == f["y_sup"][seen]).sum()
        hb += (f["arr"]["p_sub"][seen].argmax(1) == f["y_sub"][seen]).sum()
        n += seen.sum()
    return {"closed_super_acc": 100 * hs / max(n, 1), "closed_sub_acc": 100 * hb / max(n, 1)}


def evaluate_run(run: Path, train, folds, sub2sup, pairs=None) -> pd.DataFrame:
    fd = load_run(Path(run), train, folds)
    if len(fd) < 2:
        raise ValueError(f"{run}: need at least 2 fold val files for leave-one-fold-out calibration")
    keys = fd[0]["arr"].keys()
    s_names = [k.split("__", 1)[1] for k in keys if k.startswith("nov_super__")]
    b_names = [k.split("__", 1)[1] for k in keys if k.startswith("nov_sub__")]
    pairs = pairs or [(s, b) for s in s_names for b in b_names]
    base = {"run": str(run), "model": Path(run).parent.name, **closed_set_acc(fd, sub2sup)}
    return pd.DataFrame([{**base, **evaluate_pair(fd, s, b, sub2sup)} for s, b in pairs])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--folds-json", type=Path, default=None)
    ap.add_argument("--csv", type=Path, default=None)
    ap.add_argument("--best-by", default="sub_ce", help="column to rank score pairs by (lower is better)")
    a = ap.parse_args(argv)
    train = load_prepared(a.data_dir, "train")
    folds, s2s = load_folds(a.folds_json), sub_to_super(train)
    df = pd.concat([evaluate_run(r, train, folds, s2s) for r in a.runs], ignore_index=True)
    if a.csv:
        a.csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(a.csv, index=False, float_format="%.4f")
    cols = ["model", "super_score", "sub_score", "super_ce", "sub_ce", "super_acc", "super_seen", "super_unseen",
            "sub_acc", "sub_seen", "sub_unseen", "auroc_super", "auroc_sub", "closed_sub_acc"]
    best = df.sort_values(["model", a.best_by]).groupby("model").head(3)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.precision", 2):
        print(best[cols].to_string(index=False))
    print(json.dumps({"rows": len(df), "csv": str(a.csv) if a.csv else None}))


if __name__ == "__main__":
    main()
