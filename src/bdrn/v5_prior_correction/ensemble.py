"""V5 final ensemble: a weighted average of separately calibrated leaf distributions.

    uv run python -m bdrn.v5_prior_correction.ensemble build configs/v5_prior_correction/ensemble.json
    uv run python -m bdrn.v5_prior_correction.ensemble submit outputs/ensemble/<run> --prior none|baseline

Each member is a locked run with all fold val files and ``full_test.npz`` plus its calibration
config (novelty-score pair, temperature on/off). Per member: leave-one-fold-out leaves on the folds
and test leaves calibrated on all folds (``bdrn.shared.calibration``). The ensemble is

    P = sum_m lambda_m P_m,   lambda on the simplex,

fitted by minimising superclass + subclass CE on the folds' leaves. Marginals are linear in P, so
CE(sum lambda P) <= sum lambda CE(P) and the problem is convex in lambda. The objective weights the
val images like a scenario of the scorer: ``dirichlet`` (default; the mean over the 200 label-shift
draws, which is a weighted CE with per-image weights), ``baseline_mix`` or ``val``.

Reported fold numbers use leave-one-fold-out weights (fold f scored with lambda fitted on the other
folds); the test file uses lambda fitted on all folds. The V5 prior correction (none = A,
baseline = C) is applied to the averaged leaves.

``build`` writes ``outputs/ensemble/<date>_<commit>/`` (``fold<k>_leaves.npz`` with the
leave-one-fold-out ensemble leaves, ``full_test_leaves.npz``, ``meta.json``) and
``results/tables/v5/ensemble__<run>.csv``; ``submit`` writes a leaderboard file.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax

from bdrn.shared import data as dm
from bdrn.shared import metrics as mm
from bdrn.shared import outputs as om
from bdrn.shared import submission as sb
from bdrn.shared.calibration import CalConfig, full_test_leaves, lofo_leaves
from bdrn.shared.leaf import marginals
from bdrn.shared.scoring import score_fold_leaves
from bdrn.v5_prior_correction import correction as pc

OBJECTIVES = ("dirichlet", "baseline_mix", "val")
MODEL = "ensemble"


@dataclass(frozen=True)
class Member:
    run: str  # path of the run dir, relative to the repo or absolute
    super_score: str
    sub_score: str
    temperature: bool

    @property
    def name(self) -> str:
        p = Path(self.run)
        return f"{p.parent.name}/{p.name}"

    def path(self) -> Path:
        p = Path(self.run)
        return p if p.is_absolute() else dm.repo_root() / p


def load_config(path) -> list[Member]:
    cfg = json.loads(Path(path).read_text())
    return [Member(m["run"], m["super_score"], m["sub_score"], bool(m["temperature"])) for m in cfg["members"]]


@dataclass
class MemberLeaves:
    member: Member
    folds: dict  # {fold: P (N, 91)} leave-one-fold-out
    test: np.ndarray  # (N_test, 91), calibrated on all folds


def load_members(members: list[Member], folds_path=None):
    """(fold labels from the first member, [MemberLeaves], test image names)."""
    s2s = dm.sub_to_super()
    full = dm.fold_info("full", folds_path)
    labels, loaded, test_names = None, [], None
    for m in members:
        fo, test_out = om.load_run(m.path(), folds_path=folds_path)
        if test_out is None:
            raise ValueError(f"{m.name}: no full_test.npz")
        cfg = CalConfig(m.super_score, m.sub_score, m.temperature)
        if labels is None:
            labels, test_names = fo, test_out["image"].astype(str)
        elif [f.fold for f in fo] != [f.fold for f in labels]:
            raise ValueError(f"{m.name}: folds {[f.fold for f in fo]} differ from {[f.fold for f in labels]}")
        elif not np.array_equal(test_out["image"].astype(str), test_names):
            raise ValueError(f"{m.name}: test image order differs")
        P_test, _ = full_test_leaves(fo, test_out, cfg, s2s, full)
        loaded.append(MemberLeaves(m, lofo_leaves(fo, cfg, s2s), P_test))
    return labels, loaded, test_names


def image_weights(folds, objective: str = "dirichlet", n_draws=mm.N_DRAWS, seed=0) -> dict:
    """{fold: (N,) weights}; each fold sums to 1, so every fold counts equally (as in the scorer)."""
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}")
    out = {}
    for f in folds:
        if objective == "dirichlet":
            W, _ = mm.dirichlet_weights(f.y_leaf, f.sub, n_draws, seed=seed)
            w = (W / W.sum(1, keepdims=True)).mean(0)
        elif objective == "baseline_mix":
            w = mm.scenario_weights(f.y_leaf, f.sub, mm.BASELINE_MIX)
            w = w / w.sum()
        else:
            w = np.full(len(f), 1.0 / len(f))
        out[f.fold] = w
    return out


def true_label_probs(leaves: dict, folds, s2s) -> dict:
    """{fold: (p(true superclass), p(true subclass)) per image} from leaves."""
    res = {}
    for f in folds:
        qs, qb = marginals(leaves[f.fold], s2s)
        idx = np.arange(len(f))
        res[f.fold] = (qs[idx, f.y_super], qb[idx, f.y_sub])
    return res


def fit_weights(ps: np.ndarray, pb: np.ndarray, w: np.ndarray) -> np.ndarray:
    """lambda (M,) on the simplex minimising sum_i w_i [-log(lambda . ps_i) - log(lambda . pb_i)].
    ps, pb: (M, N) member probabilities of the true superclass / subclass; w: (N,)."""
    M = ps.shape[0]
    if M == 1:
        return np.ones(1)

    def f(z):
        lam = softmax(z)
        ms, mb = np.maximum(lam @ ps, mm.EPS), np.maximum(lam @ pb, mm.EPS)
        loss = -(w * (np.log(ms) + np.log(mb))).sum()
        g_lam = -((w / ms) @ ps.T + (w / mb) @ pb.T)
        return loss, lam * (g_lam - lam @ g_lam)

    res = minimize(f, np.zeros(M), jac=True, method="L-BFGS-B")
    return softmax(res.x)


def _stack(per_member: list[dict], folds, keep) -> tuple[np.ndarray, np.ndarray]:
    ps = np.stack([np.concatenate([pm[f.fold][0] for f in folds if f.fold in keep]) for pm in per_member])
    pb = np.stack([np.concatenate([pm[f.fold][1] for f in folds if f.fold in keep]) for pm in per_member])
    return ps, pb


def mix(members: list[MemberLeaves], lam, fold=None) -> np.ndarray:
    if fold is None:
        return sum(l * m.test for l, m in zip(lam, members))
    return sum(l * m.folds[fold] for l, m in zip(lam, members))


def fit(labels, members: list[MemberLeaves], objective="dirichlet", n_draws=mm.N_DRAWS, seed=0):
    """(lambda on all folds, {fold: lambda fitted on the other folds})."""
    s2s = dm.sub_to_super()
    w = image_weights(labels, objective, n_draws, seed)
    per_member = [true_label_probs(m.folds, labels, s2s) for m in members]
    all_folds = [f.fold for f in labels]
    wcat = lambda keep: np.concatenate([w[f.fold] for f in labels if f.fold in keep])  # noqa: E731

    ps, pb = _stack(per_member, labels, set(all_folds))
    lam_all = fit_weights(ps, pb, wcat(set(all_folds)))
    lam_lofo = {}
    for f in all_folds:
        keep = set(all_folds) - {f}
        ps, pb = _stack(per_member, labels, keep)
        lam_lofo[f] = fit_weights(ps, pb, wcat(keep))
    return lam_all, lam_lofo


def evaluate(labels, members: list[MemberLeaves], lam_all, lam_lofo, n_draws=mm.N_DRAWS, seed=0) -> pd.DataFrame:
    s2s = dm.sub_to_super()
    pv = pc.calibration_masses(labels)
    eq = np.full(len(members), 1 / len(members))
    variants = {}
    for m in members:
        variants[f"member:{m.member.name}"] = m.folds
    variants["ensemble_equal"] = {f.fold: mix(members, eq, f.fold) for f in labels}
    variants["ensemble_lofo"] = {f.fold: mix(members, lam_lofo[f.fold], f.fold) for f in labels}
    variants["ensemble_all_in_sample"] = {f.fold: mix(members, lam_all, f.fold) for f in labels}
    variants["ensemble_lofo+C"] = {f.fold: pc.BASELINE.apply(variants["ensemble_lofo"][f.fold], pv[f.fold])
                                   for f in labels}
    rows = []
    for name, lv in variants.items():
        rows += [{"variant": name, **r} for r in score_fold_leaves(labels, lv, s2s, n_draws, seed)]
    return pd.DataFrame(rows)


def build(config_path, objective="dirichlet", n_draws=mm.N_DRAWS, seed=0, root=None, folds_path=None,
          table_dir=None) -> Path:
    members = load_config(config_path)
    labels, loaded, test_names = load_members(members, folds_path)
    lam_all, lam_lofo = fit(labels, loaded, objective, n_draws, seed)
    table = evaluate(labels, loaded, lam_all, lam_lofo, n_draws, seed)

    run_dir = om.new_run_dir(MODEL, root)
    for f in labels:
        np.savez_compressed(run_dir / f"fold{f.fold}_leaves.npz", image=dm.split_names(f.fold, "val", folds_path),
                            P=mix(loaded, lam_lofo[f.fold], f.fold).astype(np.float32))
    np.savez_compressed(run_dir / "full_test_leaves.npz", image=test_names, P=mix(loaded, lam_all).astype(np.float32))
    commit, dirty = om.git_commit()
    meta = {
        "model": MODEL, "owner": "Tianzhi Hou", "git_commit": commit, "git_dirty": dirty,
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "config_file": str(config_path),
        "members": [asdict(m) for m in members],
        "weights_all_folds": dict(zip([m.name for m in members], np.round(lam_all, 4).tolist())),
        "weights_lofo": {str(f): dict(zip([m.name for m in members], np.round(l, 4).tolist()))
                         for f, l in lam_lofo.items()},
        "objective": objective, "n_draws": n_draws, "seed": seed,
        "pi_v_all_folds": pc.group_masses(labels).tolist(),
        "groups": list(pc.GROUPS),
        "note": "Leaf files hold calibrated ensemble leaves (N, 91): folds with leave-one-fold-out weights, "
                "test with weights fitted on all folds. No prior correction applied.",
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    td = Path(table_dir or (dm.repo_root() / "results" / "tables" / "v5"))
    td.mkdir(parents=True, exist_ok=True)
    table.insert(0, "run", run_dir.name)
    table.to_csv(td / f"{MODEL}__{run_dir.name}.csv", index=False, float_format="%.4f")
    return run_dir


def submit(run_dir, prior="none", out_dir=None, n_expected=sb.N_TEST) -> Path:
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "meta.json").read_text())
    with np.load(run_dir / "full_test_leaves.npz") as z:
        names, P = z["image"].astype(str), z["P"].astype(np.float64)
    if not np.array_equal(names, dm.split_names("full", "test")):
        raise sb.SubmissionError("test image order differs from test.npz")
    pr = sb.resolve_prior(prior)
    if pr is not None:
        P = pr.apply(P, np.array(meta["pi_v_all_folds"]))
    df = sb.table_from_leaves(P, names)
    errs = sb.check(df, n_expected=n_expected)
    if errs:
        raise sb.SubmissionError("; ".join(errs))
    suffix = "" if pr is None else ("__priorC" if pr.name == "C_baseline_mix" else
                                     "__prior-" + "-".join(f"{x:g}" for x in pr.pi_t) + f"-a{pr.alpha:g}")
    name = f"{MODEL}__{run_dir.name}{suffix or '__priorA'}"
    commit, dirty = om.git_commit()
    record = {
        "file": f"{name}.csv", "model": MODEL, "run": run_dir.name,
        "config": {"members": meta["members"], "weights": meta["weights_all_folds"], "objective": meta["objective"],
                   "prior_correction": None if pr is None else {"name": pr.name, "pi_t": list(pr.pi_t),
                                                                "alpha": pr.alpha, "groups": list(pc.GROUPS)}},
        "made_with_commit": commit, "made_with_dirty_tree": dirty,
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "predicted_mix": sb.summary(df),
        "leaderboard": {"submitted": None, "team": None, "model_name": None, "scores": None},
    }
    return sb.write(df, record, name, out_dir)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("config", type=Path)
    b.add_argument("--objective", choices=OBJECTIVES, default="dirichlet")
    b.add_argument("--draws", type=int, default=mm.N_DRAWS)
    s = sub.add_parser("submit")
    s.add_argument("run", type=Path)
    s.add_argument("--prior", choices=["none", "baseline"], default="none")
    s.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "build":
            run_dir = build(a.config, a.objective, a.draws)
            meta = json.loads((run_dir / "meta.json").read_text())
            table = pd.read_csv(dm.repo_root() / "results" / "tables" / "v5" / f"{MODEL}__{run_dir.name}.csv")
            cols = ["variant", "scenario", "ce_super", "ce_sub", "acc_super", "acc_sub", "acc_sub_seen"]
            with pd.option_context("display.width", 250, "display.precision", 3):
                print(table[table.scenario != "val"][cols].to_string(index=False))
            print(json.dumps({"run": str(run_dir), "weights": meta["weights_all_folds"]}, indent=1))
        else:
            path = submit(a.run, a.prior, a.out)
            rec = json.loads(path.with_suffix(".json").read_text())
            print(json.dumps({"csv": str(path), "predicted_mix": rec["predicted_mix"]}, indent=1))
    except (sb.SubmissionError, ValueError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
