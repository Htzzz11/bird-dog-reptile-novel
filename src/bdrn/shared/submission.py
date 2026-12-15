"""Leaderboard submission files from a model run.

    uv run python scripts/make_submission.py outputs/<model>/<run> --pairs maxcos:energy --temperature on

The leaderboard (https://nndl-leaderboard-2027.web.app) takes hard labels only: a CSV with exactly the
columns ``image,superclass_index,subclass_index`` and one row per test image (11,180). Superclass
3 = novel, subclass 87 = novel. Each team has 5 graded submissions in total.

Steps: load the run's fold val files and ``full_test.npz``; fit the calibration (Platt scaling of the
chosen novelty scores, optional temperature) on **all** fold val files, as for every test output;
build the test leaves and decode them top-down, so a novel superclass always comes with subclass
87 and a known subclass always comes with its own superclass; check the file; write it with a JSON
record of how it was made under ``results/submissions/``. Never overwrites a file.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from bdrn.shared import data as dm
from bdrn.shared.calibration import CalConfig, full_test_leaves, score_pairs
from bdrn.shared.leaf import decode
from bdrn.shared.outputs import git_commit, load_run, validate_run

COLUMNS = ["image", "superclass_index", "subclass_index"]
N_TEST = 11180


class SubmissionError(ValueError):
    pass


def submissions_dir() -> Path:
    return dm.repo_root() / "results" / "submissions"


def _image_key(name: str):
    m = re.fullmatch(r"(\d+)\.jpg", name)
    return (0, int(m.group(1)), "") if m else (1, 0, name)


def build(run_dir, super_score: str, sub_score: str, temperature: bool = False,
          folds=None) -> tuple[pd.DataFrame, np.ndarray]:
    """(submission table sorted by image number, test leaves P (N, 91))."""
    fold_outputs, test_out = load_run(run_dir, folds)
    if test_out is None:
        raise SubmissionError(f"{run_dir}: no full_test.npz")
    available = score_pairs(fold_outputs)
    if (super_score, sub_score) not in available:
        raise SubmissionError(f"score pair {super_score}:{sub_score} not in every fold; have {available}")
    s2s = dm.sub_to_super()
    names = dm.split_names("full", "test")
    if not np.array_equal(test_out["image"].astype(str), names):
        raise SubmissionError(f"{run_dir}/full_test.npz: image order differs from test.npz")
    P, _ = full_test_leaves(fold_outputs, test_out, CalConfig(super_score, sub_score, temperature), s2s,
                            dm.fold_info("full"))
    sup_hat, sub_hat = decode(P, s2s)
    df = pd.DataFrame({"image": names, "superclass_index": sup_hat, "subclass_index": sub_hat})
    order = sorted(range(len(df)), key=lambda i: _image_key(df.image[i]))
    return df.iloc[order].reset_index(drop=True), P


def check(df: pd.DataFrame, test_names=None, s2s=None, n_expected: int | None = N_TEST) -> list[str]:
    """Problems with a submission table (empty = OK): the leaderboard's format plus label consistency."""
    errs = []
    if list(df.columns) != COLUMNS:
        return [f"columns must be exactly {COLUMNS}, got {list(df.columns)}"]
    test_names = dm.split_names("full", "test") if test_names is None else np.asarray(test_names)
    s2s = dm.sub_to_super() if s2s is None else s2s
    if n_expected is not None and len(df) != n_expected:
        errs.append(f"{len(df)} rows, expected {n_expected}")
    img = df["image"].astype(str)
    if img.duplicated().any():
        errs.append(f"duplicate images, e.g. {img[img.duplicated()].iloc[0]}")
    missing = set(test_names.tolist()) - set(img)
    extra = set(img) - set(test_names.tolist())
    if missing:
        errs.append(f"{len(missing)} test images missing, e.g. {sorted(missing)[:3]}")
    if extra:
        errs.append(f"{len(extra)} images not in the test set, e.g. {sorted(extra)[:3]}")
    for col, hi in (("superclass_index", dm.NOVEL_SUPER), ("subclass_index", dm.NOVEL_SUB)):
        if not pd.api.types.is_integer_dtype(df[col]):
            errs.append(f"{col} must be integers, got {df[col].dtype}")
            return errs
        if df[col].min() < 0 or df[col].max() > hi:
            errs.append(f"{col} outside 0..{hi}")
            return errs
    sup, sub = df["superclass_index"].to_numpy(), df["subclass_index"].to_numpy()
    bad = (sup == dm.NOVEL_SUPER) & (sub != dm.NOVEL_SUB)
    if bad.any():
        errs.append(f"{bad.sum()} rows with superclass 3 (novel) but a known subclass")
    known = sub < dm.NOVEL_SUB
    wrong = known & (s2s[np.minimum(sub, dm.N_SUB - 1)] != sup)
    if wrong.any():
        errs.append(f"{wrong.sum()} rows whose subclass belongs to a different superclass")
    return errs


def summary(df: pd.DataFrame) -> dict:
    """Predicted mix: fractions of novel superclass, novel subclass (of a known superclass), seen."""
    sup, sub = df["superclass_index"].to_numpy(), df["subclass_index"].to_numpy()
    n = len(df)
    return {
        "rows": n,
        "novel_super": round(float((sup == dm.NOVEL_SUPER).mean()), 4) if n else None,
        "novel_sub_known_super": round(float(((sub == dm.NOVEL_SUB) & (sup != dm.NOVEL_SUPER)).mean()), 4) if n else None,
        "seen": round(float((sub != dm.NOVEL_SUB).mean()), 4) if n else None,
        "per_superclass": {int(k): int(v) for k, v in zip(*np.unique(sup, return_counts=True))},
    }


def write(df: pd.DataFrame, record: dict, name: str, out_dir: Path | None = None) -> Path:
    """Write ``<name>.csv`` and ``<name>.json``; refuses to overwrite."""
    out_dir = Path(out_dir or submissions_dir())
    out_dir.mkdir(parents=True, exist_ok=True)
    csv, js = out_dir / f"{name}.csv", out_dir / f"{name}.json"
    for p in (csv, js):
        if p.exists():
            raise SubmissionError(f"{p} exists; never overwrite a submission")
    df.to_csv(csv, index=False)
    js.write_text(json.dumps(record, indent=2) + "\n")
    return csv


def make(run_dir, super_score: str, sub_score: str, temperature: bool = False, out_dir=None,
         name: str | None = None, folds=None, validate: bool = True, n_expected: int | None = N_TEST) -> Path:
    run_dir = Path(run_dir)
    if validate:
        bad = {k: v for k, v in validate_run(run_dir).items() if v and k != "meta.json"}
        if bad:
            raise SubmissionError(f"{run_dir} fails validation: {bad}")
    df, _ = build(run_dir, super_score, sub_score, temperature, folds)
    errs = check(df, n_expected=n_expected)
    if errs:
        raise SubmissionError("; ".join(errs))
    model = run_dir.parent.name
    t = "T" if temperature else "noT"
    name = name or f"{model}__{run_dir.name}__{super_score}-{sub_score}-{t}"
    commit, dirty = git_commit()
    record = {
        "file": f"{name}.csv",
        "model": model,
        "run": run_dir.name,
        "config": {"super_score": super_score, "sub_score": sub_score, "temperature": temperature,
                   "calibrated_on_folds": sorted(int(f) for f in folds) if folds else "all fold files in the run"},
        "made_with_commit": commit,
        "made_with_dirty_tree": dirty,
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "predicted_mix": summary(df),
        "leaderboard": {"submitted": None, "team": None, "model_name": None, "scores": None},
    }
    return write(df, record, name, out_dir)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--pairs", required=True, help="super:sub novelty scores, e.g. maxcos:energy")
    ap.add_argument("--temperature", choices=["off", "on"], default="off")
    ap.add_argument("--name", default=None, help="file name stem (default: <model>__<run>__<config>)")
    ap.add_argument("--out", type=Path, default=None, help="default results/submissions")
    ap.add_argument("--folds", nargs="*", type=int, default=None, help="calibrate on these folds (default: all)")
    a = ap.parse_args(argv)
    if ":" not in a.pairs:
        ap.error("--pairs must look like super_score:sub_score")
    s, b = a.pairs.split(":", 1)
    try:
        path = make(a.run, s, b, a.temperature == "on", a.out, a.name, a.folds)
    except (SubmissionError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    rec = json.loads(path.with_suffix(".json").read_text())
    print(json.dumps({"csv": str(path), "predicted_mix": rec["predicted_mix"]}, indent=1))
    return 0


__all__ = ["COLUMNS", "N_TEST", "SubmissionError", "build", "check", "summary", "write", "make", "main"]
