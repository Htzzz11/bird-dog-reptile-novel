"""Write, load and validate model output files (docs/interface.md, sections 4-5).

    from bdrn.shared.outputs import new_run_dir, write_output, write_meta

    run = new_run_dir("clip_b32_zeroshot")             # outputs/clip_b32_zeroshot/2026-12-13_41166e8
    write_output(run / "fold0_val.npz", image, p_super, p_sub,
                 nov_super__msp=..., nov_sub__msp=...)
    ...
    write_meta(run, model="clip_b32_zeroshot", owner="tianzhi", backbone="ViT-B-32/openai",
               hyperparameters={...}, seed=0, folds=[0, 1, 2, 3, 4, 5],
               novelty_scores=["msp"], note="...")

Check a run before sharing it:

    uv run python -m bdrn.shared.outputs validate outputs/clip_b32_zeroshot/2026-12-13_41166e8

Output root: ``$BDRN_OUTPUTS`` if set, else ``<repo>/outputs`` (git-ignored; share runs via the Drive).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bdrn.shared.data import (FOLDS, N_SUB, N_SUPER, FoldInfo, fold_info, load_split, repo_root,
                              split_names, targets)

ROW_TOL = 1e-4
ZERO_TOL = 1e-8
NOV_SUPER = "nov_super__"
NOV_SUB = "nov_sub__"
REQUIRED_KEYS = ("image", "p_super", "p_sub")
LOGIT_KEYS = ("logit_super", "logit_sub")
META_REQUIRED = ("model", "owner", "git_commit", "backbone", "hyperparameters", "seed", "folds",
                 "novelty_scores", "note")
FILE_RE = re.compile(r"^(?:fold([0-5])_val|full_test)\.npz$")


class OutputError(ValueError):
    pass


# ---------------------------------------------------------------- paths


def outputs_root() -> Path:
    env = os.environ.get("BDRN_OUTPUTS")
    return Path(env) if env else repo_root() / "outputs"


def output_filename(fold: int | str) -> str:
    return "full_test.npz" if fold == "full" else f"fold{int(fold)}_val.npz"


def fold_of_filename(name: str) -> int | str:
    m = FILE_RE.match(Path(name).name)
    if not m:
        raise OutputError(f"{name}: output files are named fold<k>_val.npz or full_test.npz")
    return "full" if m.group(1) is None else int(m.group(1))


def git_commit(short: bool = True) -> tuple[str, bool]:
    """(commit hash, working tree dirty?) of the repo; ("unknown", True) outside git."""
    try:
        args = ["git", "-C", str(repo_root()), "rev-parse"] + (["--short"] if short else []) + ["HEAD"]
        commit = subprocess.run(args, capture_output=True, text=True, check=True).stdout.strip()
        status = subprocess.run(["git", "-C", str(repo_root()), "status", "--porcelain", "--untracked-files=no"],
                                capture_output=True, text=True, check=True).stdout
        return commit, bool(status.strip())
    except (OSError, subprocess.CalledProcessError):
        return "unknown", True


def new_run_dir(model: str, root: Path | str | None = None, date: str | None = None) -> Path:
    """Create and return ``<root>/<model>/<date>_<commit>``; never reuses an existing folder
    (a second run on the same day and commit gets ``-2``, ``-3``, ...)."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]*", model):
        raise OutputError(f"model name {model!r}: use short lowercase names like clip_b32_linear")
    date = date or dt.date.today().isoformat()
    base = Path(root or outputs_root()) / model / f"{date}_{git_commit()[0]}"
    path, i = base, 1
    while path.exists():
        i += 1
        path = base.with_name(f"{base.name}-{i}")
    path.mkdir(parents=True)
    return path


# ---------------------------------------------------------------- writing


def write_output(path, image, p_super, p_sub, logit_super=None, logit_sub=None, overwrite=False, **novelty):
    """Write one output file. Novelty scores are keyword arguments named ``nov_super__<name>``
    (shape (N,)) and ``nov_sub__<name>`` (shape (N, 3)); higher = more novel, raw (uncalibrated)."""
    path = Path(path)
    if path.exists() and not overwrite:
        raise OutputError(f"{path} exists; never overwrite a run (make a new run dir)")
    bad = [k for k in novelty if not (k.startswith(NOV_SUPER) or k.startswith(NOV_SUB))]
    if bad:
        raise OutputError(f"unknown keyword arguments {bad}; novelty keys start with {NOV_SUPER} or {NOV_SUB}")
    arrays = {"image": np.asarray(image, dtype=str),
              "p_super": np.asarray(p_super, dtype=np.float32),
              "p_sub": np.asarray(p_sub, dtype=np.float32)}
    if logit_super is not None:
        arrays["logit_super"] = np.asarray(logit_super, dtype=np.float32)
    if logit_sub is not None:
        arrays["logit_sub"] = np.asarray(logit_sub, dtype=np.float32)
    arrays.update({k: np.asarray(v, dtype=np.float32) for k, v in novelty.items()})
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return path


def write_meta(run_dir, overwrite=False, **fields) -> Path:
    """Write ``meta.json``. ``git_commit``, ``git_dirty`` and ``created`` are filled in automatically."""
    path = Path(run_dir) / "meta.json"
    if path.exists() and not overwrite:
        raise OutputError(f"{path} exists")
    commit, dirty = git_commit()
    meta = {"git_commit": commit, "git_dirty": dirty, "created": dt.datetime.now().isoformat(timespec="seconds")}
    meta.update(fields)
    missing = [k for k in META_REQUIRED if k not in meta]
    if missing:
        raise OutputError(f"meta.json is missing {missing}")
    path.write_text(json.dumps(meta, indent=2, default=_json_default) + "\n")
    return path


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serializable: {type(o)}")


# ---------------------------------------------------------------- loading


def load_output(path) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


@dataclass
class FoldOutput:
    """One fold's val output file together with its true labels and evaluation targets."""

    fold: int
    info: FoldInfo
    out: dict[str, np.ndarray]
    sup: np.ndarray  # true training labels
    sub: np.ndarray
    y_super: np.ndarray  # targets: 3 = novel superclass
    y_sub: np.ndarray  # 87 = novel subclass
    y_leaf: np.ndarray  # 0-86, 87+k, 90

    def __len__(self) -> int:
        return len(self.sup)


def load_run(run_dir, folds=None, folds_path=None, check_order=True) -> tuple[list[FoldOutput], dict | None]:
    """Load a run's fold val files (all present, or the given folds) with labels, and its
    ``full_test.npz`` if present. Rows are matched to labels by image name."""
    run_dir = Path(run_dir)
    wanted = FOLDS if folds is None else tuple(folds)
    fold_outputs = []
    for f in wanted:
        path = run_dir / output_filename(f)
        if not path.is_file():
            if folds is not None:
                raise FileNotFoundError(path)
            continue
        out = load_output(path)
        info = fold_info(f, folds_path)
        names = out["image"].astype(str)
        if check_order and not np.array_equal(names, split_names(f, "val", folds_path)):
            raise OutputError(f"{path}: image order differs from the fold's val list")
        lab = load_split(f, "val", with_images=False, folds_path=folds_path)
        row = {n: i for i, n in enumerate(lab.image.tolist())}
        idx = np.array([row[n] for n in names])
        sup, sub = lab.super[idx], lab.sub[idx]
        fold_outputs.append(FoldOutput(f, info, out, sup, sub, *targets(info, sup, sub)))
    if not fold_outputs:
        raise FileNotFoundError(f"{run_dir}: no fold<k>_val.npz files")
    test_path = run_dir / "full_test.npz"
    test = load_output(test_path) if test_path.is_file() else None
    return fold_outputs, test


def novelty_names(out: dict) -> tuple[list[str], list[str]]:
    """Names (without prefix) of the superclass and subclass novelty scores in an output dict."""
    sup = sorted(k[len(NOV_SUPER):] for k in out if k.startswith(NOV_SUPER))
    sub = sorted(k[len(NOV_SUB):] for k in out if k.startswith(NOV_SUB))
    return sup, sub


# ---------------------------------------------------------------- validation


def validate_arrays(out: dict, fold: int | str, folds_path=None) -> list[str]:
    """Return a list of problems with one output (empty = valid)."""
    errs: list[str] = []
    missing = [k for k in REQUIRED_KEYS if k not in out]
    if missing:
        return [f"missing required arrays {missing}"]
    unknown = [k for k in out if k not in REQUIRED_KEYS + LOGIT_KEYS
               and not k.startswith(NOV_SUPER) and not k.startswith(NOV_SUB)]
    if unknown:
        errs.append(f"unknown arrays {unknown}")

    split = "test" if fold == "full" else "val"
    expected = split_names(fold, split, folds_path)
    image = out["image"]
    n = len(expected)
    if image.shape != (n,):
        errs.append(f"image: expected shape ({n},), got {image.shape}")
    elif not np.array_equal(image.astype(str), expected):
        first = int(np.flatnonzero(image.astype(str) != expected)[0])
        errs.append(f"image order differs from fold {fold} {split} list at row {first} "
                    f"({image[first]!r} vs {expected[first]!r}); use bdrn.shared.data.split_names")

    info = fold_info(fold, folds_path)
    masks = {"super": info.super_mask, "sub": info.sub_mask}
    widths = {"super": N_SUPER, "sub": N_SUB}

    for level in ("super", "sub"):
        key, w, known = f"p_{level}", widths[level], masks[level]
        p = out[key]
        if p.shape != (n, w):
            errs.append(f"{key}: expected shape ({n}, {w}), got {p.shape}")
            continue
        if p.dtype != np.float32:
            errs.append(f"{key}: expected float32, got {p.dtype}")
        if not np.isfinite(p).all():
            errs.append(f"{key}: contains NaN or inf")
            continue
        if (p < 0).any():
            errs.append(f"{key}: negative probabilities")
        s = p.astype(np.float64).sum(1)
        if np.abs(s - 1).max() > ROW_TOL:
            errs.append(f"{key}: rows must sum to 1 (worst {s[np.argmax(np.abs(s - 1))]:.6f})")
        leak = np.abs(p[:, ~known]).max(initial=0.0)
        if leak > ZERO_TOL:
            cols = np.flatnonzero(~known & (np.abs(p).max(0) > ZERO_TOL)).tolist()
            errs.append(f"{key}: nonzero probability for classes fold {fold} did not train on: {cols[:10]}")

        lkey = f"logit_{level}"
        if lkey in out:
            lg = out[lkey]
            if lg.shape != (n, w):
                errs.append(f"{lkey}: expected shape ({n}, {w}), got {lg.shape}")
            elif lg.dtype != np.float32:
                errs.append(f"{lkey}: expected float32, got {lg.dtype}")
            elif not np.isfinite(lg[:, known]).all():
                errs.append(f"{lkey}: NaN or inf in columns of trained classes")

    sup_names, sub_names = novelty_names(out)
    if not sup_names:
        errs.append(f"need at least one {NOV_SUPER}<name> score")
    if not sub_names:
        errs.append(f"need at least one {NOV_SUB}<name> score")
    for name in sup_names:
        v = out[NOV_SUPER + name]
        if v.shape != (n,) or v.dtype != np.float32 or not np.isfinite(v).all():
            errs.append(f"{NOV_SUPER}{name}: expected finite float32 ({n},), got {v.dtype}{v.shape}")
    for name in sub_names:
        v = out[NOV_SUB + name]
        if v.shape != (n, N_SUPER) or v.dtype != np.float32 or not np.isfinite(v).all():
            errs.append(f"{NOV_SUB}{name}: expected finite float32 ({n}, 3), got {v.dtype}{v.shape}")
        elif np.abs(v[:, ~info.super_mask]).max(initial=0.0) > 0:
            errs.append(f"{NOV_SUB}{name}: must be 0 in the column of the untrained superclass")
    return errs


def validate_output(path, fold: int | str | None = None, folds_path=None) -> list[str]:
    path = Path(path)
    fold = fold_of_filename(path.name) if fold is None else fold
    try:
        out = load_output(path)
    except Exception as e:  # noqa: BLE001 - report any unreadable file as a problem
        return [f"cannot read: {e}"]
    return validate_arrays(out, fold, folds_path)


def validate_run(run_dir, folds_path=None) -> dict[str, list[str]]:
    """Validate meta.json and every output file of a run. Returns {file: problems}; all lists empty = valid."""
    run_dir = Path(run_dir)
    report: dict[str, list[str]] = {}
    files = sorted(p for p in run_dir.glob("*.npz"))
    meta_errs: list[str] = []
    meta = {}
    if not (run_dir / "meta.json").is_file():
        meta_errs.append("meta.json missing")
    else:
        try:
            meta = json.loads((run_dir / "meta.json").read_text())
        except json.JSONDecodeError as e:
            meta_errs.append(f"meta.json is not valid JSON: {e}")
        missing = [k for k in META_REQUIRED if k not in meta]
        if missing:
            meta_errs.append(f"meta.json is missing {missing}")

    folds_present = []
    for p in files:
        try:
            fold = fold_of_filename(p.name)
        except OutputError as e:
            report[p.name] = [str(e)]
            continue
        report[p.name] = validate_output(p, fold, folds_path)
        if fold != "full":
            folds_present.append(fold)

    if not folds_present:
        meta_errs.append("no fold<k>_val.npz files")
    elif not {0, 1, 2} <= set(folds_present):
        meta_errs.append(f"folds 0, 1, 2 are the minimum (interface.md 3); found {sorted(folds_present)}")
    if "folds" in meta and sorted(meta["folds"]) != sorted(folds_present):
        meta_errs.append(f"meta.json folds {meta['folds']} != files present {sorted(folds_present)}")

    # The same novelty scores must be in every file, or calibration cannot pool the folds.
    names = {}
    for p in files:
        if p.name in report and not report[p.name]:
            sup_names, sub_names = novelty_names(load_output(p))
            names[p.name] = (tuple(sup_names), tuple(sub_names))
    if len({v for v in names.values()}) > 1:
        meta_errs.append(f"novelty scores differ between files: {names}")
    report["meta.json"] = meta_errs
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validate model outputs against docs/interface.md")
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate", help="validate a run dir or a single .npz file")
    v.add_argument("paths", nargs="+", type=Path)
    args = ap.parse_args(argv)

    ok = True
    for path in args.paths:
        report = {path.name: validate_output(path)} if path.is_file() else validate_run(path)
        print(path)
        for name, errs in report.items():
            print(f"  {'OK  ' if not errs else 'FAIL'} {name}")
            for e in errs:
                print(f"       - {e}")
            ok &= not errs
    print("all valid" if ok else "INVALID")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
