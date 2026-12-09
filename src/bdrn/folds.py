"""Generate the cross-validation folds (docs/interface.md, section 3).

    uv run python -m bdrn.folds [--data-dir DIR] [--out splits/folds.json] [--seed 4776]

Fold f holds out superclass f % 3 entirely, plus 9 of the 29 subclasses of each of the two other
superclasses. For each superclass, the 4 folds in which it is known together hold out each of its
29 subclasses at least once, and the two folds that hold out the same superclass hold out disjoint
subclass sets. Train is a stratified 80% of every known subclass; val is the remaining 20% plus all
images of held-out subclasses and of the held-out superclass.

Output layout::

    {"version": ..., "seed": 4776,
     "folds": [{"fold": 0, "held_out_super": 0, "held_out_subs": [...], "known_supers": [1, 2],
                "known_subs": [...], "train": ["12.jpg", ...], "val": ["0.jpg", ...]}, ...],
     "full": {"fold": "full", "held_out_super": null, "held_out_subs": [], "known_supers": [0, 1, 2],
              "known_subs": [0, ..., 86], "train": [all images], "val": []}}

Image lists are sorted numerically ("2.jpg" before "10.jpg"), which is also train_data.csv order.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from bdrn.prepare_data import DEFAULT_DATA_DIR

SEED = 4776
VERSION = "1.0"
N_FOLDS = 6
N_SUPERS = 3
N_HELD_SUBS = 9  # held-out subclasses per known superclass, per fold
TRAIN_FRAC = 0.8
FOLD_KEYS = ("fold", "held_out_super", "held_out_subs", "known_supers", "known_subs", "train", "val")


def default_out_path() -> Path:
    """``<repo root>/splits/folds.json`` when run from a checkout, else ``./splits/folds.json``."""
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent / "splits" / "folds.json"
    return Path("splits") / "folds.json"


def name_key(name: str) -> tuple[int, str]:
    stem = name.rsplit(".", 1)[0]
    return (int(stem), name) if stem.isdigit() else (-1, name)


def sort_names(names) -> list[str]:
    return sorted((str(n) for n in names), key=name_key)


def read_labels(data_dir: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    with open(Path(data_dir) / "train_data.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    names = [r["image"] for r in rows]
    sup = np.array([int(r["superclass_index"]) for r in rows], dtype=np.int64)
    sub = np.array([int(r["subclass_index"]) for r in rows], dtype=np.int64)
    return names, sup, sub


def choose_held_out_subs(
    subs_of_super: dict[int, list[int]], rng: np.random.Generator, k: int = N_HELD_SUBS
) -> dict[int, list[int]]:
    """Return {fold: held-out subclasses} for all N_FOLDS folds.

    Superclass s is known in the folds f with f % 3 != s, which form two pairs (a, a+3) and
    (b, b+3); within a pair the held-out superclass is the same. With a random permutation p of
    the m subclasses of s (requires 3k <= m <= 4k):

      fold a   gets p[0:k]       fold b   gets p[2k:3k]
      fold a+3 gets p[k:2k]      fold b+3 gets p[3k:m] plus 4k-m random picks from p[0:2k]

    so each pair is disjoint and p[0:m] is fully covered.
    """
    held: dict[int, list[int]] = {f: [] for f in range(N_FOLDS)}
    for s in range(N_SUPERS):
        subs = sorted(subs_of_super[s])
        m = len(subs)
        if not 3 * k <= m <= 4 * k:
            raise ValueError(f"superclass {s} has {m} subclasses; need {3 * k} <= m <= {4 * k}")
        p = [int(x) for x in rng.permutation(subs)]
        pair_heads = [r for r in range(N_SUPERS) if r != s]  # folds r and r+3 hold out superclass r
        a, b = (int(x) for x in rng.permutation(pair_heads))
        fill = [int(x) for x in rng.choice(p[: 2 * k], size=4 * k - m, replace=False)]
        held[a] += p[0:k]
        held[a + 3] += p[k : 2 * k]
        held[b] += p[2 * k : 3 * k]
        held[b + 3] += p[3 * k : m] + fill
    return {f: sorted(v) for f, v in held.items()}


def stratified_split(
    idx_by_sub: dict[int, np.ndarray], subs: list[int], rng: np.random.Generator
) -> tuple[list[int], list[int]]:
    """Split each subclass's row indices into TRAIN_FRAC train and the rest val."""
    train, val = [], []
    for s in subs:
        idx = rng.permutation(idx_by_sub[s])
        n = len(idx)
        n_train = int(round(TRAIN_FRAC * n))
        if n >= 2:
            n_train = min(max(n_train, 1), n - 1)  # keep at least one image on each side
        train += idx[:n_train].tolist()
        val += idx[n_train:].tolist()
    return train, val


def make_folds(names, sup, sub, seed: int = SEED) -> dict:
    names = [str(n) for n in names]
    sup, sub = np.asarray(sup, dtype=np.int64), np.asarray(sub, dtype=np.int64)
    assert len(names) == len(sup) == len(sub) and len(set(names)) == len(names)
    assert set(np.unique(sup).tolist()) == set(range(N_SUPERS)), "expected superclasses 0, 1, 2"

    subs_of_super: dict[int, list[int]] = {}
    for s in np.unique(sub).tolist():
        parents = np.unique(sup[sub == s])
        assert len(parents) == 1, f"subclass {s} appears under several superclasses"
        subs_of_super.setdefault(int(parents[0]), []).append(int(s))
    idx_by_sub = {int(s): np.flatnonzero(sub == s) for s in np.unique(sub)}

    held = choose_held_out_subs(subs_of_super, np.random.default_rng(seed))

    folds = []
    for f in range(N_FOLDS):
        h_sup = f % N_SUPERS
        known_supers = [s for s in range(N_SUPERS) if s != h_sup]
        known_subs = sorted(c for s in known_supers for c in subs_of_super[s] if c not in held[f])
        tr, va = stratified_split(idx_by_sub, known_subs, np.random.default_rng([seed, f]))
        novel = np.flatnonzero((sup == h_sup) | np.isin(sub, held[f])).tolist()
        entry = {
            "fold": f,
            "held_out_super": h_sup,
            "held_out_subs": held[f],
            "known_supers": known_supers,
            "known_subs": known_subs,
            "train": sort_names(names[i] for i in tr),
            "val": sort_names(names[i] for i in va + novel),
        }
        assert tuple(entry) == FOLD_KEYS
        folds.append(entry)

    full = {
        "fold": "full",
        "held_out_super": None,
        "held_out_subs": [],
        "known_supers": list(range(N_SUPERS)),
        "known_subs": sorted(idx_by_sub),
        "train": sort_names(names),
        "val": [],
    }
    return {"version": VERSION, "seed": seed, "folds": folds, "full": full}


def dumps(obj: dict) -> str:
    """JSON with one line per field (long image lists stay on one line, so diffs stay readable)."""

    def entry(d: dict, indent: str) -> str:
        body = ",\n".join(f'{indent}  "{k}": {json.dumps(v)}' for k, v in d.items())
        return f"{indent}{{\n{body}\n{indent}}}"

    folds = ",\n".join(entry(e, "    ") for e in obj["folds"])
    head = "".join(f'  "{k}": {json.dumps(v)},\n' for k, v in obj.items() if k not in ("folds", "full"))
    return f'{{\n{head}  "folds": [\n{folds}\n  ],\n  "full":\n{entry(obj["full"], "  ")}\n}}\n'


def load_folds(path: Path | str | None = None) -> dict:
    with open(path or default_out_path()) as f:
        return json.load(f)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--out", type=Path, default=None, help="default: <repo>/splits/folds.json")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args(argv)

    names, sup, sub = read_labels(args.data_dir)
    obj = make_folds(names, sup, sub, seed=args.seed)
    out = args.out or default_out_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(dumps(obj))

    sup_of = dict(zip(names, sup.tolist()))
    sub_of = dict(zip(names, sub.tolist()))
    print(f"wrote {out}")
    print("fold  held_super  train   val  (seen / novel_sub / novel_super)")
    for e in obj["folds"]:
        held = set(e["held_out_subs"])
        n_sup = sum(sup_of[n] == e["held_out_super"] for n in e["val"])
        n_sub = sum(sub_of[n] in held for n in e["val"])
        n_seen = len(e["val"]) - n_sup - n_sub
        print(f"{e['fold']:>4}  {e['held_out_super']:>10}  {len(e['train']):>5}  {len(e['val']):>5}"
              f"  ({n_seen} / {n_sub} / {n_sup})")
    print(f"full  train {len(obj['full']['train'])}")


if __name__ == "__main__":
    main()
