"""V3 deep ensemble: combine M independently seeded V1 runs from their output files.

    python -m bdrn.v3_uncertainty.ensemble --members OUTPUTS/resnet50_ft/run_s0 OUTPUTS/resnet50_ft/run_s1 ... \
        --out-root OUTPUTS --model resnet50_ft_ens5

The member probabilities (already temperature-scaled per member) are averaged. Scores: MSP,
entropy and energy of the averaged prediction, mutual information (disagreement between members),
variation ratio, and the member average of every raw novelty score (``nov_*__avg_<name>``).
No training happens here, so there is nothing to leak.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bdrn.v1_supervised.data import LabelMap
from bdrn.v1_supervised.outputs import git_commit, run_dir, scores, update_meta, write_npz


def sub2sup_from_meta(member: Path) -> np.ndarray:
    """Parent superclass of each subclass, saved alongside the members' outputs."""
    meta = json.loads((member / "meta.json").read_text())
    if "sub_to_super" in meta:
        return np.array(meta["sub_to_super"])
    raise KeyError(f"{member}/meta.json has no sub_to_super; pass --data-dir")


def combine(members: list[Path], out_root: Path, model: str, run_name: str | None = None,
            sub2sup: np.ndarray | None = None) -> Path:
    members = [Path(m) for m in members]
    metas = [json.loads((m / "meta.json").read_text()) for m in members]
    files = sorted(set.intersection(*[{f.name for f in m.glob("*.npz")} for m in members]))
    if not files:
        raise FileNotFoundError("members share no output files")
    d = run_dir(out_root, model, run_name)
    for fname in files:
        fold = fname.split("_")[0]
        info = metas[0]["folds"][fold]
        lm = LabelMap(info["known_supers"], info["known_subs"])
        zs = [np.load(m / fname) for m in members]
        image = zs[0]["image"]
        for z in zs[1:]:
            assert (z["image"] == image).all(), f"{fname}: members disagree on image order"
        log = lambda key, cols: np.log(np.clip(np.stack([z[key][:, cols] for z in zs]), 1e-12, 1))  # noqa: E731
        arrs = scores(log("p_super", lm.supers), log("p_sub", lm.subs), lm, sub2sup)
        for key in zs[0].files:
            if key.startswith("nov_") and all(key in z.files for z in zs):
                level, name = key.split("__", 1)
                arrs[f"{level}__avg_{name}"] = np.mean([z[key] for z in zs], axis=0).astype(np.float32)
        path = d / fname
        if path.exists():
            raise FileExistsError(f"{path} exists; never overwrite a run")
        write_npz(path, image, arrs)
        print(f"wrote {path}")
        update_meta(d, fold_info={fold: {"known_supers": info["known_supers"], "known_subs": info["known_subs"]}})
    update_meta(d, model=model, owner="Kien Giang", git_commit=git_commit(), method="deep_ensemble",
                backbone=metas[0].get("backbone"), members=[str(m) for m in members],
                seeds=[m.get("seed") for m in metas], sub_to_super=sub2sup.tolist(),
                novelty_scores=sorted(k for k in arrs if k.startswith("nov_")))
    return d


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--members", nargs="+", type=Path, required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--model", required=True, help="e.g. resnet50_ft_ens5")
    ap.add_argument("--run", default=None)
    ap.add_argument("--data-dir", type=Path, default=None, help="for the subclass->superclass map")
    a = ap.parse_args(argv)
    if a.data_dir:
        from bdrn.v1_supervised.data import load_prepared, sub_to_super
        s2s = sub_to_super(load_prepared(a.data_dir, "train"))
    else:
        s2s = sub2sup_from_meta(a.members[0])
    combine(a.members, a.out_root, a.model, a.run, s2s)


if __name__ == "__main__":
    main()
