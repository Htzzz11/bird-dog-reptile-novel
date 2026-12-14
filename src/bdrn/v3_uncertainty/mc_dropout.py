"""V3 MC dropout from a saved V1 run (checkpoints in ``<run>/ckpt/``).

    python -m bdrn.v3_uncertainty.mc_dropout --source OUTPUTS/resnet50_ft/<run> \
        --data-dir DATA/prepared --out-root OUTPUTS --samples 20

Dropout stays on and BatchNorm uses its training statistics, so every image is still predicted on
its own. Temperatures are refitted on the fold's held-back seen images using the MC-averaged
probabilities. ``train.py`` with ``mc_samples > 0`` does the same right after training.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from bdrn.v1_supervised.data import LabelMap, fold_data, load_prepared, make_dataset, make_transforms, sub_to_super
from bdrn.v1_supervised.models import build_model
from bdrn.v1_supervised.outputs import git_commit, run_dir, update_meta
from bdrn.v1_supervised.train import _nov_names, pick_device, predict_and_write, set_seed


def run(source: Path, data_dir: Path, out_root: Path, samples: int, folds=None, run_name=None, folds_path=None):
    device = pick_device()
    train = load_prepared(data_dir, "train")
    sub2sup = sub_to_super(train)
    ckpts = sorted((source / "ckpt").glob("*.pt"))
    names = [c.stem for c in ckpts if folds is None or c.stem in folds]
    if not names:
        raise FileNotFoundError(f"no checkpoints in {source / 'ckpt'}")
    test = load_prepared(data_dir, "test") if "full" in names else None
    src_meta = json.loads((source / "meta.json").read_text())
    model_name = f"{src_meta['model']}_mc{samples}"
    d = run_dir(out_root, model_name, run_name or source.name)
    for name in names:
        ck = torch.load(source / "ckpt" / f"{name}.pt", map_location="cpu", weights_only=False)
        cfg = {**ck["cfg"], "mc_samples": samples}
        fold = "full" if name == "full" else int(name.removeprefix("fold"))
        set_seed(cfg["seed"] * 1000 + 500 + (99 if fold == "full" else fold))
        fd = fold_data(train, test, fold, cfg["seed"], folds_path)
        lm = LabelMap(fd.known_supers, fd.known_subs)
        model = build_model(cfg["arch"], len(lm.supers), len(lm.subs), cfg["dropout"], False, cfg["dropout2d"])
        model.load_state_dict(ck["state_dict"])
        model.to(device)
        _, tf_eval = make_transforms(cfg["img_size"], cfg["augment"])
        es_labels = lm.encode(fd.es.sup, fd.es.sub)
        es_loader = DataLoader(make_dataset(fd.es, es_labels, tf_eval), batch_size=cfg["batch_size"])
        print(f"[{name}] MC dropout, {samples} samples")
        info = predict_and_write(model, lm, fd, cfg, device, es_loader, es_labels, tf_eval, sub2sup, d, True)
        info["source_run"] = str(source)
        update_meta(d, model=model_name, owner="Kien Giang", git_commit=git_commit(), backbone=cfg["arch"],
                    seed=cfg["seed"], config=cfg, method="mc_dropout", sub_to_super=sub2sup.tolist(), mc_samples=samples,
                    novelty_scores=_nov_names(d), fold_info={name: info})
    return d


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, required=True, help="V1 run folder with ckpt/")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--folds", nargs="*", default=None, help="e.g. fold0 fold1 full (default: all checkpoints)")
    ap.add_argument("--run", default=None)
    ap.add_argument("--folds-json", type=Path, default=None)
    a = ap.parse_args(argv)
    run(a.source, a.data_dir, a.out_root, a.samples, a.folds, a.run, a.folds_json)


if __name__ == "__main__":
    main()
