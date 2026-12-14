"""Train a V1 model on one fold (or ``full``) and write standard output files.

    python -m bdrn.v1_supervised.train --config configs/v1_supervised/resnet50_ft.json \
        --data-dir DATA/prepared --out-root OUTPUTS --folds 0 1 2 3 4 5 full

For each fold this writes ``<out-root>/<model>/<run>/{foldF_val,full_test}.npz`` plus ``meta.json``
and a checkpoint under ``<out-root>/<model>/<run>/ckpt/`` (git-ignored; keep it on the Drive). With
``mc_samples > 0`` it also writes the V3 MC-dropout outputs to ``<model>_mc<T>/<run>/``.

No leakage: weights, early stopping and temperatures use only the fold's ``train`` images (a
stratified 10% of them is held back for early stopping and temperature). Each eval image is
predicted on its own (BatchNorm in eval mode; horizontal-flip TTA is per image).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from bdrn.v1_supervised.data import (LabelMap, fold_data, load_prepared, make_dataset, make_transforms,
                                     sub_to_super)
from bdrn.v1_supervised.models import build_model, predict_logits
from bdrn.v1_supervised.outputs import fit_temperature, git_commit, run_dir, scores, update_meta, write_npz

DEFAULTS = dict(
    model="cnn_scratch", arch="cnn", pretrained=False, img_size=64, augment="strong",
    epochs=60, batch_size=128, lr=2e-3, backbone_lr_mult=1.0, weight_decay=5e-4, dropout=0.3,
    dropout2d=0.0, label_smoothing=0.0, super_loss_weight=1.0, early_stopping=True, patience=10,
    warmup_epochs=2, tta_flip=True, calibrate=True, mc_samples=0, seed=0, num_workers=2, note="",
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_optimizer(model, cfg):
    head = {id(p) for p in model.head_parameters()}
    trunk = [p for p in model.parameters() if id(p) not in head]
    groups = [
        {"params": trunk, "lr": cfg["lr"] * cfg["backbone_lr_mult"]},
        {"params": model.head_parameters(), "lr": cfg["lr"]},
    ]
    return torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])


def lr_lambda(cfg, steps_per_epoch):
    warm = max(1, cfg["warmup_epochs"] * steps_per_epoch)
    total = max(warm + 1, cfg["epochs"] * steps_per_epoch)

    def f(step):
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / (total - warm)))

    return f


@torch.no_grad()
def es_loss(model, loader, device, w_super):
    model.eval()
    ce = nn.CrossEntropyLoss(reduction="sum")
    tot, n, correct = 0.0, 0, 0
    for x, ys, yb in loader:
        x, ys, yb = x.to(device), ys.to(device), yb.to(device)
        ls, lb = model(x)
        tot += (w_super * ce(ls.float(), ys) + ce(lb.float(), yb)).item()
        correct += (lb.argmax(1) == yb).sum().item()
        n += len(x)
    return tot / max(n, 1), correct / max(n, 1)


def train_one(fd, cfg, device, log=print):
    lm = LabelMap(fd.known_supers, fd.known_subs)
    tf_train, tf_eval = make_transforms(cfg["img_size"], cfg["augment"])
    pin = device.type == "cuda"
    dl = lambda ds, shuffle: DataLoader(ds, batch_size=cfg["batch_size"], shuffle=shuffle,  # noqa: E731
                                        num_workers=cfg["num_workers"], pin_memory=pin,
                                        drop_last=shuffle and len(ds) > cfg["batch_size"],
                                        persistent_workers=cfg["num_workers"] > 0)
    train_loader = dl(make_dataset(fd.fit, lm.encode(fd.fit.sup, fd.fit.sub), tf_train), True)
    es_labels = lm.encode(fd.es.sup, fd.es.sub)
    es_loader = dl(make_dataset(fd.es, es_labels, tf_eval), False)

    model = build_model(cfg["arch"], len(lm.supers), len(lm.subs), cfg["dropout"], cfg["pretrained"],
                        cfg["dropout2d"]).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    opt = make_optimizer(model, cfg)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(cfg, len(train_loader)))
    ce = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best, best_state, best_epoch, bad, history = float("inf"), None, -1, 0, []
    for epoch in range(cfg["epochs"]):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, ys, yb in train_loader:
            x, ys, yb = x.to(device, non_blocking=True), ys.to(device), yb.to(device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                ls, lb = model(x)
                loss = cfg["super_loss_weight"] * ce(ls, ys) + ce(lb, yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(x)
            n += len(x)
        vloss, vacc = es_loss(model, es_loader, device, cfg["super_loss_weight"])
        history.append({"epoch": epoch, "train_loss": tot / max(n, 1), "es_loss": vloss, "es_sub_acc": vacc})
        log(f"  epoch {epoch:3d}  train {tot / max(n, 1):.4f}  es {vloss:.4f}  es_sub_acc {vacc:.3f}"
            f"  ({time.time() - t0:.0f}s)")
        if vloss < best - 1e-4:
            best, best_epoch, bad = vloss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if cfg["early_stopping"] and bad >= cfg["patience"]:
                log(f"  early stop at epoch {epoch}, best {best_epoch}")
                break
    if cfg["early_stopping"] and best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch = len(history) - 1
    return model, lm, es_loader, es_labels, tf_eval, history, best_epoch


def predict_and_write(model, lm, fd, cfg, device, es_loader, es_labels, tf_eval, sub2sup, d, mc, log=print):
    """Write ``<fold>_<split>.npz`` for every eval split; returns the fold's meta entry."""
    n_samples = cfg["mc_samples"] if mc else 1
    es_sup, es_sub = predict_logits(model, es_loader, device, n_samples, cfg["tta_flip"], mc)
    t_sup = t_sub = 1.0
    if cfg["calibrate"]:
        t_sup = fit_temperature(es_sup, es_labels[0])
        t_sub = fit_temperature(es_sub, es_labels[1])
    info = {"temperature_super": t_sup, "temperature_sub": t_sub, "n_fit": len(fd.fit.image),
            "n_es": len(fd.es.image), "known_supers": lm.supers.tolist(), "known_subs": lm.subs.tolist()}
    for split, p in fd.evals.items():
        path = d / f"{fd.name}_{split}.npz"
        if path.exists():
            raise FileExistsError(f"{path} exists; never overwrite a run (pass a new --run)")
        loader = DataLoader(make_dataset(p, None, tf_eval), batch_size=cfg["batch_size"],
                            num_workers=cfg["num_workers"])
        lg_sup, lg_sub = predict_logits(model, loader, device, n_samples, cfg["tta_flip"], mc)
        arrs = scores(lg_sup, lg_sub, lm, sub2sup, t_sup, t_sub)
        write_npz(path, p.image, arrs)
        log(f"  wrote {path}  ({len(p.image)} images)")
    return info


def run(cfg: dict, data_dir: Path, out_root: Path, folds: list, run_name: str | None, folds_path=None):
    device = pick_device()
    train = load_prepared(data_dir, "train")
    test = load_prepared(data_dir, "test") if "full" in folds else None
    sub2sup = sub_to_super(train)
    d = run_dir(out_root, cfg["model"], run_name)
    d_mc = run_dir(out_root, f"{cfg['model']}_mc{cfg['mc_samples']}", d.name) if cfg["mc_samples"] > 0 else None
    common = dict(model=cfg["model"], owner="Kien Giang", git_commit=git_commit(), backbone=cfg["arch"],
                  seed=cfg["seed"], config=cfg, device=str(device), note=cfg["note"],
                  sub_to_super=sub2sup.tolist())
    print(f"device {device}, run folder {d}")
    for fold in folds:
        fold = fold if fold == "full" else int(fold)
        set_seed(cfg["seed"] * 1000 + (99 if fold == "full" else fold))
        fd = fold_data(train, test, fold, cfg["seed"], folds_path)
        print(f"[{fd.name}] fit {len(fd.fit.image)}  es {len(fd.es.image)}  "
              f"eval {', '.join(f'{k} {len(v.image)}' for k, v in fd.evals.items())}")
        t0 = time.time()
        model, lm, es_loader, es_labels, tf_eval, hist, best_epoch = train_one(fd, cfg, device)
        ckpt = d / "ckpt" / f"{fd.name}.pt"
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "cfg": cfg, "known_supers": fd.known_supers,
                    "known_subs": fd.known_subs}, ckpt)
        info = predict_and_write(model, lm, fd, cfg, device, es_loader, es_labels, tf_eval, sub2sup, d, False)
        info.update(best_epoch=best_epoch, history=hist, train_seconds=round(time.time() - t0))
        update_meta(d, **common, novelty_scores=_nov_names(d), fold_info={fd.name: info})
        if d_mc is not None:
            info_mc = predict_and_write(model, lm, fd, cfg, device, es_loader, es_labels, tf_eval, sub2sup,
                                        d_mc, True)
            info_mc.update(best_epoch=best_epoch, source_run=str(d))
            update_meta(d_mc, **{**common, "model": d_mc.parent.name}, method="mc_dropout",
                        mc_samples=cfg["mc_samples"], novelty_scores=_nov_names(d_mc), fold_info={fd.name: info_mc})
    return d


def _nov_names(d: Path) -> list[str]:
    files = sorted(d.glob("*.npz"))
    if not files:
        return []
    with np.load(files[0]) as z:
        return [k for k in z.files if k.startswith("nov_")]


def load_config(path: Path | None, overrides: list[str]) -> dict:
    cfg = dict(DEFAULTS)
    if path:
        cfg.update(json.loads(Path(path).read_text()))
    for kv in overrides:
        k, v = kv.split("=", 1)
        if k not in DEFAULTS:
            raise KeyError(f"unknown config key {k!r}")
        try:
            cfg[k] = json.loads(v)
        except json.JSONDecodeError:
            cfg[k] = v
    unknown = set(cfg) - set(DEFAULTS)
    if unknown:
        raise KeyError(f"unknown config keys {sorted(unknown)}")
    return cfg


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--data-dir", type=Path, required=True, help="folder with train.npz and test.npz")
    ap.add_argument("--out-root", type=Path, required=True, help="e.g. <Drive>/bdrn/outputs")
    ap.add_argument("--folds", nargs="+", default=["0", "1", "2", "3", "4", "5", "full"])
    ap.add_argument("--run", default=None, help="run folder name (default <date>_<commit>)")
    ap.add_argument("--folds-json", type=Path, default=None)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config values")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    run(cfg, args.data_dir, args.out_root, args.folds, args.run, args.folds_json)


if __name__ == "__main__":
    main()
