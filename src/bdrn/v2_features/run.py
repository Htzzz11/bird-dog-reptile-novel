"""Run a complete V2 fold-validation or full-test experiment."""

from __future__ import annotations

import argparse
import subprocess
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np

from bdrn.v2_features.backbones import load_backbone
from bdrn.v2_features.classifiers import FrozenClassifiers, fit_partial
from bdrn.v2_features.config import ADAPTATIONS, BACKBONES, BACKBONE_VARIANTS, V2Config
from bdrn.v2_features.data import choose_device, get_fold, load_prepared, seed_everything
from bdrn.v2_features.features import extract_features, load_cache, save_cache
from bdrn.v2_features.novelty import fit_and_score_all
from bdrn.v2_features.output import write_meta, write_output


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def stage(number: int, text: str) -> None:
    print(f"\n[{number}/7] {text}")


def features_for_rows(bundle, data, rows, device, config, cache_path=None):
    names = data.names[rows]
    if cache_path is not None:
        cached = load_cache(cache_path, names)
        if cached is not None:
            print(f"      loaded cache: {cache_path}")
            return cached
    features = extract_features(
        bundle, data.images, rows, device, config.batch_size, config.num_workers
    )
    if cache_path is not None:
        save_cache(cache_path, names, features)
        print(f"      wrote cache:  {cache_path}")
    return features


def run_experiment(
    config: V2Config,
    fold: int | str,
    data_dir: Path,
    folds_path: Path,
    output_root: Path,
    cache_dir: Path,
    device_name: str,
) -> Path:
    seed_everything(config.seed)
    device = choose_device(device_name)
    commit = git_commit()
    split_name = "full" if fold == "full" else f"fold{int(fold)}"
    variant = BACKBONE_VARIANTS[config.backbone]
    run_name = f"{date.today().isoformat()}_{commit}_{variant}_{config.adaptation}"
    run_dir = output_root / run_name
    output_path = run_dir / ("full_test.npz" if fold == "full" else f"{split_name}_val.npz")
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite existing run: {output_path}")

    stage(1, "loading prepared data and the shared split")
    train_data = load_prepared(data_dir / "train.npz", require_labels=True)
    split = get_fold(folds_path, fold)
    train_rows = train_data.rows(split["train"])
    if fold == "full":
        eval_data = load_prepared(data_dir / "test.npz", require_labels=False)
        eval_rows = np.arange(len(eval_data.names), dtype=np.int64)
    else:
        eval_data = train_data
        eval_rows = train_data.rows(split["val"])
    print(f"      train images: {len(train_rows)}")
    print(f"      eval images:  {len(eval_rows)}")
    print(f"      device:       {device}")

    stage(2, f"loading {config.backbone}")
    bundle = load_backbone(config.backbone, device)
    print(f"      feature size: {bundle.feature_dim}")

    stage(3, f"building {config.adaptation} representations")
    if config.adaptation == "partial":
        heads = fit_partial(
            bundle,
            train_data.images,
            train_rows,
            train_data.super_labels,
            train_data.sub_labels,
            config,
            device,
        )
        train_features = features_for_rows(bundle, train_data, train_rows, device, config)
        eval_features = features_for_rows(bundle, eval_data, eval_rows, device, config)
    else:
        cache_key = f"{variant}_frozen"
        train_cache = cache_dir / f"{cache_key}_{split_name}_train.npz"
        eval_cache = cache_dir / f"{cache_key}_{split_name}_eval.npz"
        train_features = features_for_rows(
            bundle, train_data, train_rows, device, config, train_cache
        )
        eval_features = features_for_rows(
            bundle, eval_data, eval_rows, device, config, eval_cache
        )
        heads = None
    print(f"      train features: {train_features.shape}")
    print(f"      eval features:  {eval_features.shape}")

    train_super = train_data.super_labels[train_rows]
    train_sub = train_data.sub_labels[train_rows]
    stage(4, "fitting superclass and subclass classifiers")
    if heads is None:
        classifier = FrozenClassifiers.fit(train_features, train_super, train_sub, config)
        prediction = classifier.predict(eval_features)
    else:
        prediction = heads.predict(eval_features, device)
    p_super, p_sub, logit_super, logit_sub = prediction
    print(f"      known superclasses: {sorted(np.unique(train_super).tolist())}")
    print(f"      known subclasses:   {len(np.unique(train_sub))}")

    stage(5, "fitting Mahalanobis and k-NN novelty scores")
    novelty = fit_and_score_all(
        train_features,
        eval_features,
        train_super,
        train_sub,
        config.covariance_floor,
        config.knn_k,
    )
    print("      novelty scores: mahalanobis, knn")

    stage(6, "validating and writing the standard output")
    arrays = {
        "image": eval_data.names[eval_rows],
        "p_super": p_super,
        "p_sub": p_sub,
        "logit_super": logit_super,
        "logit_sub": logit_sub,
        **novelty,
    }
    write_output(output_path, arrays)
    metadata = {
        "model": f"v2_{variant}_{config.adaptation}",
        "backbone_variant": variant,
        "owner": "Joseph Zou",
        "git_commit": commit,
        "folds": [fold],
        "outputs": {str(fold): output_path.name},
        "image_counts": {str(fold): {"train": len(train_rows), "eval": len(eval_rows)}},
        "novelty_scores": ["mahalanobis", f"knn{config.knn_k}"],
        "config": config.to_dict(),
    }
    meta_path = run_dir / "meta.json"
    if meta_path.is_file():
        import json

        existing = json.loads(meta_path.read_text())
        if existing["config"] != metadata["config"]:
            raise ValueError(f"existing run has a different config: {meta_path}")
        existing["folds"] = [*existing["folds"], fold]
        existing["outputs"][str(fold)] = output_path.name
        existing["image_counts"][str(fold)] = metadata["image_counts"][str(fold)]
        metadata = existing
    write_meta(meta_path, metadata)
    print(f"      output: {output_path}")
    print(f"      metadata: {meta_path}")

    stage(7, "run complete")
    print(f"      model: {metadata['model']}")
    print(f"      split: {fold}")
    print("      results are predictions only; no report metrics were invented")
    return output_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--backbone", choices=BACKBONES, default="clip_b32")
    parser.add_argument("--adaptation", choices=ADAPTATIONS, default="frozen")
    parser.add_argument("--fold", default="0", help="0 through 5, or full")
    parser.add_argument("--data-dir", type=Path, default=Path("data/prepared"))
    parser.add_argument("--folds", type=Path, default=Path("splits/folds.json"))
    parser.add_argument("--output-root", type=Path, default=Path("results/v2_runs"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache/v2"))
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or mps")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--epochs", type=int)
    args = parser.parse_args(argv)

    if args.config:
        config = V2Config.from_json(args.config)
        overrides = {}
        if args.batch_size is not None:
            overrides["batch_size"] = args.batch_size
        if args.epochs is not None:
            overrides["epochs"] = args.epochs
        config = replace(config, **overrides)
    else:
        options = {"backbone": args.backbone, "adaptation": args.adaptation}
        if args.batch_size is not None:
            options["batch_size"] = args.batch_size
        if args.epochs is not None:
            options["epochs"] = args.epochs
        config = V2Config(**options)
    fold = "full" if args.fold == "full" else int(args.fold)
    run_experiment(
        config,
        fold,
        args.data_dir,
        args.folds,
        args.output_root,
        args.cache_dir,
        args.device,
    )


if __name__ == "__main__":
    main()
