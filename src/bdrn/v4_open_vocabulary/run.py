"""Run V4 open-vocabulary CLIP on shared validation folds or the full test set."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from bdrn.shared.data import FOLDS, class_names, fold_info, load_split, repo_root, sub_to_super
from bdrn.shared.outputs import new_run_dir, output_filename, validate_output, write_meta, write_output
from bdrn.v2_features.data import choose_device, seed_everything
from bdrn.v2_features.features import extract_features
from bdrn.v4_open_vocabulary.cache import (
    load_image_cache,
    load_text_bank,
    save_image_cache,
    save_text_bank,
    text_signature,
)
from bdrn.v4_open_vocabulary.clip import load_clip
from bdrn.v4_open_vocabulary.config import V4Config
from bdrn.v4_open_vocabulary.prompts import load_vocabulary, validate_external_vocabulary
from bdrn.v4_open_vocabulary.scoring import score_open_vocabulary
from bdrn.v4_open_vocabulary.text_bank import build_text_bank


NOVELTY_SCORES = ("prompt_max_margin", "prompt_lme_margin", "zeroshot_msp")


def _path_from_repo(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else repo_root() / path


def _text_bank(bundle, config, device, cache_dir: Path):
    super_names, sub_names = class_names()
    vocabulary = load_vocabulary(_path_from_repo(config.vocabulary))
    validate_external_vocabulary(vocabulary, sub_names[:87])
    signature = text_signature(config.to_dict(), vocabulary)
    path = cache_dir / f"{config.backbone_variant}_text_{signature}.npz"
    bank = load_text_bank(path, signature)
    if bank is not None:
        print(f"      loaded text cache: {path}")
        return bank, vocabulary, path
    bank = build_text_bank(bundle, config, vocabulary, super_names, sub_names, device)
    save_text_bank(path, signature, bank)
    print(f"      wrote text cache:  {path}")
    return bank, vocabulary, path


def _image_features(bundle, split, split_key: str, config, device, cache_dir: Path):
    path = cache_dir / f"{config.backbone_variant}_{split_key}.npz"
    cached = load_image_cache(path, split.image)
    if cached is not None:
        print(f"      loaded image cache: {path}")
        return cached
    legacy_key = split_key.replace("_val", "_eval").replace("_test", "_eval")
    v2_path = repo_root() / "data" / "cache" / "v2" / (
        f"{config.backbone_variant}_frozen_{legacy_key}.npz"
    )
    cached = load_image_cache(v2_path, split.image)
    if cached is not None:
        print(f"      reused V2 image cache: {v2_path}")
        return cached
    rows = np.arange(len(split), dtype=np.int64)
    features = extract_features(
        bundle, split.images, rows, device, config.batch_size, config.num_workers
    )
    save_image_cache(path, split.image, features)
    print(f"      wrote image cache:  {path}")
    return features


def run_experiment(
    config: V4Config,
    folds: tuple[int, ...] = FOLDS,
    include_full: bool = False,
    output_root: Path | None = None,
    cache_dir: Path = Path("data/cache/v4"),
    folds_path: Path | None = None,
    device_name: str = "auto",
) -> Path:
    seed_everything(config.seed)
    device = choose_device(device_name)
    cache_dir = _path_from_repo(cache_dir)
    output_root = _path_from_repo(output_root) if output_root is not None else None
    folds_path = _path_from_repo(folds_path) if folds_path is not None else None
    run_dir = new_run_dir(config.model, root=output_root)

    print("\n[1/4] loading CLIP and the prompt bank")
    print(f"      model:  {config.backbone_variant}")
    print(f"      device: {device}")
    bundle = load_clip(config.backbone, device)
    bank, vocabulary, text_cache = _text_bank(bundle, config, device, cache_dir)
    logit_scale = config.logit_scale or bundle.learned_logit_scale
    print(f"      prompts per official label: up to {config.alias_limit * len(config.prompt_templates)}")
    print(f"      learned logit scale: {logit_scale:.3f}")

    splits = [*folds, *(["full"] if include_full else [])]
    if not splits:
        raise ValueError("request at least one validation fold or --full")
    parents = sub_to_super()
    counts = {}
    print("\n[2/4] encoding images and computing prompt scores")
    for fold in splits:
        split_name = "test" if fold == "full" else "val"
        split_key = "full_test" if fold == "full" else f"fold{fold}_val"
        split = load_split(fold, split_name, with_images=True, folds_path=folds_path)
        info = fold_info(fold, folds_path)
        print(f"      {split_key}: {len(split)} images")
        features = _image_features(bundle, split, split_key, config, device, cache_dir)
        arrays = score_open_vocabulary(features, bank, info, parents, logit_scale)
        output_path = run_dir / output_filename(fold)
        write_output(output_path, split.image, **arrays)
        problems = validate_output(output_path, fold=fold, folds_path=folds_path)
        if problems:
            raise ValueError(f"invalid output {output_path}: {'; '.join(problems)}")
        counts[str(fold)] = len(split)
        print(f"        wrote: {output_path}")

    print("\n[3/4] writing reproducibility metadata")
    write_meta(
        run_dir,
        model=config.model,
        owner="Joseph Zou",
        backbone=f"{config.backbone_variant}/openai",
        hyperparameters={
            **config.to_dict(),
            "resolved_logit_scale": logit_scale,
            "external_vocabulary": vocabulary,
            "text_cache": text_cache.name,
            "image_counts": counts,
        },
        seed=config.seed,
        folds=list(folds),
        novelty_scores=list(NOVELTY_SCORES),
        note=("Zero-shot CLIP prompt ensemble with fixed external-text candidates; "
              "no extra images and no fitting on validation or test images."),
    )
    print(f"      metadata: {run_dir / 'meta.json'}")

    print("\n[4/4] run complete")
    print(f"      run: {run_dir}")
    print("      outputs are raw predictions; use scripts/score.py for report metrics")
    return run_dir


def parse_folds(values: list[str]) -> tuple[tuple[int, ...], bool]:
    include_full = "full" in values
    if "all" in values:
        folds = FOLDS
    else:
        folds = tuple(int(value) for value in values if value != "full")
    if len(set(folds)) != len(folds) or any(fold not in FOLDS for fold in folds):
        raise ValueError("folds must be unique values from 0 through 5, plus optional full")
    return folds, include_full


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--folds", nargs="+", default=["0"],
                        help="0 through 5, all, and/or full")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache/v4"))
    parser.add_argument("--splits", type=Path)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or mps")
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args(argv)

    config = V4Config.from_json(args.config)
    if args.batch_size is not None:
        from dataclasses import replace

        config = replace(config, batch_size=args.batch_size)
    folds, include_full = parse_folds(args.folds)
    run_experiment(config, folds, include_full, args.output_root, args.cache_dir,
                   args.splits, args.device)


if __name__ == "__main__":
    main()
