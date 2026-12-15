"""Run the complete V4 validation matrix, with optional full-test outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

from bdrn.shared.data import FOLDS
from bdrn.v4_open_vocabulary.config import V4Config
from bdrn.v4_open_vocabulary.run import run_experiment


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", type=Path, default=Path("configs/v4_open_vocabulary"))
    parser.add_argument("--folds", nargs="+", type=int, default=list(FOLDS))
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache/v4"))
    parser.add_argument("--splits", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args(argv)

    paths = sorted(args.configs.glob("*.json"))
    paths = [path for path in paths if path.name != "vocabulary.json"]
    if not paths:
        raise FileNotFoundError(f"no V4 experiment configs in {args.configs}")
    for index, path in enumerate(paths, start=1):
        print("\n" + "=" * 78)
        print(f"V4 CONFIGURATION {index}/{len(paths)}: {path.name}")
        print("=" * 78)
        config = V4Config.from_json(path)
        if args.batch_size is not None:
            from dataclasses import replace

            config = replace(config, batch_size=args.batch_size)
        run_experiment(config, tuple(args.folds), args.full, args.output_root,
                       args.cache_dir, args.splits, args.device)


if __name__ == "__main__":
    main()
