"""Run the V2 experiment matrix one configuration and split at a time."""

from __future__ import annotations

import argparse
from pathlib import Path

from bdrn.v2_features.config import V2Config
from bdrn.v2_features.run import run_experiment


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", type=Path, default=Path("configs/v2_features"))
    parser.add_argument("--folds", nargs="+", default=["0", "1", "2"])
    parser.add_argument("--data-dir", type=Path, default=Path("data/prepared"))
    parser.add_argument("--splits", type=Path, default=Path("splits/folds.json"))
    parser.add_argument("--output-root", type=Path, default=Path("results/v2_runs"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache/v2"))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    config_paths = sorted(args.configs.glob("*.json"))
    if not config_paths:
        raise FileNotFoundError(f"no JSON configs found in {args.configs}")
    total = len(config_paths) * len(args.folds)
    current = 0
    for config_path in config_paths:
        config = V2Config.from_json(config_path)
        for raw_fold in args.folds:
            current += 1
            fold = "full" if raw_fold == "full" else int(raw_fold)
            print("\n" + "=" * 78)
            print(f"V2 MATRIX RUN {current}/{total}")
            print(f"config: {config_path.name}")
            print(f"fold:   {fold}")
            print("=" * 78)
            run_experiment(
                config,
                fold,
                args.data_dir,
                args.splits,
                args.output_root,
                args.cache_dir,
                args.device,
            )


if __name__ == "__main__":
    main()
