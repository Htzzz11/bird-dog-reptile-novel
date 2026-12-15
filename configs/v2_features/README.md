# V2 experiment configurations

These files lock the settings for Joseph's pretrained-feature experiments.

Start with the smallest validation run:

```bash
uv run python -m bdrn.v2_features.run \
  --config configs/v2_features/clip_b32_frozen.json \
  --fold 0
```

Run folds 0, 1, and 2 for every configuration:

```bash
uv run python -m bdrn.v2_features.run_all --folds 0 1 2
```

Run one final test prediction after choosing the best configuration from validation:

```bash
uv run python -m bdrn.v2_features.run \
  --config configs/v2_features/clip_b32_frozen.json \
  --fold full
```

Prepared data belongs in `data/prepared/`. Feature caches go to `data/cache/v2/`, and outputs go
to `results/v2_runs/`. All three directories are ignored by git.
