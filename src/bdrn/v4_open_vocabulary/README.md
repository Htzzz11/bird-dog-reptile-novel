# V4 - Open-vocabulary CLIP

**Owner:** Joseph Zou

## Method

V4 is a zero-shot CLIP method. It ensembles several text templates for every official class and
for a fixed external-text vocabulary. Closed-set probabilities are masked to the classes available
in each shared fold. Novelty is the margin between the best or log-mean-exp candidate prompt and
the corresponding known-class prompts:

```text
novel-super score = evidence(other animals and objects) - evidence(bird, dog, reptile)
novel-sub score(k) = evidence(unseen names under k) - evidence(known subclasses under k)
```

The output also contains a zero-shot max-softmax baseline. All three raw score families are passed
to the same leave-one-fold-out calibration and Dirichlet label-shift scorer used by V0-V3.

External text is permitted. Extra labeled image datasets require separate course-staff confirmation.
This implementation uses no extra images and never estimates statistics from validation or test
images. The vocabulary is fixed before scoring and is identical in all folds.

## Run

One validation configuration on all six folds:

```bash
uv run python -m bdrn.v4_open_vocabulary.run \
  --config configs/v4_open_vocabulary/clip_b32_prompt_ensemble.json \
  --folds all
```

The complete validation matrix:

```bash
caffeinate -i uv run python -m bdrn.v4_open_vocabulary.run_all
```

Score a completed run using the printed run directory:

```bash
uv run python scripts/score.py outputs/v4_clip_b32_prompt_ensemble/<run> \
  --temperature both --draws 200 --out results/tables/scores
```

After choosing the configuration only from validation results, run it on all folds and test images:

```bash
caffeinate -i uv run python -m bdrn.v4_open_vocabulary.run \
  --config configs/v4_open_vocabulary/<selected>.json \
  --folds all full
```

## Status

- [x] Prompt templates and alias ensembling
- [x] Fixed candidate vocabulary
- [x] CLIP image- and text-feature caches
- [x] Superclass prompt-margin scores
- [x] Subclass-conditional prompt-margin scores
- [x] Zero-shot max-softmax ablation
- [x] Shared standard output files and metadata
- [x] V2 comparison/report-table generator
- [ ] Locked fold results, selected full-test output, and generated report table
