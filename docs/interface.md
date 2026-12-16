# Interface spec: data, folds, and model output files

Status: **draft v0.1 (2026-12-07)**, owner Tianzhi. Every model in the project reads data and writes
outputs in the formats below, so calibration, the prior correction, ensembling and the report tables
work on any model without changes. If something here doesn't fit your model, raise it before
working around it.

## 1. Labels and indices

We keep the official indices from `superclass_mapping.csv` and `subclass_mapping.csv`.

| Level | Indices | Novel |
|---|---|---|
| Superclass | 0 bird, 1 dog, 2 reptile | 3 |
| Subclass | 0–86 (29 per superclass, see `subclass_mapping.csv`) | 87 |

**Leaf space** (used internally by the probability model, eq. 1 in the proposal), 91 leaves:

| Leaf | Meaning |
|---|---|
| 0–86 | the known subclass with the same index |
| 87 | novel subclass of bird |
| 88 | novel subclass of dog |
| 89 | novel subclass of reptile |
| 90 | novel superclass |

Models never output leaves directly; the leaf model builds them from the files in section 4.

## 2. Data

From the shared drive, `bdrn/prepared/`:

| File | Contents |
|---|---|
| `train.npz` | `images` uint8 (6288, 64, 64, 3) RGB · `image` str (6288,) e.g. `"0.jpg"` · `super` int (6288,) · `sub` int (6288,) |
| `test.npz` | `images` uint8 (11180, 64, 64, 3) RGB · `image` str (11180,) `"0.jpg"` … `"11179.jpg"` in numeric order |

Resizing and normalization (e.g. to 224×224 for CLIP) are up to each model.

## 3. Folds

`folds.json` is generated once with a fixed seed and committed to git. Nobody makes their own split.

- **6 folds.** Fold *f* holds out superclass *f* mod 3 entirely (each superclass twice), plus 9 of the
  29 subclasses (about 30%) of each of the other two superclasses.
- **Folds 0, 1, 2** hold out bird, dog and reptile respectively, so an expensive model can run only
  those three and still cover every superclass.
- **Known classes** of a fold = the 2 remaining superclasses and their 20 remaining subclasses each.
- **Train** = 80% of the images of known subclasses.
- **Val** = the other 20% of known-subclass images (seen), plus every image of a held-out subclass
  (novel subclass) or the held-out superclass (novel superclass).
- **`full`** = all 6288 training images, used for the model that predicts the test set.

Each fold entry in `folds.json`:

```json
{"fold": 0, "held_out_super": 0, "held_out_subs": [3, 17, ...],
 "known_supers": [1, 2], "known_subs": [...], "train": ["12.jpg", ...], "val": ["0.jpg", ...]}
```

Class frequencies on val are resampled from a Dirichlet at scoring time (novel fraction up to 0.8).
That is the scorer's job; models just predict every val image.

## 4. Model output files

One `.npz` per (model run, split). Arrays are always **full width** (3 superclasses, 87 subclasses),
with **0 in the columns of classes the fold did not train on**. Row *i* is the image `image[i]`.

| Key | Shape, dtype | Required | Meaning |
|---|---|---|---|
| `image` | (N,) str | yes | image file names, same order as the rows |
| `p_super` | (N, 3) float32 | yes | closed-set p(superclass \| x) over the fold's known superclasses; rows sum to 1 |
| `p_sub` | (N, 87) float32 | yes | closed-set p(subclass \| x) over the fold's known subclasses; rows sum to 1 |
| `logit_super`, `logit_sub` | (N, 3), (N, 87) float32 | if the model has logits | pre-softmax outputs, for temperature scaling |
| `nov_super__<name>` | (N,) float32 | at least one | novelty score for "novel superclass" |
| `nov_sub__<name>` | (N, 3) float32 | at least one | novelty score for "novel subclass", one column per superclass k (score given that the image is in k); 0 for unknown superclasses |

Rules for the arrays:

- If the model has no separate superclass head, set `p_super` to the block sums of `p_sub`.
- **Higher novelty score = more likely novel.** Negate scores such as max-softmax probability.
- `<name>` says what the score is, e.g. `nov_super__msp`, `nov_sub__mahalanobis`, `nov_sub__knn10`.
  A model can store several; the calibration step picks and compares them.
- If a score doesn't depend on k, repeat it in all three columns of `nov_sub__<name>`.
- Novelty scores are **raw**. Do not turn them into probabilities; Platt scaling is done centrally
  on the folds, so every score is calibrated the same way.

## 5. Where files go

On the shared drive, `bdrn/outputs/<model>/<run>/`:

```
outputs/resnet50_ft/2026-12-09_a1b2c3d/
  meta.json
  fold0_val.npz ... fold5_val.npz   (or fold0-2 only)
  full_test.npz
```

- `<model>`: short lowercase name (`clip_b32_linear`, `dinov2_knn`, `cnn_scratch`).
- `<run>`: date plus git commit hash. Never overwrite a run; make a new one.
- `meta.json`: model name, owner, git commit, backbone, key hyperparameters, seed, which folds
  were run, which novelty scores are included, and a one-line note.

Example of writing a file:

```python
np.savez_compressed(path, image=image, p_super=p_super, p_sub=p_sub,
                    nov_super__msp=-p_super.max(1), nov_sub__msp=np.repeat(-p_sub.max(1, keepdims=True), 3, 1))
```

## 6. Rules everyone follows

1. **No leakage.** Anything fitted to data (weights, class means, covariances, k-NN banks,
   thresholds) uses only the fold's `train` images. Hyperparameters are chosen on fold `val`,
   never on the test set.
2. **Each test image is predicted on its own** (confirmed by our mentor). No statistics from the
   test set: no test-time BatchNorm updates, no clustering or EM over test images. Test-time
   augmentation of a single image is fine.
3. **External text is allowed** (confirmed): class names, prompts, WordNet. Pretrained weights are
   fine. No extra labelled image datasets unless we confirm it first.
4. **Test outputs come from the `full` model**, trained on all training images with the
   hyperparameters picked on the folds.
5. **Submissions** are made only by the scoring script, from output files, so every leaderboard
   number traces back to a run folder.

## 7. Leaderboard

- Site: https://nndl-leaderboard-2027.web.app (sign in with a Columbia or Barnard Google account).
- File: CSV with exactly the columns `image,superclass_index,subclass_index`, one row per test image
  (11,180 rows); superclass 3 = novel, subclass 87 = novel. Hard labels only, no probabilities.
  Ignore `data/example_test_predictions.csv` (older competition: 12,377 rows, another novel index).
- 5 graded submissions per team in total (format rejections don't count); use the same team name
  every time.
- Make the file with `scripts/make_submission.py` (`bdrn.shared.submission`), which checks it.
