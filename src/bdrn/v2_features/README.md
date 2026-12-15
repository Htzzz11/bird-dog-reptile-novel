# V2 - Pretrained features and open-set scoring

**Owner:** Joseph Zou

## Scope

- Extract and cache CLIP ViT-B/32, CLIP ViT-L/14, and DINOv2 features.
- Compare frozen features with partial fine-tuning.
- Train classifiers on the shared folds.
- Compute Mahalanobis and k-nearest-neighbor novelty scores at superclass and subclass levels.
- Write standard fold-validation and full-test output files.

## First complete pipeline

1. Load fold 0 through the shared loader.
2. Cache frozen CLIP ViT-B/32 embeddings.
3. Fit the embedding classifier and Mahalanobis statistics using only fold 0 training images.
4. Write `fold0_val.npz` using the shared interface.
5. Run the shared scorer before adding another backbone or novelty method.

## Status

- [x] CLIP ViT-B/32 embedding pipeline
- [x] Mahalanobis novelty implementation
- [x] k-NN novelty implementation
- [x] CLIP ViT-L/14 embedding pipeline
- [x] DINOv2 embedding pipeline
- [x] Partial fine-tuning pipeline
- [x] Standard output validation and writing
- [ ] Fold results
- [ ] Locked report row and ablation table

## Code map

| File | Purpose |
|---|---|
| `config.py` | Validated experiment settings |
| `data.py` | Prepared NPZ and shared-fold loading |
| `backbones.py` | CLIP and DINOv2 loading |
| `features.py` | Batched feature extraction and caching |
| `classifiers.py` | Frozen linear probes and partial fine-tuning |
| `novelty.py` | Mahalanobis and k-NN novelty scores |
| `output.py` | Standard output validation and writing |
| `run.py` | One configuration on one fold or the full split |
| `run_all.py` | The complete configuration matrix |

The implementation is complete, but the experiment boxes remain open until verified runs produce
saved outputs and report metrics.
