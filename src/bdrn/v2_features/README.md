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

- [ ] CLIP ViT-B/32 embeddings
- [ ] Mahalanobis novelty
- [ ] k-NN novelty
- [ ] CLIP ViT-L/14
- [ ] DINOv2
- [ ] Partial fine-tuning
- [ ] Standard output files
- [ ] Fold results
- [ ] Locked report row and ablation table
