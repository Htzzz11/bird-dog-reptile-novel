# V1 configurations

Owner: Kien Giang. Used by `python -m bdrn.v1_supervised.train --config <file>`; any key can be
overridden with `--set key=value`. Defaults are in `DEFAULTS` in `src/bdrn/v1_supervised/train.py`.

| File | What | Folds |
|---|---|---|
| `cnn_scratch.json` | 4-stage CNN from scratch, strong augmentation, wd, dropout, early stopping | 0-5, full |
| `resnet50_ft.json` | ImageNet ResNet-50 fine-tuned at 128 px, lower backbone LR | 0-5, full |
| `ablation_resnet50_no_aug.json` | ... without augmentation | 0-5 |
| `ablation_resnet50_basic_aug.json` | ... crop + flip only | 0-5 |
| `ablation_resnet50_no_wd.json` | ... without weight decay | 0-5 |
| `ablation_resnet50_no_dropout.json` | ... without dropout | 0-5 |
| `ablation_resnet50_no_es.json` | ... without early stopping (all epochs) | 0-5 |

The leave-one-fold-out evaluator needs at least two folds; all six give the most stable numbers.
