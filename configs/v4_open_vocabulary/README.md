# V4 configurations

Owner: Joseph Zou.

- `clip_b32_prompt_ensemble.json`: primary B/32 prompt-ensemble experiment.
- `clip_b32_single_prompt.json`: controlled prompt-ensemble ablation.
- `clip_l14_prompt_ensemble.json`: backbone-capacity ablation.
- `vocabulary.json`: fixed external-text candidates. It contains no images or test-derived text.

The candidate vocabulary is shared by every fold. It must not be edited after looking at fold or
test predictions. Run the three validation configurations before selecting one full-test model.
