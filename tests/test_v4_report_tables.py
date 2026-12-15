"""Tests for generated V4 comparison tables."""

import pandas as pd
import pytest

from bdrn.v4_open_vocabulary.report_tables import V4_ORDER, comparison_rows, latex_table, number_macros


def row(model, ce, score="prompt_lme_margin"):
    return {
        "model": model,
        "scenario": "dirichlet",
        "super_score": "knn10" if model.startswith("v2_") else score,
        "sub_score": "knn10" if model.startswith("v2_") else score,
        "temperature": True,
        "ce_super": ce,
        "ce_sub": ce + 0.1,
        "acc_super": 90 + ce,
        "acc_sub": 80 + ce,
        "auroc_super": 95 + ce,
        "auroc_sub": 85 + ce,
    }


def test_comparison_selects_best_rows_and_renders_latex():
    rows = [row("v2_dinov2_small_frozen", 0.2), row("v2_clip_b32_frozen", 0.4)]
    rows += [row(model, 0.1 + index / 10) for index, model in enumerate(V4_ORDER)]
    rows.append(row(V4_ORDER[0], 0.8, "zeroshot_msp"))
    selected = comparison_rows(pd.DataFrame(rows))
    assert selected.model.tolist() == ["v2_dinov2_small_frozen", *V4_ORDER]
    table = latex_table(selected)
    assert "V4 open-vocabulary prompt ablations" in table
    assert "prompt-LME/prompt-LME" in table
    macros = number_macros(selected)
    assert "\\VFourBestModel" in macros
    assert "\\VFourDeltaCE" in macros


def test_comparison_requires_every_v4_ablation():
    rows = pd.DataFrame([row("v2_dinov2_small_frozen", 0.2), row(V4_ORDER[0], 0.1)])
    with pytest.raises(ValueError, match="missing scored V4"):
        comparison_rows(rows)
