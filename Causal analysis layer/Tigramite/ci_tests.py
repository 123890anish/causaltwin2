"""Conditional independence test selection for Tigramite."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import pearsonr, spearmanr
from tigramite.independence_tests.parcorr import ParCorr


@dataclass(frozen=True)
class CITestSelection:
    name: str
    instance: Any
    rationale: str


def _detect_nonlinearity(data_matrix: np.ndarray, data_mask: np.ndarray) -> bool:
    """Heuristic check: large divergence between |Spearman| and |Pearson| suggests nonlinearity."""
    n_vars = data_matrix.shape[1]
    max_gap = 0.0
    for i in range(n_vars):
        for j in range(i + 1, n_vars):
            valid = (data_mask[:, i] == 0) & (data_mask[:, j] == 0)
            if valid.sum() < 25:
                continue
            x = data_matrix[valid, i]
            y = data_matrix[valid, j]
            if np.std(x) < 1e-9 or np.std(y) < 1e-9:
                continue
            p_corr = abs(float(pearsonr(x, y).statistic))
            s_corr = abs(float(spearmanr(x, y).statistic))
            if not (np.isnan(p_corr) or np.isnan(s_corr)):
                max_gap = max(max_gap, abs(s_corr - p_corr))
    return max_gap >= 0.18


def select_ci_test(
    requested: str,
    data_matrix: np.ndarray,
    data_mask: np.ndarray,
) -> CITestSelection:
    """Select an appropriate Tigramite conditional independence test."""
    n_obs = data_matrix.shape[0]
    mask_type = "y" if int(data_mask.sum()) > 0 else None

    if requested == "parcorr":
        return CITestSelection(
            name="ParCorr",
            instance=ParCorr(significance="analytic", mask_type=mask_type),
            rationale="Explicitly requested ParCorr for linear partial correlation testing.",
        )
    if requested == "gpdc":
        try:
            from tigramite.independence_tests.gpdc import GPDC

            return CITestSelection(
                name="GPDC",
                instance=GPDC(significance="analytic", mask_type=mask_type),
                rationale="Explicitly requested GPDC for nonlinear Gaussian-process distance correlation.",
            )
        except ImportError:
            return CITestSelection(
                name="ParCorr",
                instance=ParCorr(significance="analytic", mask_type=mask_type),
                rationale="GPDC unavailable (missing dcor); fell back to ParCorr.",
            )
    if requested == "cmiknn":
        from tigramite.independence_tests.cmiknn import CMIknn

        return CITestSelection(
            name="CMIknn",
            instance=CMIknn(significance="shuffle_test", knn=0.1, mask_type=mask_type),
            rationale="Explicitly requested CMIknn for nonparametric conditional mutual information.",
        )

    # Auto-selection based on data characteristics
    is_nonlinear = _detect_nonlinearity(data_matrix, data_mask)
    if is_nonlinear and n_obs >= 120:
        try:
            from tigramite.independence_tests.gpdc import GPDC

            return CITestSelection(
                name="GPDC",
                instance=GPDC(significance="analytic", mask_type=mask_type),
                rationale="Auto-selected GPDC: Spearman-vs-Pearson divergence indicates nonlinear structure with sufficient samples.",
            )
        except ImportError:
            pass
    if is_nonlinear and n_obs < 120:
        return CITestSelection(
            name="ParCorr",
            instance=ParCorr(significance="analytic", mask_type=mask_type),
            rationale="Auto-selected ParCorr: sample size < 120 limits nonparametric power; linear approximation used with caution.",
        )
    return CITestSelection(
        name="ParCorr",
        instance=ParCorr(significance="analytic", mask_type=mask_type),
        rationale="Auto-selected ParCorr: linear partial correlation is well-powered and assumptions are appropriate.",
    )
