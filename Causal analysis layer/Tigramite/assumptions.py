"""Explicit causal discovery assumptions for Tigramite PCMCI and PCMCI+."""

from __future__ import annotations


def get_tigramite_assumptions(algorithm: str, ci_test_name: str) -> list[str]:
    """Return explicit assumptions that must hold for valid causal interpretation."""
    assumptions = [
        "Time-series stationarity: causal mechanisms and noise distributions do not drift across the analysis window.",
        "Causal sufficiency: all common causes of the analyzed variables are included in the variable set.",
        "No feedback faster than the sampling interval unless captured by contemporaneous edges in PCMCI+.",
        "Markov and faithfulness conditions hold between the causal graph and conditional independencies.",
    ]
    if algorithm == "pcmci":
        assumptions.append(
            "PCMCI (lagged-only) assumes no instantaneous (lag=0) causal effects."
        )
    else:
        assumptions.append(
            "PCMCI+ contemporaneous (lag=0) edges with unresolved orientation (o-o / x-x) are preserved as ambiguous rather than forced."
        )

    if ci_test_name == "ParCorr":
        assumptions.append(
            "ParCorr assumes approximately linear relationships and Gaussian/finite-variance noise."
        )
    elif ci_test_name in {"GPDC", "CMIknn"}:
        assumptions.append(
            f"{ci_test_name} supports nonlinear dependencies but requires larger sample sizes for statistical power."
        )
    return assumptions
