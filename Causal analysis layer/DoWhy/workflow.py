"""4-stage DoWhy causal inference workflow (Model, Identify, Estimate, Refute)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import networkx as nx
import pandas as pd

from .estimation import estimate_causal_effect
from .identification import build_and_identify
from .refutation import run_refutations


@dataclass
class DoWhyResult:
    treatment: str
    outcome: str
    identifiability_status: str
    identified_estimand: str | None
    estimation_method: str | None
    estimated_effect: float | None
    confidence_interval: list[float] | None
    standard_error: float | None
    refutation_results: list[dict[str, Any]]
    causal_assumptions: list[str]
    final_evidence_status: str


def run_dowhy_workflow(
    df: pd.DataFrame,
    *,
    treatment: str,
    outcome: str,
    common_causes: list[str],
    causal_graph: nx.DiGraph | None = None,
    is_experimental: bool = False,
    random_seed: int = 42,
) -> DoWhyResult:
    """Execute Model -> Identify -> Estimate -> Refute without overclaiming causality."""
    assumptions = [
        "Positivity: all confounder strata have non-zero probability of treatment levels.",
        "Consistency / SUTVA: no hidden treatment variations or cross-unit interference.",
        "Conditional exchangeability: no unmeasured confounders beyond the adjustment set.",
        (
            "Controlled intervention data provided."
            if is_experimental
            else "Observational data only: refutation checks robustness but does NOT prove causality."
        ),
    ]

    ident = build_and_identify(
        df,
        treatment=treatment,
        outcome=outcome,
        common_causes=common_causes,
        causal_graph=causal_graph,
    )

    if not ident.identifiable or ident.model is None or ident.identified_estimand is None:
        return DoWhyResult(
            treatment=treatment,
            outcome=outcome,
            identifiability_status=ident.identifiability_status,
            identified_estimand=None,
            estimation_method=None,
            estimated_effect=None,
            confidence_interval=None,
            standard_error=None,
            refutation_results=[],
            causal_assumptions=assumptions,
            final_evidence_status=ident.identifiability_status,
        )

    est = estimate_causal_effect(
        ident.model,
        ident.identified_estimand,
        df,
        treatment,
    )
    refs = run_refutations(
        ident.model,
        ident.identified_estimand,
        est.estimate_obj,
        random_seed=random_seed,
    )

    final_status = (
        "EXPERIMENTALLY_SUPPORTED" if is_experimental else "EFFECT_ESTIMATED"
    )

    return DoWhyResult(
        treatment=treatment,
        outcome=outcome,
        identifiability_status="EFFECT_IDENTIFIED",
        identified_estimand=str(ident.identified_estimand).strip(),
        estimation_method=est.estimation_method,
        estimated_effect=est.estimated_effect,
        confidence_interval=est.confidence_interval,
        standard_error=est.standard_error,
        refutation_results=refs,
        causal_assumptions=assumptions,
        final_evidence_status=final_status,
    )
