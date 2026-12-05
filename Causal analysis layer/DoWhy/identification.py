"""Stage 1 & 2: DoWhy CausalModel construction and causal effect identification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import networkx as nx
import pandas as pd
from dowhy import CausalModel


@dataclass
class IdentificationResult:
    model: CausalModel | None
    identified_estimand: Any | None
    identifiable: bool
    identifiability_status: str
    reason: str


def build_and_identify(
    df: pd.DataFrame,
    *,
    treatment: str,
    outcome: str,
    common_causes: list[str],
    causal_graph: nx.DiGraph | None = None,
) -> IdentificationResult:
    """Build a DoWhy CausalModel and run identification before any estimation."""
    if treatment not in df.columns or outcome not in df.columns:
        return IdentificationResult(
            model=None,
            identified_estimand=None,
            identifiable=False,
            identifiability_status="NOT_IDENTIFIABLE",
            reason=f"Treatment '{treatment}' or outcome '{outcome}' not present in dataset.",
        )

    valid_causes = [c for c in common_causes if c in df.columns and c not in {treatment, outcome}]
    extra_graph_obs = (
        [str(n) for n in causal_graph.nodes if str(n) in df.columns]
        if causal_graph is not None
        else []
    )
    clean_cols = list(dict.fromkeys([treatment, outcome, *valid_causes, *extra_graph_obs]))
    clean_df = df[clean_cols].dropna()

    if len(clean_df) < 20:
        return IdentificationResult(
            model=None,
            identified_estimand=None,
            identifiable=False,
            identifiability_status="INSUFFICIENT_DATA",
            reason=f"Only {len(clean_df)} complete rows available for DoWhy modeling.",
        )

    # Construct an explicit DAG for DoWhy
    if causal_graph is not None and nx.is_directed_acyclic_graph(causal_graph):
        graph_for_dowhy = causal_graph.copy()
        for c in valid_causes:
            if c not in graph_for_dowhy:
                graph_for_dowhy.add_node(c)
            graph_for_dowhy.add_edge(c, treatment)
            graph_for_dowhy.add_edge(c, outcome)
        if not nx.is_directed_acyclic_graph(graph_for_dowhy):
            graph_for_dowhy = None
    else:
        graph_for_dowhy = None

    if graph_for_dowhy is not None:
        # Check if treatment has a directed path to outcome or if unidentifiable
        model = CausalModel(
            data=clean_df,
            treatment=treatment,
            outcome=outcome,
            graph=graph_for_dowhy,
        )
    else:
        model = CausalModel(
            data=clean_df,
            treatment=treatment,
            outcome=outcome,
            common_causes=valid_causes if valid_causes else None,
        )

    identified = model.identify_effect(proceed_when_unidentifiable=False)

    # DoWhy marks unidentifiable estimands when no backdoor/iv/frontdoor estimand is found
    backdoor_vars = identified.get_backdoor_variables() if hasattr(identified, "get_backdoor_variables") else None
    estimand_str = str(identified)
    if "No valid" in estimand_str or (
        not identified.estimands.get("backdoor")
        and not identified.estimands.get("iv")
        and not identified.estimands.get("frontdoor")
    ):
        return IdentificationResult(
            model=model,
            identified_estimand=identified,
            identifiable=False,
            identifiability_status="NOT_IDENTIFIABLE",
            reason="No valid backdoor, instrumental variable, or frontdoor estimand found from the causal graph.",
        )

    return IdentificationResult(
        model=model,
        identified_estimand=identified,
        identifiable=True,
        identifiability_status="EFFECT_IDENTIFIED",
        reason=f"Identified via backdoor adjustment set: {backdoor_vars}",
    )
