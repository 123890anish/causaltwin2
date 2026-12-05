"""Layer 2 (Causal Analysis Layer) pytest suite using Tigramite, NetworkX, and DoWhy."""

from __future__ import annotations

import numpy as np
import pandas as pd

from causal_engine.loader import (
    build_causal_graphs,
    run_dowhy_workflow,
    run_tigramite_discovery,
    validate_causal_graphs,
)


def test_reverse_direction_not_falsely_discovered(rng: np.random.Generator) -> None:
    n = 240
    x = rng.normal(0, 1, n)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 1.4 * x[t - 1] + rng.normal(0, 0.25)

    mat = np.column_stack([x, y])
    res = run_tigramite_discovery(
        mat, np.zeros_like(mat, dtype=int), ["x", "y"], algorithm="pcmci", ci_test="parcorr", tau_max=2
    )
    forward = [
        r for r in res.relationships
        if r["source_variable"] == "x" and r["target_variable"] == "y" and r["time_lag"] == 1
    ]
    reverse = [
        r for r in res.relationships
        if r["source_variable"] == "y" and r["target_variable"] == "x"
        and r["discovery_status"] == "CANDIDATE_CAUSAL_RELATIONSHIP"
    ]
    assert len(forward) == 1
    assert len(reverse) == 0


def test_multiple_simultaneous_causes_discovered(rng: np.random.Generator) -> None:
    n = 250
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 1.1 * x1[t - 1] + 0.9 * x2[t - 1] + rng.normal(0, 0.3)

    mat = np.column_stack([x1, x2, y])
    res = run_tigramite_discovery(
        mat, np.zeros_like(mat, dtype=int), ["x1", "x2", "y"], algorithm="pcmci", ci_test="parcorr", tau_max=2
    )
    sources = {
        r["source_variable"]
        for r in res.relationships
        if r["target_variable"] == "y" and r["discovery_status"] == "CANDIDATE_CAUSAL_RELATIONSHIP"
    }
    assert {"x1", "x2"}.issubset(sources)


def test_missing_dependency_paths_detected_in_networkx() -> None:
    bundle = build_causal_graphs(
        variables=["v1", "v2"],
        variable_to_service={"v1": "svc-isolated-a", "v2": "svc-isolated-b"},
        service_dependencies=[],
        discovered_relationships=[],
    )
    val = validate_causal_graphs(bundle)
    assert val.service_dependency_paths == []
    assert val.service_graph_is_dag is True


def test_pcmci_plus_preserves_contemporaneous_relationships(rng: np.random.Generator) -> None:
    n = 220
    x = rng.normal(0, 1, n)
    y = 1.2 * x + rng.normal(0, 0.2, n)  # instantaneous lag=0 coupling
    mat = np.column_stack([x, y])
    res = run_tigramite_discovery(
        mat, np.zeros_like(mat, dtype=int), ["x", "y"], algorithm="pcmci_plus", ci_test="parcorr", tau_max=2
    )
    lag0 = [r for r in res.relationships if r["time_lag"] == 0]
    assert len(lag0) >= 1
    # Must never force unsupported direction when orientation is ambiguous
    assert lag0[0]["edge_type"] in {"directed", "unresolved_contemporaneous"}


def test_dowhy_confidence_interval_and_refutations(rng: np.random.Generator) -> None:
    n = 350
    conf = rng.normal(5.0, 1.5, n)
    treat = 0.7 * conf + rng.normal(0, 1.0, n)
    outcome = -2.0 * treat + 1.2 * conf + rng.normal(0, 0.5, n)
    df = pd.DataFrame({"conf": conf, "treat": treat, "outcome": outcome})

    res = run_dowhy_workflow(
        df,
        treatment="treat",
        outcome="outcome",
        common_causes=["conf"],
        is_experimental=False,
        random_seed=42,
    )
    assert res.identifiability_status == "EFFECT_IDENTIFIED"
    assert res.estimated_effect is not None
    assert abs(res.estimated_effect - (-2.0)) < 0.25
    assert res.confidence_interval is not None and len(res.confidence_interval) == 2
    assert res.confidence_interval[0] < res.estimated_effect < res.confidence_interval[1]
    ref_names = {r["refuter_name"] for r in res.refutation_results}
    assert ref_names == {"placebo_treatment_refuter", "random_common_cause", "data_subset_refuter"}
    assert any("does NOT prove causality" in a for a in res.causal_assumptions)
