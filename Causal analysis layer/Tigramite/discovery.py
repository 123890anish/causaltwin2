"""Tigramite PCMCI and PCMCI+ causal discovery runner."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from tigramite import data_processing as pp
from tigramite.pcmci import PCMCI

from .assumptions import get_tigramite_assumptions
from .ci_tests import select_ci_test


@dataclass
class TigramiteDiscoveryResult:
    algorithm_used: str
    ci_test_used: str
    ci_selection_rationale: str
    assumptions: list[str]
    relationships: list[dict[str, Any]]
    statistical_evidence: dict[str, Any]


def _apply_multiple_testing_correction(p_values: list[float], method: str) -> list[float]:
    if not p_values:
        return []
    m = len(p_values)
    if method == "none":
        return [float(p) for p in p_values]
    if method == "bonferroni":
        return [min(1.0, float(p) * m) for p in p_values]

    # Benjamini-Hochberg FDR
    indexed = sorted(enumerate(p_values), key=lambda item: item[1])
    adjusted = [0.0] * m
    running_min = 1.0
    for rank_idx in range(m - 1, -1, -1):
        orig_idx, p_val = indexed[rank_idx]
        bh_val = min(1.0, float(p_val) * m / (rank_idx + 1))
        running_min = min(running_min, bh_val)
        adjusted[orig_idx] = round(running_min, 6)
    return adjusted


def run_tigramite_discovery(
    data_matrix: np.ndarray,
    data_mask: np.ndarray,
    variable_names: list[str],
    *,
    algorithm: str = "auto",
    ci_test: str = "auto",
    tau_max: int = 3,
    alpha_level: float = 0.05,
    fdr_method: str = "fdr_bh",
) -> TigramiteDiscoveryResult:
    """Run Tigramite PCMCI+ (default) or PCMCI and return structured evidence."""
    n_obs, n_vars = data_matrix.shape
    effective_tau_max = max(1, min(tau_max, max(1, (n_obs - 5) // 4)))

    chosen_algo = "pcmci_plus" if algorithm == "auto" else algorithm
    ci_sel = select_ci_test(ci_test, data_matrix, data_mask)

    has_mask = int(data_mask.sum()) > 0
    dataframe = pp.DataFrame(
        data_matrix,
        mask=data_mask if has_mask else None,
        var_names=variable_names,
    )

    pcmci = PCMCI(dataframe=dataframe, cond_ind_test=ci_sel.instance, verbosity=0)

    if chosen_algo == "pcmci":
        results = pcmci.run_pcmci(
            tau_min=1,
            tau_max=effective_tau_max,
            pc_alpha=alpha_level,
        )
    else:
        chosen_algo = "pcmci_plus"
        results = pcmci.run_pcmciplus(
            tau_min=0,
            tau_max=effective_tau_max,
            pc_alpha=alpha_level,
        )

    graph = results["graph"]
    val_matrix = results["val_matrix"]
    p_matrix = results["p_matrix"]

    raw_links: list[dict[str, Any]] = []
    seen_undirected: set[tuple[int, int, int]] = set()

    for i in range(n_vars):
        for j in range(n_vars):
            for tau in range(0 if chosen_algo == "pcmci_plus" else 1, effective_tau_max + 1):
                link = str(graph[i, j, tau]).strip()
                if not link:
                    continue

                # Directed link i -> j at lag tau
                if link == "-->":
                    raw_links.append(
                        {
                            "source_variable": variable_names[i],
                            "target_variable": variable_names[j],
                            "time_lag": int(tau),
                            "edge_type": "directed",
                            "test_statistic": round(float(val_matrix[i, j, tau]), 6),
                            "p_value": round(float(p_matrix[i, j, tau]), 6),
                            "selected_method": chosen_algo,
                            "ci_test_used": ci_sel.name,
                            "supporting_observations": int(n_obs - effective_tau_max),
                            "discovery_status": "CANDIDATE_CAUSAL_RELATIONSHIP",
                        }
                    )
                # Contemporaneous unresolved orientation (o-o or x-x)
                elif tau == 0 and link in {"o-o", "x-x", "---"}:
                    pair = (min(i, j), max(i, j), tau)
                    if pair in seen_undirected:
                        continue
                    seen_undirected.add(pair)
                    raw_links.append(
                        {
                            "source_variable": variable_names[i],
                            "target_variable": variable_names[j],
                            "time_lag": 0,
                            "edge_type": "unresolved_contemporaneous",
                            "test_statistic": round(float(val_matrix[i, j, tau]), 6),
                            "p_value": round(float(p_matrix[i, j, tau]), 6),
                            "selected_method": chosen_algo,
                            "ci_test_used": ci_sel.name,
                            "supporting_observations": int(n_obs),
                            "discovery_status": "CANDIDATE_CAUSAL_RELATIONSHIP",
                        }
                    )

    adj_p_values = _apply_multiple_testing_correction(
        [item["p_value"] for item in raw_links],
        fdr_method,
    )
    for item, adj_p in zip(raw_links, adj_p_values):
        item["adjusted_p_value"] = adj_p
        if fdr_method != "none" and adj_p > alpha_level:
            item["discovery_status"] = "CORRELATION_ONLY"

    return TigramiteDiscoveryResult(
        algorithm_used=chosen_algo,
        ci_test_used=ci_sel.name,
        ci_selection_rationale=ci_sel.rationale,
        assumptions=get_tigramite_assumptions(chosen_algo, ci_sel.name),
        relationships=raw_links,
        statistical_evidence={
            "alpha_level": alpha_level,
            "fdr_method": fdr_method,
            "tau_max": effective_tau_max,
            "total_observations": int(n_obs),
            "candidate_links_found": len(raw_links),
            "ci_selection_rationale": ci_sel.rationale,
        },
    )
