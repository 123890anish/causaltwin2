"""Graph validation, cycle detection, and DAG-safe path/ancestor queries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import networkx as nx

from .graph_builder import CausalGraphBundle


@dataclass
class GraphValidationReport:
    summary_is_dag: bool
    summary_cycles: list[list[str]]
    time_expanded_is_dag: bool
    service_graph_is_dag: bool
    unresolved_edge_count: int
    ancestors_by_variable: dict[str, list[str]]
    descendants_by_variable: dict[str, list[str]]
    service_dependency_paths: list[dict[str, Any]]


def validate_causal_graphs(bundle: CausalGraphBundle) -> GraphValidationReport:
    """Validate directed consistency, cycles, and compute DAG-safe ancestors/descendants."""
    summary_is_dag = nx.is_directed_acyclic_graph(bundle.summary_directed_graph)
    summary_cycles = (
        [] if summary_is_dag else list(nx.simple_cycles(bundle.summary_directed_graph))
    )
    time_expanded_is_dag = nx.is_directed_acyclic_graph(bundle.time_expanded_dag)
    service_is_dag = nx.is_directed_acyclic_graph(bundle.service_dependency_graph)

    unresolved_count = sum(
        1
        for _, _, data in bundle.time_series_causal_graph.edges(data=True)
        if data.get("edge_type") == "unresolved_contemporaneous"
    )

    # Use DAG algorithms ONLY when the directed graph satisfies DAG assumptions
    ancestors_map: dict[str, list[str]] = {}
    descendants_map: dict[str, list[str]] = {}
    if summary_is_dag:
        for node in bundle.summary_directed_graph.nodes:
            ancestors_map[str(node)] = sorted(nx.ancestors(bundle.summary_directed_graph, node))
            descendants_map[str(node)] = sorted(nx.descendants(bundle.summary_directed_graph, node))
    elif time_expanded_is_dag:
        # Project from time-expanded DAG when summary graph has feedback cycles
        for node in bundle.summary_directed_graph.nodes:
            t_node = f"{node}@t"
            if t_node in bundle.time_expanded_dag:
                anc_vars = {
                    bundle.time_expanded_dag.nodes[a]["variable"]
                    for a in nx.ancestors(bundle.time_expanded_dag, t_node)
                    if "variable" in bundle.time_expanded_dag.nodes[a]
                }
                anc_vars.discard(str(node))
                ancestors_map[str(node)] = sorted(anc_vars)
            else:
                ancestors_map[str(node)] = []
            descendants_map[str(node)] = []

    service_paths: list[dict[str, Any]] = []
    services = list(bundle.service_dependency_graph.nodes)
    for src in services:
        for dst in services:
            if src == dst:
                continue
            if nx.has_path(bundle.service_dependency_graph, src, dst):
                paths = list(
                    nx.all_simple_paths(bundle.service_dependency_graph, src, dst, cutoff=4)
                )
                if paths:
                    service_paths.append(
                        {"source_service": src, "target_service": dst, "paths": paths}
                    )

    return GraphValidationReport(
        summary_is_dag=summary_is_dag,
        summary_cycles=summary_cycles,
        time_expanded_is_dag=time_expanded_is_dag,
        service_graph_is_dag=service_is_dag,
        unresolved_edge_count=unresolved_count,
        ancestors_by_variable=ancestors_map,
        descendants_by_variable=descendants_map,
        service_dependency_paths=service_paths,
    )
