"""Constructs separate Service Dependency, Time-Series Causal, and Time-Expanded graphs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import networkx as nx


@dataclass
class CausalGraphBundle:
    service_dependency_graph: nx.DiGraph
    time_series_causal_graph: nx.MultiDiGraph
    time_expanded_dag: nx.DiGraph
    summary_directed_graph: nx.DiGraph


def build_causal_graphs(
    *,
    variables: Sequence[str],
    variable_to_service: dict[str, str],
    service_dependencies: Sequence[tuple[str, str]],
    discovered_relationships: Sequence[dict[str, Any]],
    is_experimental: bool = False,
) -> CausalGraphBundle:
    """Build distinct service dependency, time-series causal, and time-expanded graphs."""
    # 1. Service Dependency Graph (microservice topology)
    service_graph = nx.DiGraph(graph_type="service_dependency")
    for svc in set(variable_to_service.values()):
        service_graph.add_node(svc, node_type="microservice")
    for src_svc, dst_svc in service_dependencies:
        service_graph.add_edge(src_svc, dst_svc, relation="depends_on")

    # 2. Time-Series Causal Graph (MultiDiGraph: supports lag>0, lag=0, and unresolved)
    ts_graph = nx.MultiDiGraph(graph_type="time_series_causal")
    for var in variables:
        ts_graph.add_node(
            var,
            node_type="telemetry_variable",
            service=variable_to_service.get(var, "unknown"),
        )

    # 3. Summary directed graph (for cycle inspection; may be cyclic!)
    summary_graph = nx.DiGraph(graph_type="summary_directed")
    for var in variables:
        summary_graph.add_node(var, service=variable_to_service.get(var, "unknown"))

    # 4. Time-Expanded DAG (unrolled t-tau -> t; lagged edges always point forward in time)
    max_lag = max([int(r.get("time_lag", 0)) for r in discovered_relationships] + [1])
    time_dag = nx.DiGraph(graph_type="time_expanded_dag")
    for var in variables:
        for t in range(max_lag + 1):
            time_dag.add_node(f"{var}@t-{t}" if t > 0 else f"{var}@t", variable=var, lag=t)

    for rel in discovered_relationships:
        src = rel["source_variable"]
        dst = rel["target_variable"]
        lag = int(rel["time_lag"])
        edge_type = rel["edge_type"]
        status = (
            "EXPERIMENTALLY_SUPPORTED"
            if is_experimental and edge_type == "directed"
            else ("UNRESOLVED" if edge_type == "unresolved_contemporaneous" else rel["discovery_status"])
        )

        attrs = {
            "time_lag": lag,
            "edge_type": edge_type,
            "test_statistic": rel["test_statistic"],
            "p_value": rel["p_value"],
            "adjusted_p_value": rel.get("adjusted_p_value"),
            "selected_method": rel["selected_method"],
            "ci_test_used": rel["ci_test_used"],
            "supporting_observations": rel["supporting_observations"],
            "evidence_status": status,
        }
        ts_graph.add_edge(src, dst, key=f"lag_{lag}_{edge_type}", **attrs)

        if edge_type == "directed":
            summary_graph.add_edge(src, dst, **attrs)
            src_node = f"{src}@t-{lag}" if lag > 0 else f"{src}@t"
            dst_node = f"{dst}@t"
            if src_node != dst_node:
                # Only add lag=0 edge to time_dag if it does not introduce a cycle
                time_dag.add_edge(src_node, dst_node, **attrs)
                if lag == 0 and not nx.is_directed_acyclic_graph(time_dag):
                    time_dag.remove_edge(src_node, dst_node)

    return CausalGraphBundle(
        service_dependency_graph=service_graph,
        time_series_causal_graph=ts_graph,
        time_expanded_dag=time_dag,
        summary_directed_graph=summary_graph,
    )
