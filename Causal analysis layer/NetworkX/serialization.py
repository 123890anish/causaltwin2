"""Versioned JSON serialization for NetworkX causal graphs."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import networkx as nx

from .graph_builder import CausalGraphBundle
from .validation import GraphValidationReport


def _serialize_graph(graph: nx.Graph) -> dict[str, Any]:
    return {
        "nodes": [{"id": str(n), **attrs} for n, attrs in graph.nodes(data=True)],
        "edges": [
            {"source": str(u), "target": str(v), **attrs}
            for u, v, attrs in graph.edges(data=True)
        ],
    }


def serialize_graph_bundle(
    bundle: CausalGraphBundle,
    validation: GraphValidationReport,
    *,
    version: int = 1,
) -> dict[str, Any]:
    """Serialize all graph views + validation metadata with a deterministic content hash."""
    payload = {
        "version": version,
        "service_dependency_graph": _serialize_graph(bundle.service_dependency_graph),
        "time_series_causal_graph": _serialize_graph(bundle.time_series_causal_graph),
        "time_expanded_dag": _serialize_graph(bundle.time_expanded_dag),
        "validation": {
            "summary_is_dag": validation.summary_is_dag,
            "summary_cycles": validation.summary_cycles,
            "time_expanded_is_dag": validation.time_expanded_is_dag,
            "service_graph_is_dag": validation.service_graph_is_dag,
            "unresolved_edge_count": validation.unresolved_edge_count,
            "ancestors_by_variable": validation.ancestors_by_variable,
            "descendants_by_variable": validation.descendants_by_variable,
            "service_dependency_paths": validation.service_dependency_paths,
        },
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:16]
    payload["content_hash"] = digest
    return payload
