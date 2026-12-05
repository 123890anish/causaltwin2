"""Loader bridging Django causal_engine with the root 'Causal analysis layer' package."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_CAUSAL_LAYER_DIR = str(_REPO_ROOT / "Causal analysis layer")

if _CAUSAL_LAYER_DIR not in sys.path:
    sys.path.insert(0, _CAUSAL_LAYER_DIR)

from DoWhy import DoWhyResult, run_dowhy_workflow  # noqa: E402
from NetworkX import (  # noqa: E402
    CausalGraphBundle,
    GraphValidationReport,
    build_causal_graphs,
    serialize_graph_bundle,
    validate_causal_graphs,
)
from Tigramite import (  # noqa: E402
    TigramiteDiscoveryResult,
    run_tigramite_discovery,
)

__all__ = [
    "CausalGraphBundle",
    "DoWhyResult",
    "GraphValidationReport",
    "TigramiteDiscoveryResult",
    "build_causal_graphs",
    "run_dowhy_workflow",
    "run_tigramite_discovery",
    "serialize_graph_bundle",
    "validate_causal_graphs",
]
