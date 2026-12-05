"""Chronos-2 counterfactual forecasting package for CausalTwin.

Chronos-2 forecasting is archived/inactive in the active Qwen3 + MCDA recommendation pipeline (Phase 7).
Source code, checkpoints, and training reports are preserved. Mechanistic counterfactual
calculations in ``chronous.counterfactual_effect`` remain available only when backed by valid evidence.
"""

try:
    from chronous.schemas import ACTIONS, CTX_LEN, FREQ, MIN_LEN, PRED_LEN, QUANTILES, TARGETS
except ImportError:  # pragma: no cover
    TARGETS = ("cpu", "mem", "latency_p50", "latency_p90", "error_rate", "rps")  # type: ignore[assignment]
    ACTIONS = ("replicas", "cpu_limit", "mem_limit", "fault_active")  # type: ignore[assignment]
    QUANTILES = (0.1, 0.5, 0.9)  # type: ignore[assignment]
    CTX_LEN = 36
    PRED_LEN = 12
    MIN_LEN = 48
    FREQ = "1min"

PIPELINE_STATUS = "ARCHIVED_INACTIVE"
ACTIVE_IN_RECOMMENDATION_PIPELINE = False
COUNTERFACTUAL_MECHANISTIC_STATUS = "ACTIVE_WHEN_EVIDENCE_VALID"

__all__ = [
    "ACTIONS",
    "ACTIVE_IN_RECOMMENDATION_PIPELINE",
    "COUNTERFACTUAL_MECHANISTIC_STATUS",
    "CTX_LEN",
    "FREQ",
    "MIN_LEN",
    "PIPELINE_STATUS",
    "PRED_LEN",
    "QUANTILES",
    "TARGETS",
]
