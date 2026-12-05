"""Constrained optimization layer for CausalTwin interventions."""

try:
    from optimization.adapter import to_candidate_action
except ImportError:  # pragma: no cover - stdlib fallback when numpy is absent
    to_candidate_action = None  # type: ignore[assignment]
from optimization.config import load_limits
from optimization.constraints import CHECKS_RUN, check_constraints
from optimization.optimizer import optimize_interventions
from optimization.schemas import ActionHistory, CandidateAction, OperationalLimits

__all__ = [
    "ActionHistory",
    "CHECKS_RUN",
    "CandidateAction",
    "OperationalLimits",
    "check_constraints",
    "load_limits",
    "optimize_interventions",
    "to_candidate_action",
]
