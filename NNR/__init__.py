"""Neural Network Ranker (NNR) with hard safety constraints for CausalTwin.

NNR UtilityMLP is disabled/archived in the active recommendation pipeline (Phase 7)
until sufficient real measured intervention data and verified evaluation exist.
Deterministic Multi-Criteria Decision Analysis (MCDA) is the active ranking mechanism.
"""

from NNR.enums import (
    INTERVENTION_ENUM_VERSION,
    CanonicalIntervention,
    InterventionType,
    InterventionValidationError,
    canonicalize_intervention,
)

try:
    from NNR.schema import (
        FEATURE_NAMES,
        FEATURE_SCHEMA_VERSION,
        METRICS,
        Intervention,
        TrajectoryBundle,
    )
except ImportError:  # pragma: no cover
    FEATURE_NAMES = ()  # type: ignore[assignment]
    FEATURE_SCHEMA_VERSION = "causaltwin_nnr_features_v1"
    METRICS = ("cpu", "mem", "latency_p99", "error_rate", "rps")  # type: ignore[assignment]
    Intervention = None  # type: ignore[assignment,misc]
    TrajectoryBundle = None  # type: ignore[assignment,misc]

PIPELINE_STATUS = "DISABLED_ARCHIVED_AWAITING_VALIDATED_DATA"
ACTIVE_IN_RECOMMENDATION_PIPELINE = False
ACTIVE_RANKING_MECHANISM = "MCDA"

__all__ = [
    "ACTIVE_IN_RECOMMENDATION_PIPELINE",
    "ACTIVE_RANKING_MECHANISM",
    "FEATURE_NAMES",
    "FEATURE_SCHEMA_VERSION",
    "INTERVENTION_ENUM_VERSION",
    "METRICS",
    "PIPELINE_STATUS",
    "CanonicalIntervention",
    "Intervention",
    "InterventionType",
    "InterventionValidationError",
    "TrajectoryBundle",
    "canonicalize_intervention",
]
