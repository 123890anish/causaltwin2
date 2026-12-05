"""Deterministic, evidence-gated explanation engine for CausalTwin."""

from explanation.consistency import check_consistency
from explanation.evidence_collector import assess, overall_status
from explanation.rationale_generator import VIOLATION_TEXT, forecast_table, generate_rationale
from explanation.report_builder import build_report
from explanation.schemas import (
    CausalEvidence,
    EvidenceBundle,
    EvidenceStatus,
    ForecastEvidence,
    InterventionEvidence,
    OptimizationEvidence,
)

__all__ = [
    "CausalEvidence",
    "EvidenceBundle",
    "EvidenceStatus",
    "ForecastEvidence",
    "InterventionEvidence",
    "OptimizationEvidence",
    "VIOLATION_TEXT",
    "assess",
    "build_report",
    "check_consistency",
    "forecast_table",
    "generate_rationale",
    "overall_status",
]
