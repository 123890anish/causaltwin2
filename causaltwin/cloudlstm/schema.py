"""Canonical telemetry schemas and leakage-prevention checks for CloudLSTM."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

CANONICAL_TELEMETRY_SCHEMA: dict[str, dict[str, str]] = {
    "cpu": {"meaning": "Processor usage", "unit": "%"},
    "mem": {"meaning": "Memory consumption", "unit": "MB"},
    "latency_p50": {"meaning": "Median request latency", "unit": "ms"},
    "latency_p90": {"meaning": "High-percentile latency", "unit": "ms"},
    "rps": {"meaning": "Incoming request throughput", "unit": "RPS"},
    "error_rate": {"meaning": "Failed request percentage", "unit": "%"},
    "replicas": {"meaning": "Active replicas", "unit": "count"},
    "db_latency": {"meaning": "Database response time", "unit": "ms"},
}

RCAEVAL_TARGET_FEATURES: tuple[str, ...] = ("cpu", "mem", "latency_p50", "latency_p90")

FORBIDDEN_LEAKAGE_COLUMNS: frozenset[str] = frozenset(
    {
        "inject_time",
        "fault_type",
        "root_cause_service",
        "root_cause_label",
        "fault_active",
        "is_fault_window",
        "eval_verified",
        "post_intervention_label",
    }
)


@dataclass(frozen=True)
class FeatureSchema:
    input_features: tuple[str, ...]
    target_features: tuple[str, ...]
    units: dict[str, str]


def check_missing_feature_leakage(feature_names: Sequence[str]) -> None:
    """Reject any future-derived, fault-label, or evaluation-only columns from model inputs."""
    leaked = [f for f in feature_names if f in FORBIDDEN_LEAKAGE_COLUMNS]
    if leaked:
        raise ValueError(f"Leakage-prone columns forbidden in CloudLSTM inputs: {leaked}")


def build_feature_schema(
    input_features: Sequence[str],
    target_features: Sequence[str] | None = None,
) -> FeatureSchema:
    """Validate feature names against canonical telemetry schema and forbid leakage columns."""
    check_missing_feature_leakage(input_features)
    targets = tuple(target_features) if target_features is not None else tuple(input_features)
    check_missing_feature_leakage(targets)

    unknown_in = [f for f in input_features if f not in CANONICAL_TELEMETRY_SCHEMA]
    unknown_out = [f for f in targets if f not in CANONICAL_TELEMETRY_SCHEMA]
    if unknown_in or unknown_out:
        raise ValueError(f"Unknown telemetry features: inputs={unknown_in}, targets={unknown_out}")

    units = {f: CANONICAL_TELEMETRY_SCHEMA[f]["unit"] for f in dict.fromkeys([*input_features, *targets])}
    return FeatureSchema(input_features=tuple(input_features), target_features=targets, units=units)
