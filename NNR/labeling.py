"""Validated intervention-effect labels for NNR.

Labels are built only from matched treatment/control outcomes.  Observational
correlations, hardcoded multipliers and heuristic "this looks useful" scores
never produce a positive label.  When required evidence is missing the label
status is explicitly ``UNAVAILABLE`` and ``utility_score`` is ``None``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Sequence

from NNR.enums import (
    CONTROL_CATEGORIES,
    CanonicalIntervention,
    InterventionValidationError,
    canonicalize_intervention,
    canonicalize_record,
)

MAX_SAMPLING_GAP_S = 8.0
WINDOW_TOLERANCE_S = 0.5

METRIC_UNITS: dict[str, str] = {
    "p50_ms": "milliseconds",
    "p90_ms": "milliseconds",
    "rps": "requests_per_second",
    "error_pct": "percent",
    "cpu_quota_util_pct": "percent_of_quota",
    "mem_mb": "megabytes",
}

METRIC_DIRECTIONS: dict[str, str] = {
    "p50_ms": "lower_is_better",
    "p90_ms": "lower_is_better",
    "rps": "higher_is_better",
    "error_pct": "lower_is_better",
    "cpu_quota_util_pct": "lower_is_better",
    "mem_mb": "neutral_higher_footprint",
}

#: Documented, training-only utility weights.  These convert normalized
#: *measured* effects into a relative label; they are not intervention-effect
#: estimates themselves.
LABEL_WEIGHTS: dict[str, float] = {
    "p50_ms": 1.0,
    "p90_ms": 0.5,
    "rps": 0.5,
    "error_pct": 1.0,
    "cpu_quota_util_pct": 0.25,
    "cost": 1.0,
    "risk": 1.0,
    "resource": 0.25,
}

UTILITY_LABEL_SCHEMA: dict[str, str] = {
    "label_id": "stable identifier derived from pair_id and canonical intervention",
    "episode_id": "independent fault-injection episode / experiment ID",
    "pair_id": "treatment/control matched pair identifier",
    "intervention": "canonical intervention identifier",
    "action_id": "mandatory action identifier (never fabricated)",
    "predicted_improvement": "weighted sum of normalized measured DiD effects",
    "resource_consumption": "measured memory/resource footprint change",
    "intervention_cost": "documented cost of the applied intervention",
    "operational_risk": "documented operational risk in [0, 1]",
    "configuration_feasibility": "whether the applied configuration was feasible",
    "utility_score": "relative label; None when evidence is unavailable",
    "status": "available | unavailable | invalid",
    "evidence_status": "provenance of the underlying outcome data",
}


class LabelStatus(str, Enum):
    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"
    INVALID = "invalid"


@dataclass(frozen=True)
class MetricEffect:
    metric: str
    unit: str
    direction: str
    treatment_delta: float
    control_delta: float
    did: float
    normalized_did: float | None
    improvement: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "unit": self.unit,
            "direction": self.direction,
            "treatment_delta": round(self.treatment_delta, 6),
            "control_delta": round(self.control_delta, 6),
            "did": round(self.did, 6),
            "normalized_did": (
                round(self.normalized_did, 6) if self.normalized_did is not None else None
            ),
            "improvement": self.improvement,
        }


@dataclass(frozen=True)
class UtilityLabel:
    label_id: str
    episode_id: str
    pair_id: str
    action_id: str
    intervention: str
    status: LabelStatus
    issues: tuple[str, ...] = ()
    metric_effects: tuple[MetricEffect, ...] = ()
    predicted_improvement: float | None = None
    resource_consumption: float | None = None
    intervention_cost: float | None = None
    operational_risk: float | None = None
    configuration_feasibility: bool | None = None
    utility_score: float | None = None
    evidence_status: str | None = None

    @property
    def available(self) -> bool:
        return self.status is LabelStatus.AVAILABLE and self.utility_score is not None

    def as_dict(self) -> dict[str, Any]:
        return {
            "label_id": self.label_id,
            "episode_id": self.episode_id,
            "pair_id": self.pair_id,
            "action_id": self.action_id,
            "intervention": self.intervention,
            "status": self.status.value,
            "issues": list(self.issues),
            "metric_effects": [m.as_dict() for m in self.metric_effects],
            "predicted_improvement": self.predicted_improvement,
            "resource_consumption": self.resource_consumption,
            "intervention_cost": self.intervention_cost,
            "operational_risk": self.operational_risk,
            "configuration_feasibility": self.configuration_feasibility,
            "utility_score": self.utility_score,
            "evidence_status": self.evidence_status,
        }


@dataclass(frozen=True)
class LabelBatch:
    labels: tuple[UtilityLabel, ...]
    issues: tuple[str, ...] = ()
    n_available: int = 0

    @property
    def all_available(self) -> bool:
        return bool(self.labels) and self.n_available == len(self.labels)


def _finite(value: Any, name: str, issues: list[str]) -> float | None:
    if value is None:
        issues.append(f"missing telemetry value: {name}")
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        issues.append(f"non-numeric telemetry value: {name}")
        return None
    if result != result or result in (float("inf"), float("-inf")):
        issues.append(f"non-finite telemetry value: {name}")
        return None
    return result


def _parse_ts(value: Any) -> float | None:
    from datetime import datetime

    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        text = str(value).replace("Z", "+00:00")
        return datetime.fromisoformat(text).timestamp()
    except ValueError:
        return None


def validate_pair(
    treatment: Mapping[str, Any],
    control: Mapping[str, Any],
    *,
    require_validated_evidence: bool = True,
) -> tuple[list[str], CanonicalIntervention, str]:
    """Validate a matched pair and return (issues, canonical intervention, pair_id)."""

    issues: list[str] = []
    t = canonicalize_record(treatment)
    c = canonicalize_record(control)

    pair_id = t.get("pair_id")
    if not isinstance(pair_id, str) or not pair_id.strip():
        issues.append("missing pair_id on treatment")
        pair_id = ""
    elif pair_id.strip() != str(c.get("pair_id") or "").strip():
        issues.append(
            f"mismatched pair IDs: {pair_id!r} != {c.get('pair_id')!r}"
        )

    if str(t.get("treatment_assignment") or "").strip().lower() != "treatment":
        issues.append("treatment record is not labelled treatment")
    if str(c.get("treatment_assignment") or "").strip().lower() != "control":
        issues.append("control record is not labelled control")

    t_iv = canonicalize_intervention(t.get("intervention"), field="intervention")
    c_iv = canonicalize_intervention(c.get("intervention"), field="intervention")
    if not c_iv.is_control:
        issues.append(f"control arm has intervention {c_iv.value!r}")
    if not t_iv.is_treatment:
        issues.append(f"treatment arm has control intervention {t_iv.value!r}")

    scope = str(t.get("effect_scope") or "").strip()
    if t_iv.is_combined:
        if scope != "combined_intervention":
            issues.append("combined intervention not labelled effect_scope=combined_intervention")
    elif scope == "combined_intervention":
        issues.append("combined effect assigned to an individual intervention")

    for name, rec in (("treatment", t), ("control", c)):
        if str(rec.get("experiment_validity") or "").strip().lower() != "valid":
            issues.append(f"{name} experiment is not valid")
        evidence = str(rec.get("evidence_status") or "").strip()
        if require_validated_evidence and evidence != "validated_campaign":
            issues.append(
                f"{name} evidence_status={evidence!r} is not validated measured outcome data"
            )
        if rec.get("is_observational") is True:
            issues.append(f"{name} record is observational, not an intervention outcome")
        if rec.get("is_synthetic") is True or "synthetic" in str(rec.get("source_type") or "").lower():
            issues.append(f"{name} record is synthetic")
        if (
            rec.get("is_forecast_outcome") is True
            or str(rec.get("outcome_source") or "").strip().lower() in ("forecast", "predicted", "simulated")
        ):
            issues.append(f"{name} outcome is forecast-generated, not an observed outcome")

    t_start = _parse_ts(t.get("start_timestamp"))
    t_iv_ts = _parse_ts(t.get("intervention_timestamp"))
    t_end = _parse_ts(t.get("end_timestamp"))
    c_start = _parse_ts(c.get("start_timestamp"))
    c_iv_ts = _parse_ts(c.get("intervention_timestamp"))
    c_end = _parse_ts(c.get("end_timestamp"))
    if None in (t_start, t_iv_ts, t_end, c_start, c_iv_ts, c_end):
        issues.append("missing intervention timestamps on one or both arms")
    else:
        for name, start, iv_ts, end in (
            ("treatment", t_start, t_iv_ts, t_end),
            ("control", c_start, c_iv_ts, c_end),
        ):
            if not (start < iv_ts < end):
                issues.append(f"{name} intervention timestamp outside experiment window")
        if abs((t_iv_ts - t_start) - (c_iv_ts - c_start)) > WINDOW_TOLERANCE_S:
            issues.append("inconsistent pre-intervention windows between arms")
        if abs((t_end - t_iv_ts) - (c_end - c_iv_ts)) > WINDOW_TOLERANCE_S:
            issues.append("inconsistent post-intervention windows between arms")

    for name, rec in (("treatment", t), ("control", c)):
        gap = rec.get("max_step_gap_s")
        if gap is None:
            issues.append(f"missing sampling-interval evidence for {name}")
        else:
            gap_val = _finite(gap, f"{name}.max_step_gap_s", issues)
            if gap_val is not None and gap_val > MAX_SAMPLING_GAP_S:
                issues.append(
                    f"invalid sampling interval for {name}: {gap_val}s > {MAX_SAMPLING_GAP_S}s"
                )
    return issues, t_iv, pair_id.strip()


def build_utility_label(
    treatment: Mapping[str, Any],
    control: Mapping[str, Any],
    *,
    norm_stats: Mapping[str, Mapping[str, float]] | None = None,
    weights: Mapping[str, float] | None = None,
    require_validated_evidence: bool = True,
) -> UtilityLabel:
    """Build one validated utility label from a treatment/control pair."""

    t = canonicalize_record(treatment)
    c = canonicalize_record(control)
    weights_map = dict(LABEL_WEIGHTS)
    weights_map.update(dict(weights or {}))
    issues, iv, pair_id = validate_pair(
        t, c, require_validated_evidence=require_validated_evidence
    )

    action_id = t["action_id"]
    episode_id = str(t.get("episode_id") or t.get("experiment_id") or "").strip()
    if not episode_id:
        issues.append("missing episode_id/experiment_id")
    label_id = f"{pair_id or action_id}:{iv.value}"

    metric_effects: list[MetricEffect] = []
    for metric in METRIC_UNITS:
        t_pre = _finite(t.get(f"pre_{metric}"), f"treatment.pre_{metric}", issues)
        t_post = _finite(t.get(f"post_{metric}"), f"treatment.post_{metric}", issues)
        c_pre = _finite(c.get(f"pre_{metric}"), f"control.pre_{metric}", issues)
        c_post = _finite(c.get(f"post_{metric}"), f"control.post_{metric}", issues)
        if None in (t_pre, t_post, c_pre, c_post):
            continue
        t_delta = t_post - t_pre
        c_delta = c_post - c_pre
        did = t_delta - c_delta
        direction = METRIC_DIRECTIONS[metric]
        if direction == "lower_is_better":
            improvement = did < 0
        elif direction == "higher_is_better":
            improvement = did > 0
        else:
            improvement = False
        normalized = None
        stats = (norm_stats or {}).get(metric)
        if stats is not None:
            mean = _finite(stats.get("mean"), f"norm_stats.{metric}.mean", issues)
            std = _finite(stats.get("std"), f"norm_stats.{metric}.std", issues)
            if mean is not None and std is not None:
                if std <= 0:
                    issues.append(f"non-positive normalization std for {metric}")
                else:
                    normalized = (did - mean) / std
        else:
            issues.append(f"missing training-only normalization stats for {metric}")
        metric_effects.append(
            MetricEffect(
                metric=metric,
                unit=METRIC_UNITS[metric],
                direction=direction,
                treatment_delta=t_delta,
                control_delta=c_delta,
                did=did,
                normalized_did=normalized,
                improvement=improvement,
            )
        )

    cost = _finite(
        t.get("iv_cost", t.get("cost")), "intervention cost", issues
    )
    risk = _finite(t.get("operational_risk"), "operational_risk", issues)
    if risk is not None and not (0.0 <= risk <= 1.0):
        issues.append("operational_risk outside [0, 1]")
    feasible = t.get("configuration_feasible")
    if feasible is None:
        issues.append("missing configuration_feasibility")
        feasible_flag = None
    else:
        feasible_flag = bool(feasible)
        if not feasible_flag:
            issues.append("intervention configuration was not feasible")

    if issues:
        status = LabelStatus.INVALID if any(
            "not labelled" in x or "mismatched" in x or "unknown" in x
            or "not validated" in x or "observational" in x
            for x in issues
        ) else LabelStatus.UNAVAILABLE
        return UtilityLabel(
            label_id=label_id,
            episode_id=episode_id,
            pair_id=pair_id,
            action_id=action_id,
            intervention=iv.value,
            status=status,
            issues=tuple(issues),
            metric_effects=tuple(metric_effects),
            intervention_cost=cost,
            operational_risk=risk,
            configuration_feasibility=feasible_flag,
            evidence_status=str(t.get("evidence_status") or "") or None,
        )

    improvement_score = sum(
        weights_map[m.metric] * m.normalized_did
        for m in metric_effects
        if m.normalized_did is not None and m.improvement
        and m.metric != "mem_mb"
    )
    footprint_metric = next(
        (m for m in metric_effects if m.metric == "mem_mb" and m.normalized_did is not None),
        None,
    )
    resource_consumption = (
        max(0.0, footprint_metric.normalized_did) if footprint_metric else 0.0
    )
    utility = (
        improvement_score
        - weights_map["cost"] * (cost or 0.0)
        - weights_map["risk"] * (risk or 0.0)
        - weights_map["resource"] * resource_consumption
    )
    if utility != utility or utility in (float("inf"), float("-inf")):
        return UtilityLabel(
            label_id=label_id,
            episode_id=episode_id,
            pair_id=pair_id,
            action_id=action_id,
            intervention=iv.value,
            status=LabelStatus.UNAVAILABLE,
            issues=("non-finite computed utility",),
            metric_effects=tuple(metric_effects),
            evidence_status=str(t.get("evidence_status") or "") or None,
        )

    return UtilityLabel(
        label_id=label_id,
        episode_id=episode_id,
        pair_id=pair_id,
        action_id=action_id,
        intervention=iv.value,
        status=LabelStatus.AVAILABLE,
        metric_effects=tuple(metric_effects),
        predicted_improvement=round(improvement_score, 6),
        resource_consumption=round(resource_consumption, 6),
        intervention_cost=cost,
        operational_risk=risk,
        configuration_feasibility=feasible_flag,
        utility_score=round(utility, 6),
        evidence_status=str(t.get("evidence_status") or "") or None,
    )


def build_utility_labels(
    records: Sequence[Mapping[str, Any]],
    *,
    norm_stats: Mapping[str, Mapping[str, float]] | None = None,
    require_validated_evidence: bool = True,
) -> LabelBatch:
    """Group records by pair_id and build one label per matched pair."""

    issues: list[str] = []
    grouped: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        pair_id = str(rec.get("pair_id") or "").strip()
        if not pair_id:
            issues.append(f"missing pair_id in record {rec.get('action_id')!r}")
            continue
        canonical = canonicalize_record(rec)
        grouped.setdefault(pair_id, []).append(canonical)

    labels: list[UtilityLabel] = []
    for pair_id, rows in grouped.items():
        treatments = [r for r in rows if str(r.get("treatment_assignment")).lower() == "treatment"]
        controls = [r for r in rows if str(r.get("treatment_assignment")).lower() == "control"]
        if len(treatments) != 1 or len(controls) != 1:
            issues.append(
                f"pair {pair_id}: expected exactly one treatment and one control, "
                f"got {len(treatments)}/{len(controls)}"
            )
            continue
        labels.append(
            build_utility_label(
                treatments[0],
                controls[0],
                norm_stats=norm_stats,
                require_validated_evidence=require_validated_evidence,
            )
        )
    return LabelBatch(
        labels=tuple(labels),
        issues=tuple(issues),
        n_available=sum(1 for label in labels if label.available),
    )
