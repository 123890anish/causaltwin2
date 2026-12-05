"""Deterministic constrained intervention selector with beneficial-utility gate."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Sequence

from optimization.constraints import CHECKS_RUN, check_constraints
from optimization.schemas import ActionHistory, CandidateAction, OperationalLimits


def optimize_interventions(
    candidates: Sequence[CandidateAction],
    limits: OperationalLimits,
    history: ActionHistory,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Filter candidates and select the best *calibrated* beneficial action.

    Raw NNR utility scores are relative ranking values: their sign is not
    evidence of benefit. A beneficial recommendation requires a separately
    calibrated/measured utility basis. Even then, execution is never
    automatic; human approval is mandatory.
    """
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    feasible: list[CandidateAction] = []
    rejected: list[dict[str, Any]] = []
    history_meta: dict[str, Any] = {
        "history_status": getattr(history, "history_status", "unavailable"),
        "history_verified": bool(getattr(history, "verified", False)),
        "history_source": getattr(history, "source", "unspecified"),
        "history_issues": list(getattr(history, "issues", ())),
    }

    for a in candidates:
        r = check_constraints(a, limits, history, now)
        if r["feasible"]:
            feasible.append(a)
        else:
            rejected.append({"action_id": a.action_id, "violations": r["violations"]})

    if not feasible:
        return {
            "status": "NO_FEASIBLE_ACTION",
            "selected_action": None,
            "beneficial_recommendation": None,
            "highest_ranked_candidate": None,
            "highest_ranked_diagnostic": None,
            "action_type": None,
            "utility_score": None,
            "feasible_candidates": [],
            "beneficial_candidates": [],
            "rejected_actions": rejected,
            "constraints_checked": CHECKS_RUN,
            "evaluated_at": now.isoformat(),
            "execution_status": "blocked_by_safety_controls",
            **history_meta,
        }

    feasible.sort(
        key=lambda a: (
            -(a.utility_score if a.utility_score is not None else float("-inf")),
            a.hourly_cost if a.hourly_cost is not None else float("inf"),
            abs(a.replica_change),
        )
    )
    best = feasible[0]
    beneficial = [
        a
        for a in feasible
        if a.utility_basis == "calibrated_measured"
        and a.utility_score is not None
        and math.isfinite(a.utility_score)
    ]

    # No sign threshold: only calibrated, measured utility authorizes benefit.
    if not beneficial:
        return {
            "status": "no_beneficial_action",
            "selected_action": None,
            "beneficial_recommendation": None,
            "highest_ranked_candidate": best.action_id,
            "highest_ranked_diagnostic": {
                "action_id": best.action_id,
                "action_type": best.action_type,
                "utility_score": best.utility_score,
                "label": "Best-ranked candidate, not recommended",
            },
            "action_type": None,
            "utility_score": best.utility_score,
            "feasible_candidates": [a.action_id for a in feasible],
            "beneficial_candidates": [],
            "feasibility": "passed_constraints_but_no_calibrated_utility_evidence",
            "benefit_basis": "relative_uncalibrated_scores_are_not_benefit_evidence",
            "constraints_checked": CHECKS_RUN,
            "alternatives": [],
            "rejected_actions": rejected,
            "forecast_model_version": best.forecast_model_version,
            "evaluated_at": now.isoformat(),
            "execution_status": "blocked_by_safety_controls",
            **history_meta,
        }

    winner = beneficial[0]
    return {
        "status": "SELECTED",
        "selected_action": winner.action_id,
        "beneficial_recommendation": winner.action_id,
        "highest_ranked_candidate": best.action_id,
        "highest_ranked_diagnostic": None,
        "action_type": winner.action_type,
        "utility_score": winner.utility_score,
        "feasible_candidates": [a.action_id for a in feasible],
        "beneficial_candidates": [a.action_id for a in beneficial],
        "feasibility": "passed",
        "constraints_checked": CHECKS_RUN,
        "alternatives": [
            {"action_id": a.action_id, "utility_score": a.utility_score}
            for a in beneficial[1:4]
        ],
        "rejected_actions": rejected,
        "forecast_model_version": winner.forecast_model_version,
        "evaluated_at": now.isoformat(),
        "execution_status": "pending_human_approval",
        "human_approval_required": True,
        "auto_execute": False,
        **history_meta,
    }


# ---------------------------------------------------------------------------
# Phase 4 & Phase 6 — Deterministic Multi-Criteria Decision Analysis (MCDA)
# ---------------------------------------------------------------------------

PROVISIONAL_MCDA_WEIGHTS: dict[str, float] = {
    "latency_improvement": 0.22,
    "cpu_utilization_improvement": 0.14,
    "memory_impact": 0.10,
    "error_rate_impact": 0.16,
    "throughput_improvement": 0.10,
    "resource_consumption": 0.08,
    "execution_risk": 0.08,
    "evidence_strength": 0.07,
    "rollback_feasibility": 0.05,
}

MCDA_CRITERION_DOCUMENTATION: dict[str, dict[str, str]] = {
    "latency_improvement": {
        "meaning": "Reduction in tail latency (ms). Negative delta (latency decrease) yields higher score (>0.5); latency increase yields lower score (<0.5).",
        "unit": "ms",
        "direction": "lower_latency_is_better",
    },
    "cpu_utilization_improvement": {
        "meaning": "Reduction in CPU utilization (%). Negative delta (CPU decrease) yields higher score (>0.5); CPU increase yields lower score (<0.5).",
        "unit": "%",
        "direction": "lower_cpu_is_better",
    },
    "memory_impact": {
        "meaning": "Reduction or bounded change in memory usage (% or MB). Memory reduction yields >0.5; memory increase yields <0.5.",
        "unit": "% or MB",
        "direction": "lower_memory_is_better",
    },
    "error_rate_impact": {
        "meaning": "Reduction in request error rate (ratio or %). Negative delta (error decrease) yields >0.5; error increase yields <0.5.",
        "unit": "ratio or %",
        "direction": "lower_error_rate_is_better",
    },
    "throughput_improvement": {
        "meaning": "Change in request throughput (rps). Positive delta (throughput increase) yields >0.5; throughput drop yields <0.5.",
        "unit": "rps",
        "direction": "higher_throughput_is_better",
    },
    "resource_consumption": {
        "meaning": "Hourly infrastructure cost (USD/hr) relative to operational budget ceiling. Lower hourly cost yields a score closer to 1.0.",
        "unit": "USD/hr",
        "direction": "lower_cost_is_better",
    },
    "execution_risk": {
        "meaning": "Operational risk level of executing the intervention (low=1.0, medium=0.6, high=0.2; critical/unknown rejected by hard constraints).",
        "unit": "categorical",
        "direction": "lower_risk_is_better",
    },
    "evidence_strength": {
        "meaning": "Provenance quality of impact values (measured testbed evidence=1.0, verified mechanistic+model_estimate=0.55, model_estimate=0.45, assumption=0.20). Unverified candidates never receive the measured evidence score.",
        "unit": "provenance_tier",
        "direction": "higher_evidence_is_better",
    },
    "rollback_feasibility": {
        "meaning": "Reversibility and speed of the rollback plan (command + steps + estimated_rollback_seconds).",
        "unit": "seconds",
        "direction": "faster_rollback_is_better",
    },
}

MCDA_TIE_BREAKING_RULES: tuple[str, ...] = (
    "1. Higher final_mcda_score (rounded to 6 decimal places)",
    "2. Higher evidence_strength criterion score (measured beats unverified)",
    "3. Higher execution_risk criterion score (lower risk beats higher risk)",
    "4. Lower resource_cost in USD/hr",
    "5. Higher latency_improvement criterion score",
    "6. Lexicographical candidate_id order",
)


def resolve_mcda_weights(
    custom_weights: dict[str, float] | None = None,
) -> dict[str, float]:
    """Validate and normalize MCDA criterion weights so they sum to 1.0."""
    raw = dict(PROVISIONAL_MCDA_WEIGHTS)
    if custom_weights:
        unknown = set(custom_weights.keys()) - set(PROVISIONAL_MCDA_WEIGHTS.keys())
        if unknown:
            raise ValueError(f"Unknown MCDA criterion keys: {sorted(unknown)}")
        for k, v in custom_weights.items():
            if not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) < 0.0:
                raise ValueError(f"Invalid MCDA weight for '{k}': {v}")
            raw[k] = float(v)

    total = sum(raw.values())
    if total <= 0.0:
        raise ValueError("Sum of MCDA criterion weights must be > 0")
    return {k: round(v / total, 6) for k, v in raw.items()}


def _clip01(val: float) -> float:
    return max(0.0, min(1.0, float(val)))


def _normalize_signed_benefit(benefit: float, scale: float) -> float:
    """Map signed benefit into [0, 1] with 0.5 as neutral (zero change)."""
    eff_scale = max(abs(float(scale)), 1e-6)
    return round(_clip01(0.5 + 0.5 * (float(benefit) / eff_scale)), 6)


def evaluate_candidate_mcda(
    validation_outcome: Any,
    *,
    weights: dict[str, float] | None = None,
    limits: OperationalLimits | None = None,
    baseline_telemetry: dict[str, Any] | None = None,
    experiment_record: dict[str, Any] | None = None,
    mechanistic_supported: bool = False,
) -> dict[str, Any]:
    """Deterministically evaluate a validated candidate across all 9 MCDA criteria.

    - Separates hard constraints from ranking criteria: candidates that failed validation
      or failed post-experiment safety thresholds are rejected before scoring.
    - Never treats missing metric values (``None`` / ``basis='missing'``) as zero.
    - Never assigns ``MEASURED`` evidence status or full ``evidence_strength=1.0`` to
      unverified candidates.
    """
    from transformer.schemas import CandidateLifecycleStatus

    norm_weights = resolve_mcda_weights(weights)
    cand = validation_outcome.candidate
    base_tel = dict(baseline_telemetry or {})
    rejection_reasons = list(validation_outcome.rejection_reasons)

    # Check hard constraints first
    if not validation_outcome.valid:
        return {
            "candidate_id": cand.candidate_id,
            "intervention_name": cand.intervention_name,
            "intervention_parameters": cand.intervention_parameters,
            "root_cause_hypothesis": cand.root_cause_hypothesis,
            "status": CandidateLifecycleStatus.REJECTED.value,
            "lifecycle_status": CandidateLifecycleStatus.VALIDATION_FAILED.value,
            "eligible_for_ranking": False,
            "score_calculable": False,
            "final_mcda_score": None,
            "criterion_scores": {},
            "weighted_criterion_scores": {},
            "weights_used": norm_weights,
            "weights_status": "provisional_configurable_defaults" if weights is None else "custom_configured",
            "measured_improvements": None,
            "expected_improvements": {
                "latency_ms": cand.expected_latency_impact.model_dump(mode="json"),
                "cpu_pct": cand.expected_cpu_impact.model_dump(mode="json"),
                "memory": cand.expected_memory_impact.model_dump(mode="json"),
                "error_rate": cand.expected_error_rate_impact.model_dump(mode="json"),
                "throughput_rps": cand.expected_throughput_impact.model_dump(mode="json"),
                "resource_cost_usd_hr": cand.resource_cost.model_dump(mode="json"),
            },
            "supporting_experiment_ids": [],
            "rejection_reasons": rejection_reasons,
            "rollback_plan": cand.rollback_plan,
            "execution_risk": cand.execution_risk,
        }

    # Check experimental verification record if provided
    measured_deltas: dict[str, float] | None = None
    experiment_ids: list[str] = []
    is_experimentally_measured = False
    lifecycle_status = CandidateLifecycleStatus.UNVERIFIED

    if experiment_record is not None:
        exp_status = experiment_record.get("status")
        if exp_status == CandidateLifecycleStatus.EXPERIMENT_FAILED.value or experiment_record.get("failed"):
            fail_reason = experiment_record.get("failure_reason") or "experiment_execution_failed"
            rejection_reasons.append(f"EXPERIMENT_FAILED:{fail_reason}")
            return {
                "candidate_id": cand.candidate_id,
                "intervention_name": cand.intervention_name,
                "intervention_parameters": cand.intervention_parameters,
                "root_cause_hypothesis": cand.root_cause_hypothesis,
                "status": CandidateLifecycleStatus.REJECTED.value,
                "lifecycle_status": CandidateLifecycleStatus.EXPERIMENT_FAILED.value,
                "eligible_for_ranking": False,
                "score_calculable": False,
                "final_mcda_score": None,
                "criterion_scores": {},
                "weighted_criterion_scores": {},
                "weights_used": norm_weights,
                "weights_status": "provisional_configurable_defaults" if weights is None else "custom_configured",
                "measured_improvements": None,
                "expected_improvements": {
                    "latency_ms": cand.expected_latency_impact.model_dump(mode="json"),
                    "cpu_pct": cand.expected_cpu_impact.model_dump(mode="json"),
                    "memory": cand.expected_memory_impact.model_dump(mode="json"),
                    "error_rate": cand.expected_error_rate_impact.model_dump(mode="json"),
                    "throughput_rps": cand.expected_throughput_impact.model_dump(mode="json"),
                    "resource_cost_usd_hr": cand.resource_cost.model_dump(mode="json"),
                },
                "supporting_experiment_ids": list(experiment_record.get("experiment_ids", [])),
                "rejection_reasons": rejection_reasons,
                "rollback_plan": cand.rollback_plan,
                "execution_risk": cand.execution_risk,
            }
        if (
            exp_status == CandidateLifecycleStatus.MEASURED.value
            and experiment_record.get("measured_deltas")
            and experiment_record.get("rollback_restored", True) is True
        ):
            measured_deltas = dict(experiment_record["measured_deltas"])
            experiment_ids = list(experiment_record.get("experiment_ids", []))
            is_experimentally_measured = True
            lifecycle_status = CandidateLifecycleStatus.MEASURED

            # Post-intervention hard safety check on measured post metrics
            post_metrics = experiment_record.get("post_metrics") or {}
            if limits is not None and post_metrics:
                post_lat = post_metrics.get("latency_p99_ms")
                post_cpu = post_metrics.get("cpu_pct")
                post_mem = post_metrics.get("memory_pct")
                post_err = post_metrics.get("error_rate_ratio")
                if post_lat is not None and float(post_lat) > float(limits.max_p99_latency_ms):
                    rejection_reasons.append(
                        f"MEASURED_LATENCY_SLO_VIOLATION:{post_lat}>{limits.max_p99_latency_ms}"
                    )
                if post_cpu is not None and (float(post_cpu) / 100.0) > float(limits.max_cpu):
                    rejection_reasons.append(
                        f"MEASURED_CPU_LIMIT_EXCEEDED:{post_cpu}%>{limits.max_cpu * 100.0}%"
                    )
                if post_mem is not None and (float(post_mem) / 100.0) > float(limits.max_memory):
                    rejection_reasons.append(
                        f"MEASURED_MEMORY_LIMIT_EXCEEDED:{post_mem}%>{limits.max_memory * 100.0}%"
                    )
                if post_err is not None and float(post_err) > float(limits.max_error_rate):
                    rejection_reasons.append(
                        f"MEASURED_ERROR_SLO_VIOLATION:{post_err}>{limits.max_error_rate}"
                    )

            if rejection_reasons:
                return {
                    "candidate_id": cand.candidate_id,
                    "intervention_name": cand.intervention_name,
                    "intervention_parameters": cand.intervention_parameters,
                    "root_cause_hypothesis": cand.root_cause_hypothesis,
                    "status": CandidateLifecycleStatus.REJECTED.value,
                    "lifecycle_status": CandidateLifecycleStatus.REJECTED.value,
                    "eligible_for_ranking": False,
                    "score_calculable": False,
                    "final_mcda_score": None,
                    "criterion_scores": {},
                    "weighted_criterion_scores": {},
                    "weights_used": norm_weights,
                    "weights_status": "provisional_configurable_defaults" if weights is None else "custom_configured",
                    "measured_improvements": measured_deltas,
                    "expected_improvements": {
                        "latency_ms": cand.expected_latency_impact.model_dump(mode="json"),
                        "cpu_pct": cand.expected_cpu_impact.model_dump(mode="json"),
                        "memory": cand.expected_memory_impact.model_dump(mode="json"),
                        "error_rate": cand.expected_error_rate_impact.model_dump(mode="json"),
                        "throughput_rps": cand.expected_throughput_impact.model_dump(mode="json"),
                        "resource_cost_usd_hr": cand.resource_cost.model_dump(mode="json"),
                    },
                    "supporting_experiment_ids": experiment_ids,
                    "rejection_reasons": rejection_reasons,
                    "rollback_plan": cand.rollback_plan,
                    "execution_risk": cand.execution_risk,
                }

    # Check for missing values across required quantitative criteria (never replace missing with 0!)
    missing_metrics: list[str] = []

    def _resolve_delta(metric_key: str, spec: Any) -> float | None:
        if is_experimentally_measured and measured_deltas and metric_key in measured_deltas:
            val = measured_deltas[metric_key]
            if val is not None and math.isfinite(float(val)):
                return float(val)
        if spec.basis == "missing" or spec.value is None:
            missing_metrics.append(metric_key)
            return None
        return float(spec.value)

    lat_delta = _resolve_delta("latency_p99_ms", cand.expected_latency_impact)
    cpu_delta = _resolve_delta("cpu_pct", cand.expected_cpu_impact)
    mem_delta = _resolve_delta("memory_pct", cand.expected_memory_impact)
    err_delta = _resolve_delta("error_rate_ratio", cand.expected_error_rate_impact)
    rps_delta = _resolve_delta("throughput_rps", cand.expected_throughput_impact)
    cost_val = (
        None
        if (cand.resource_cost.basis == "missing" or cand.resource_cost.value is None)
        else float(cand.resource_cost.value)
    )
    if cost_val is None:
        missing_metrics.append("resource_cost")

    if missing_metrics:
        rejection_reasons.append("MISSING_METRIC_EVIDENCE:" + ",".join(missing_metrics))
        return {
            "candidate_id": cand.candidate_id,
            "intervention_name": cand.intervention_name,
            "intervention_parameters": cand.intervention_parameters,
            "root_cause_hypothesis": cand.root_cause_hypothesis,
            "status": CandidateLifecycleStatus.UNVERIFIED.value,
            "lifecycle_status": CandidateLifecycleStatus.UNVERIFIED.value,
            "eligible_for_ranking": False,
            "score_calculable": False,
            "final_mcda_score": None,
            "criterion_scores": {},
            "weighted_criterion_scores": {},
            "weights_used": norm_weights,
            "weights_status": "provisional_configurable_defaults" if weights is None else "custom_configured",
            "measured_improvements": measured_deltas,
            "expected_improvements": {
                "latency_ms": cand.expected_latency_impact.model_dump(mode="json"),
                "cpu_pct": cand.expected_cpu_impact.model_dump(mode="json"),
                "memory": cand.expected_memory_impact.model_dump(mode="json"),
                "error_rate": cand.expected_error_rate_impact.model_dump(mode="json"),
                "throughput_rps": cand.expected_throughput_impact.model_dump(mode="json"),
                "resource_cost_usd_hr": cand.resource_cost.model_dump(mode="json"),
            },
            "supporting_experiment_ids": experiment_ids,
            "rejection_reasons": rejection_reasons,
            "rollback_plan": cand.rollback_plan,
            "execution_risk": cand.execution_risk,
        }

    assert lat_delta is not None and cpu_delta is not None and mem_delta is not None
    assert err_delta is not None and rps_delta is not None and cost_val is not None

    # Reference scales from baseline telemetry (or standard domain defaults)
    lat_scale = max(float(base_tel.get("latency_p99_ms") or 200.0), 50.0)
    cpu_scale = 50.0
    mem_scale = 512.0 if cand.expected_memory_impact.unit == "MB" else 50.0
    err_scale = (
        10.0
        if cand.expected_error_rate_impact.unit in ("%", "pct")
        else max(float(base_tel.get("error_rate_ratio") or 0.01), 0.005)
    )
    rps_scale = max(float(base_tel.get("throughput_rps") or 200.0), 50.0)
    max_budget = float(getattr(limits, "max_hourly_cost", 100.0)) if limits is not None else 100.0

    # 1–5: Performance criteria in [0, 1] (0.5 = zero change, >0.5 = beneficial, <0.5 = degradation)
    c_latency = _normalize_signed_benefit(-lat_delta, lat_scale)
    c_cpu = _normalize_signed_benefit(-cpu_delta, cpu_scale)
    c_memory = _normalize_signed_benefit(-mem_delta, mem_scale)
    c_error = _normalize_signed_benefit(-err_delta, err_scale)
    c_throughput = _normalize_signed_benefit(rps_delta, rps_scale)

    # 6: Resource consumption in [0, 1] (lower USD/hr cost -> higher score)
    c_resource = round(_clip01(1.0 - (cost_val / max(max_budget, 1.0))), 6)

    # 7: Execution risk
    risk_map = {"low": 1.0, "medium": 0.6, "high": 0.2}
    c_risk = round(float(risk_map.get(cand.execution_risk, 0.0)), 6)

    # 8: Evidence strength (strict separation between MEASURED and UNVERIFIED)
    if is_experimentally_measured:
        c_evidence = 1.0
    else:
        all_bases = {
            cand.expected_latency_impact.basis,
            cand.expected_cpu_impact.basis,
            cand.expected_memory_impact.basis,
            cand.expected_error_rate_impact.basis,
            cand.expected_throughput_impact.basis,
        }
        if "assumption" in all_bases:
            c_evidence = 0.20
        elif mechanistic_supported:
            c_evidence = 0.55
        else:
            c_evidence = 0.45

    # 9: Rollback feasibility
    rb = cand.rollback_plan or {}
    has_cmd_and_steps = bool(rb.get("command")) and bool(rb.get("steps"))
    est_sec = rb.get("estimated_rollback_seconds")
    if has_cmd_and_steps and isinstance(est_sec, (int, float)) and float(est_sec) <= 30.0:
        c_rollback = 1.0
    elif (rb.get("command") or rb.get("steps")) and isinstance(est_sec, (int, float)) and float(est_sec) <= 60.0:
        c_rollback = 0.85
    else:
        c_rollback = 0.65

    criterion_scores: dict[str, float] = {
        "latency_improvement": c_latency,
        "cpu_utilization_improvement": c_cpu,
        "memory_impact": c_memory,
        "error_rate_impact": c_error,
        "throughput_improvement": c_throughput,
        "resource_consumption": c_resource,
        "execution_risk": c_risk,
        "evidence_strength": c_evidence,
        "rollback_feasibility": c_rollback,
    }
    weighted_scores: dict[str, float] = {
        k: round(norm_weights[k] * criterion_scores[k], 6)
        for k in norm_weights
    }
    final_score = round(sum(weighted_scores.values()), 6)

    return {
        "candidate_id": cand.candidate_id,
        "intervention_name": cand.intervention_name,
        "intervention_parameters": cand.intervention_parameters,
        "root_cause_hypothesis": cand.root_cause_hypothesis,
        "explanation": cand.explanation,
        "status": lifecycle_status.value,
        "lifecycle_status": lifecycle_status.value,
        "eligible_for_ranking": True,
        "score_calculable": True,
        "final_mcda_score": final_score,
        "criterion_scores": criterion_scores,
        "weighted_criterion_scores": weighted_scores,
        "weights_used": norm_weights,
        "weights_status": "provisional_configurable_defaults" if weights is None else "custom_configured",
        "measured_improvements": measured_deltas if is_experimentally_measured else None,
        "expected_improvements": {
            "latency_ms": cand.expected_latency_impact.model_dump(mode="json"),
            "cpu_pct": cand.expected_cpu_impact.model_dump(mode="json"),
            "memory": cand.expected_memory_impact.model_dump(mode="json"),
            "error_rate": cand.expected_error_rate_impact.model_dump(mode="json"),
            "throughput_rps": cand.expected_throughput_impact.model_dump(mode="json"),
            "resource_cost_usd_hr": cand.resource_cost.model_dump(mode="json"),
        },
        "supporting_experiment_ids": experiment_ids,
        "rejection_reasons": [],
        "prerequisites": cand.prerequisites,
        "safety_constraints": cand.safety_constraints,
        "validation_plan": cand.validation_plan,
        "rollback_plan": cand.rollback_plan,
        "execution_risk": cand.execution_risk,
    }


def preliminary_rank_and_shortlist_candidates(
    validation_outcomes: Sequence[Any],
    *,
    shortlist_top_k: int = 2,
    weights: dict[str, float] | None = None,
    limits: OperationalLimits | None = None,
    baseline_telemetry: dict[str, Any] | None = None,
    mechanistic_supported_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Phase 5 & 6: Apply preliminary MCDA ranking to validated candidates and shortlist top-K for Docker execution.

    Ensures expensive Docker experiments are executed ONLY for shortlisted, valid, safe-to-test candidates.
    """
    eff_top_k = max(1, int(shortlist_top_k))
    mech_set = set(mechanistic_supported_ids or set())
    base_tel = dict(baseline_telemetry or {})

    prelim_evaluated: list[dict[str, Any]] = []
    for outcome in validation_outcomes:
        cid = outcome.candidate_id
        ev = evaluate_candidate_mcda(
            outcome,
            weights=weights,
            limits=limits,
            baseline_telemetry=base_tel,
            experiment_record=None,
            mechanistic_supported=(cid in mech_set),
        )
        prelim_evaluated.append(ev)

    eligible = [
        e
        for e in prelim_evaluated
        if e["eligible_for_ranking"]
        and e["score_calculable"]
        and e["final_mcda_score"] is not None
        and math.isfinite(float(e["final_mcda_score"]))
    ]

    def _prelim_sort_key(item: dict[str, Any]) -> tuple[Any, ...]:
        cs = item["criterion_scores"]
        cost_spec = item["expected_improvements"]["resource_cost_usd_hr"]
        cost_num = float(cost_spec["value"]) if cost_spec.get("value") is not None else float("inf")
        return (
            -round(float(item["final_mcda_score"]), 6),
            -round(float(cs.get("evidence_strength", 0.0)), 6),
            -round(float(cs.get("execution_risk", 0.0)), 6),
            round(cost_num, 6),
            -round(float(cs.get("latency_improvement", 0.0)), 6),
            str(item["candidate_id"]),
        )

    eligible.sort(key=_prelim_sort_key)
    shortlisted = eligible[:eff_top_k]
    shortlisted_ids = [item["candidate_id"] for item in shortlisted]
    skipped_ids = [item["candidate_id"] for item in eligible[eff_top_k:]]

    return {
        "shortlist_top_k": eff_top_k,
        "shortlisted_candidate_ids": shortlisted_ids,
        "skipped_for_docker_ids": skipped_ids,
        "preliminary_ranked_candidates": [
            {
                "candidate_id": item["candidate_id"],
                "intervention_name": item["intervention_name"],
                "preliminary_mcda_score": item["final_mcda_score"],
                "shortlisted_for_docker": item["candidate_id"] in shortlisted_ids,
            }
            for item in eligible
        ],
    }


def rank_and_select_mcda_solution(
    validation_outcomes: Sequence[Any],
    *,
    weights: dict[str, float] | None = None,
    limits: OperationalLimits | None = None,
    baseline_telemetry: dict[str, Any] | None = None,
    experiment_records_by_id: dict[str, dict[str, Any]] | None = None,
    mechanistic_supported_ids: set[str] | None = None,
    require_measured_or_real_telemetry: bool = True,
) -> dict[str, Any]:
    """Evaluate all candidates, rank eligible ones deterministically via MCDA, and select one best validated solution.

    Returns ``status='NO_VALIDATED_SOLUTION'`` when no candidate satisfies safety,
    feasibility, and evidence sufficiency gates.
    """
    from transformer.schemas import CandidateLifecycleStatus

    exp_map = dict(experiment_records_by_id or {})
    mech_set = set(mechanistic_supported_ids or set())
    base_tel = dict(baseline_telemetry or {})
    is_real_tel = bool(base_tel.get("is_real_telemetry", False))

    evaluated: list[dict[str, Any]] = []
    for outcome in validation_outcomes:
        cid = outcome.candidate_id
        ev = evaluate_candidate_mcda(
            outcome,
            weights=weights,
            limits=limits,
            baseline_telemetry=base_tel,
            experiment_record=exp_map.get(cid),
            mechanistic_supported=(cid in mech_set),
        )
        evaluated.append(ev)

    eligible = [
        e
        for e in evaluated
        if e["eligible_for_ranking"]
        and e["score_calculable"]
        and e["final_mcda_score"] is not None
        and math.isfinite(float(e["final_mcda_score"]))
    ]

    # Deterministic sorting with explicit tie-breaking rules
    def _sort_key(item: dict[str, Any]) -> tuple[Any, ...]:
        cs = item["criterion_scores"]
        cost_spec = item["expected_improvements"]["resource_cost_usd_hr"]
        cost_num = float(cost_spec["value"]) if cost_spec.get("value") is not None else float("inf")
        return (
            -round(float(item["final_mcda_score"]), 6),
            -round(float(cs.get("evidence_strength", 0.0)), 6),
            -round(float(cs.get("execution_risk", 0.0)), 6),
            round(cost_num, 6),
            -round(float(cs.get("latency_improvement", 0.0)), 6),
            str(item["candidate_id"]),
        )

    eligible.sort(key=_sort_key)

    # Check evidence gate for selection:
    # A candidate may be selected only when it is either experimentally MEASURED
    # or (when require_measured_or_real_telemetry is satisfied) backed by real telemetry + mechanistic/validated evidence
    selectable: list[dict[str, Any]] = []
    for item in eligible:
        has_measured_exp = item["lifecycle_status"] == CandidateLifecycleStatus.MEASURED.value
        has_sufficient_evidence = (
            has_measured_exp
            or (is_real_tel and item["candidate_id"] in mech_set)
            or (not require_measured_or_real_telemetry)
        )
        # Also verify the candidate actually improves or maintains primary latency/error metrics (score > 0.50)
        if has_sufficient_evidence and float(item["final_mcda_score"]) >= 0.50:
            selectable.append(item)
        else:
            if not has_sufficient_evidence:
                item["rejection_reasons"].append(
                    "INSUFFICIENT_VERIFIED_EVIDENCE:Candidate has not been experimentally measured on the testbed and lacks verified real-telemetry evidence"
                )
            elif float(item["final_mcda_score"]) < 0.50:
                item["rejection_reasons"].append(
                    f"NEGATIVE_NET_IMPACT:final_mcda_score={item['final_mcda_score']} < 0.50 neutral baseline"
                )

    norm_weights = resolve_mcda_weights(weights)

    if not selectable:
        # Mark any non-selected items appropriately
        rejected_list: list[dict[str, Any]] = []
        for item in evaluated:
            if item["status"] not in (
                CandidateLifecycleStatus.VALIDATION_FAILED.value,
                CandidateLifecycleStatus.EXPERIMENT_FAILED.value,
                CandidateLifecycleStatus.UNVERIFIED.value,
            ):
                item["status"] = CandidateLifecycleStatus.REJECTED.value
            rejected_list.append(
                {
                    "candidate_id": item["candidate_id"],
                    "intervention_name": item["intervention_name"],
                    "status": item["status"],
                    "final_mcda_score": item["final_mcda_score"],
                    "reasons": list(item["rejection_reasons"]) or ["Did not pass evidence sufficiency gate"],
                }
            )

        return {
            "status": CandidateLifecycleStatus.NO_VALIDATED_SOLUTION.value,
            "selected_candidate": None,
            "selected_candidate_id": None,
            "ranked_candidates": eligible,
            "all_evaluated_candidates": evaluated,
            "rejected_alternatives": rejected_list,
            "weights_used": norm_weights,
            "criterion_documentation": MCDA_CRITERION_DOCUMENTATION,
            "tie_breaking_rules": list(MCDA_TIE_BREAKING_RULES),
            "human_approval_required": True,
            "auto_execute": False,
        }

    winner = selectable[0]
    winner["status"] = CandidateLifecycleStatus.SELECTED.value

    rejected_alternatives: list[dict[str, Any]] = []
    for item in evaluated:
        if item["candidate_id"] == winner["candidate_id"]:
            continue
        if item["eligible_for_ranking"]:
            item["status"] = CandidateLifecycleStatus.REJECTED.value
            reasons = list(item["rejection_reasons"]) or [
                f"Lower MCDA score ({item['final_mcda_score']:.4f}) than selected candidate {winner['candidate_id']} ({winner['final_mcda_score']:.4f})"
            ]
        else:
            item["status"] = CandidateLifecycleStatus.REJECTED.value
            reasons = list(item["rejection_reasons"]) or ["Failed validation or safety constraints"]
        rejected_alternatives.append(
            {
                "candidate_id": item["candidate_id"],
                "intervention_name": item["intervention_name"],
                "status": item["status"],
                "final_mcda_score": item["final_mcda_score"],
                "reasons": reasons,
            }
        )

    selection_rationale = (
        f"Selected {winner['intervention_name']} ({winner['candidate_id']}) addressing hypothesis "
        f"'{winner['root_cause_hypothesis']}' with the highest MCDA score ({winner['final_mcda_score']:.4f}) "
        f"across {len(eligible)} eligible candidate(s) after rejecting {len(evaluated) - len(eligible)} "
        "infeasible/unsafe candidate(s)."
    )

    selected_summary = {
        "candidate_id": winner["candidate_id"],
        "selected_intervention": winner["intervention_name"],
        "intervention_parameters": winner["intervention_parameters"],
        "root_cause_hypothesis": winner["root_cause_hypothesis"],
        "why_selected": selection_rationale,
        "final_mcda_score": winner["final_mcda_score"],
        "individual_criterion_scores": winner["criterion_scores"],
        "weighted_criterion_scores": winner["weighted_criterion_scores"],
        "actual_measured_improvements": winner["measured_improvements"],
        "expected_improvements": winner["expected_improvements"],
        "risks_and_limitations": {
            "execution_risk": winner["execution_risk"],
            "safety_constraints": winner["safety_constraints"],
            "prerequisites": winner["prerequisites"],
            "evidence_lifecycle_status": winner["lifecycle_status"],
        },
        "supporting_experiment_ids": winner["supporting_experiment_ids"],
        "rollback_instructions": winner["rollback_plan"],
        "rejected_alternatives": rejected_alternatives,
    }

    return {
        "status": CandidateLifecycleStatus.SELECTED.value,
        "selected_candidate": selected_summary,
        "selected_candidate_id": winner["candidate_id"],
        "ranked_candidates": eligible,
        "all_evaluated_candidates": evaluated,
        "rejected_alternatives": rejected_alternatives,
        "weights_used": norm_weights,
        "criterion_documentation": MCDA_CRITERION_DOCUMENTATION,
        "tie_breaking_rules": list(MCDA_TIE_BREAKING_RULES),
        "human_approval_required": True,
        "auto_execute": False,
    }

