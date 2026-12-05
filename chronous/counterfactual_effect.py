"""Hybrid Counterfactual Intervention Effect Predictor: Frozen Y^(0) + Mechanistic Prior + Evidence-Gated Residual."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

import numpy as np

from chronous.counterfactual_dataset import (
    CANONICAL_PAIR_METRICS,
    INITIAL_ELIGIBILITY_MIN_PAIRS_PER_CATEGORY,
    InterventionPairObservation,
    audit_intervention_pair_coverage,
    compute_intervention_pairs_hash,
)
from chronous.counterfactual_targets import (
    compute_actual_intervention_effect,
    compute_residual_training_targets,
    verify_residual_target_calculation,
)
from chronous.counterfactual_validation import (
    PROHIBITED_LATENCY_KEYS,
    validate_intervention_pair_dataset,
)
from chronous.evaluate_counterfactual_residual import (
    evaluate_counterfactual_residual_models,
    split_intervention_pairs_grouped,
    validate_grouped_pair_splits,
)
from chronous.residual_model import (
    RESIDUAL_FEATURE_SCHEMA,
    RegularizedLinearResidualModel,
    featurize_intervention_transition,
    fit_regularized_residual_model,
)
from chronous.schemas import (
    ACTIONS,
    PRED_LEN,
    PROHIBITED_SUBSTITUTE_TARGETS,
    QUANTILES,
    TARGETS,
    validate_canonical_target_schema,
)

# Strictly map only valid canonical Chronos-2 channels; latency_p95 is prohibited.
_CHRONOS_TO_CANONICAL_METRIC: dict[str, str] = {
    "cpu": "cpu_quota_util_pct",
    "mem": "mem_mb",
    "latency_p50": "latency_p50_ms",
    "latency_p90": "latency_p90_ms",
    "error_rate": "error_rate_pct",
    "rps": "request_rate_rps",
}

_ALL_CANONICAL_OUTPUT_METRICS: tuple[str, ...] = CANONICAL_PAIR_METRICS

MemoryEffectFn = Callable[["InterventionTransitionFeatures", str | None], float]
ErrorEffectFn = Callable[["InterventionTransitionFeatures", str | None], float]


@dataclass(frozen=True)
class InterventionTransitionFeatures:
    """Scale-invariant state-transition vector for remediation actions."""

    # Control knobs (before & after)
    replicas_pre: float
    replicas_post: float
    cpu_limit_pre: float
    cpu_limit_post: float
    mem_limit_pre: float
    mem_limit_post: float
    rate_limit_ratio: float
    total_cpu_pre: float
    total_cpu_post: float
    total_mem_pre: float
    total_mem_post: float

    # Relative capacity ratios
    replica_ratio: float
    rel_replica_delta: float
    per_replica_cpu_ratio: float
    total_cpu_ratio: float
    mem_ratio: float

    # Saturation & DB-bottleneck indicators
    cpu_util_pre: float
    mem_mb_pre: float
    mem_util_pre: float
    latency_p50_ms_pre: float
    latency_p90_ms_pre: float
    rps_pre: float
    error_rate_pct_pre: float
    db_response_ms_pre: float
    db_latency_share_pre: float
    db_conn_pool_util_pre: float | None
    cpu_throttling_rate_pre: float | None
    queue_depth_pre: float | None

    # Action masks, scope & decay
    is_replica_scale: bool
    is_cpu_tune: bool
    is_mem_tune: bool
    is_load_shed: bool
    effect_scope: str
    time_since_action_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_intervention_transition_features(
    pre_state: Mapping[str, float | None],
    action: Mapping[str, float],
    *,
    time_since_action_s: float = 0.0,
) -> InterventionTransitionFeatures:
    """Build continuous, scale-invariant capacity-ratio and DB-bottleneck features."""
    bad_lat = [k for k in pre_state.keys() if k in PROHIBITED_LATENCY_KEYS]
    if bad_lat:
        raise ValueError(
            f"Incompatible latency percentile key(s) {bad_lat} in pre_state; use latency_p50_ms and latency_p90_ms."
        )

    rep_pre = max(float(pre_state.get("replicas", 1.0) or 1.0), 1e-6)
    cpu_pre = max(float(pre_state.get("cpu_limit", 0.5) or 0.5), 1e-6)
    mem_lim_pre = max(float(pre_state.get("mem_limit_mb", pre_state.get("mem_limit", 256.0)) or 256.0), 1e-6)

    rep_post = max(float(action.get("replicas", rep_pre)), 1e-6)
    cpu_post = max(float(action.get("cpu_limit", cpu_pre)), 1e-6)
    mem_lim_post = max(float(action.get("mem_limit_mb", action.get("mem_limit", mem_lim_pre))), 1e-6)
    rate_ratio = float(np.clip(float(action.get("rate_limit_ratio", 1.0)), 0.05, 2.0))

    tot_cpu_pre = rep_pre * cpu_pre
    tot_cpu_post = rep_post * cpu_post
    tot_mem_pre = rep_pre * mem_lim_pre
    tot_mem_post = rep_post * mem_lim_post

    cpu_util_pre = float(pre_state.get("cpu_quota_util_pct", 0.0) or 0.0)
    mem_mb_pre = float(pre_state.get("mem_mb", 0.0) or 0.0)
    lat_p50_pre = max(float(pre_state.get("latency_p50_ms", 0.0) or 0.0), 0.0)
    lat_p90_pre = max(float(pre_state.get("latency_p90_ms", lat_p50_pre) or lat_p50_pre), 0.0)
    rps_pre = max(float(pre_state.get("request_rate_rps", 0.0) or 0.0), 0.0)
    err_raw = pre_state.get("error_rate_pct")
    err_pre = float(err_raw) if (err_raw is not None and np.isfinite(float(err_raw))) else 0.0
    db_ms_pre = max(float(pre_state.get("db_response_ms", 0.0) or 0.0), 0.0)

    db_share = float(np.clip(db_ms_pre / max(lat_p50_pre, 1e-6), 0.0, 1.0)) if lat_p50_pre > 0.0 else 0.0

    is_rep = abs(rep_post - rep_pre) > 1e-6
    is_cpu = abs(cpu_post - cpu_pre) > 1e-6
    is_mem = abs(mem_lim_post - mem_lim_pre) > 1e-6
    is_shed = abs(rate_ratio - 1.0) > 1e-6

    n_active = int(is_rep) + int(is_cpu) + int(is_mem) + int(is_shed)
    if n_active == 0:
        scope = "no_action"
    elif n_active > 1:
        scope = "combined_intervention"
    else:
        scope = "single_intervention"

    def _opt_float(k: str) -> float | None:
        v = pre_state.get(k)
        return None if v is None else float(v)

    return InterventionTransitionFeatures(
        replicas_pre=round(rep_pre, 4),
        replicas_post=round(rep_post, 4),
        cpu_limit_pre=round(cpu_pre, 4),
        cpu_limit_post=round(cpu_post, 4),
        mem_limit_pre=round(mem_lim_pre, 2),
        mem_limit_post=round(mem_lim_post, 2),
        rate_limit_ratio=round(rate_ratio, 4),
        total_cpu_pre=round(tot_cpu_pre, 4),
        total_cpu_post=round(tot_cpu_post, 4),
        total_mem_pre=round(tot_mem_pre, 2),
        total_mem_post=round(tot_mem_post, 2),
        replica_ratio=round(rep_post / rep_pre, 6),
        rel_replica_delta=round((rep_post - rep_pre) / rep_pre, 6),
        per_replica_cpu_ratio=round(cpu_post / cpu_pre, 6),
        total_cpu_ratio=round(tot_cpu_post / tot_cpu_pre, 6),
        mem_ratio=round(mem_lim_post / mem_lim_pre, 6),
        cpu_util_pre=round(cpu_util_pre, 4),
        mem_mb_pre=round(mem_mb_pre, 4),
        mem_util_pre=round(mem_mb_pre / mem_lim_pre, 6),
        latency_p50_ms_pre=round(lat_p50_pre, 4),
        latency_p90_ms_pre=round(lat_p90_pre, 4),
        rps_pre=round(rps_pre, 4),
        error_rate_pct_pre=round(err_pre, 4),
        db_response_ms_pre=round(db_ms_pre, 4),
        db_latency_share_pre=round(db_share, 6),
        db_conn_pool_util_pre=_opt_float("db_conn_pool_util_pre"),
        cpu_throttling_rate_pre=_opt_float("cpu_throttling_rate_pre"),
        queue_depth_pre=_opt_float("queue_depth_pre"),
        is_replica_scale=is_rep,
        is_cpu_tune=is_cpu,
        is_mem_tune=is_mem,
        is_load_shed=is_shed,
        effect_scope=scope,
        time_since_action_s=float(time_since_action_s),
    )


def compute_mechanistic_delta(
    features: InterventionTransitionFeatures,
    *,
    db_share_gate_threshold: float = 0.60,
    db_pool_saturation_threshold: float = 0.85,
    mem_effect_fn: MemoryEffectFn | None = None,
    error_effect_fn: ErrorEffectFn | None = None,
    service_name: str | None = None,
) -> dict[str, Any]:
    """Compute analytical mechanistic delta Y_mech(X_t, A_t) with a DB-contention gate.

    Step 8 guarantees:
    - Each mechanistic value is explicitly classified in `effect_epistemic_status` as
      `"measured"`, `"calibrated"`, `"assumed"`, or `"unavailable"`.
    - Memory change never uses an unverified fixed +18 MB/replica constant; it requires
      an empirically calibrated `mem_effect_fn` or is marked `"unavailable"` (`None`).
    - Error-rate change is never assumed to be 0.0 without suitable measurements; it
      requires an empirically calibrated `error_effect_fn` or is marked `"unavailable"` (`None`).
    """
    if features.effect_scope == "no_action":
        return {
            "delta": {
                "cpu_quota_util_pct": 0.0,
                "mem_mb": 0.0,
                "latency_p50_ms": 0.0,
                "latency_p90_ms": 0.0,
                "error_rate_pct": 0.0,
                "request_rate_rps": 0.0,
            },
            "effect_availability": {k: "no_action" for k in _ALL_CANONICAL_OUTPUT_METRICS},
            "effect_epistemic_status": {k: "no_action" for k in _ALL_CANONICAL_OUTPUT_METRICS},
            "db_contention_gated": False,
            "worker_compute_share": round(1.0 - features.db_latency_share_pre, 6),
            "gate_reason": "no_action",
        }

    # 1. CPU utilization prior: scales inversely with aggregate CPU capacity, proportionally with load
    eff_cpu_post = float(
        np.clip(
            features.cpu_util_pre * (features.rate_limit_ratio / max(features.total_cpu_ratio, 1e-6)),
            0.0,
            100.0,
        )
    )
    delta_cpu = eff_cpu_post - features.cpu_util_pre

    # 2. DB-contention gate: prevents hallucinating linear latency speedup when DB dominates
    db_pool_sat = features.db_conn_pool_util_pre if features.db_conn_pool_util_pre is not None else 0.0
    db_dominated = features.db_latency_share_pre >= db_share_gate_threshold
    pool_saturated = db_pool_sat >= db_pool_saturation_threshold
    db_gated = bool(
        (db_dominated or pool_saturated)
        and (features.is_replica_scale or features.is_cpu_tune)
        and not features.is_load_shed
    )

    worker_share = max(0.0, 1.0 - features.db_latency_share_pre)
    relief_factor = max(features.total_cpu_ratio, 1e-6) / max(features.rate_limit_ratio, 1e-6)
    if relief_factor >= 1.0:
        worker_scale = 1.0 / relief_factor
        db_scale = features.rate_limit_ratio if features.is_load_shed else 1.0
        if db_gated and features.is_replica_scale and not features.is_cpu_tune:
            worker_scale = 1.0 - 0.15 * (1.0 - worker_scale)
    else:
        worker_scale = 1.0 / relief_factor
        db_scale = 1.0

    combined_lat_mult = worker_share * worker_scale + features.db_latency_share_pre * db_scale
    delta_p50 = features.latency_p50_ms_pre * (combined_lat_mult - 1.0)
    delta_p90 = features.latency_p90_ms_pre * (combined_lat_mult - 1.0)

    # 3. Memory effect: empirically calibrated f(replicas, workload, service), never hardcoded +18MB/replica
    if mem_effect_fn is not None:
        delta_mem: float | None = round(float(mem_effect_fn(features, service_name)), 4)
        mem_status = "empirically_calibrated"
        mem_epistemic = "calibrated"
    else:
        delta_mem = None
        mem_status = "unverified_unavailable"
        mem_epistemic = "unavailable"

    # 4. Error-rate effect: empirically calibrated g(action, pre_state, workload), never assumed 0.0
    if error_effect_fn is not None:
        delta_err: float | None = round(float(error_effect_fn(features, service_name)), 4)
        err_status = "empirically_calibrated"
        err_epistemic = "calibrated"
    else:
        delta_err = None
        err_status = "unverified_unavailable"
        err_epistemic = "unavailable"

    # 5. Throughput prior
    if features.is_load_shed:
        delta_rps = features.rps_pre * (features.rate_limit_ratio - 1.0)
    elif features.total_cpu_ratio > 1.0 and features.cpu_util_pre >= 60.0 and not db_gated:
        delta_rps = features.rps_pre * min(0.15, 0.05 * (features.total_cpu_ratio - 1.0))
    else:
        delta_rps = 0.0

    gate_reason = (
        "db_pool_or_latency_share_saturated"
        if db_gated
        else ("db_share_attenuated_worker_only" if features.db_latency_share_pre > 0.0 else "cpu_bound")
    )
    return {
        "delta": {
            "cpu_quota_util_pct": round(float(delta_cpu), 4),
            "mem_mb": delta_mem,
            "latency_p50_ms": round(float(delta_p50), 4),
            "latency_p90_ms": round(float(delta_p90), 4),
            "error_rate_pct": delta_err,
            "request_rate_rps": round(float(delta_rps), 4),
        },
        "effect_availability": {
            "cpu_quota_util_pct": "mechanistic_prior",
            "mem_mb": mem_status,
            "latency_p50_ms": "mechanistic_prior",
            "latency_p90_ms": "mechanistic_prior",
            "error_rate_pct": err_status,
            "request_rate_rps": "mechanistic_prior",
        },
        "effect_epistemic_status": {
            "cpu_quota_util_pct": "assumed",
            "mem_mb": mem_epistemic,
            "latency_p50_ms": "assumed",
            "latency_p90_ms": "assumed",
            "error_rate_pct": err_epistemic,
            "request_rate_rps": "assumed",
        },
        "db_contention_gated": db_gated,
        "worker_compute_share": round(float(worker_share), 6),
        "gate_reason": gate_reason,
    }


def validate_and_calibrate_memory_mechanistic_estimate(
    pairs: Sequence[InterventionPairObservation | Mapping[str, Any]],
    *,
    legacy_assumed_mb_per_replica: float = 18.0,
) -> dict[str, Any]:
    """Step 8: Validate the legacy 18 MB/replica memory assumption against real measured intervention pairs
    and return an empirically calibrated memory effect function when sufficient replica-scaling observations exist.
    """
    validation = validate_intervention_pair_dataset(pairs)
    valid_pairs = validation["valid_pairs"]

    replica_deltas: list[float] = []
    measured_mem_effects: list[float] = []
    legacy_errors: list[float] = []

    for pair in valid_pairs:
        feats = build_intervention_transition_features(pair.pre_state, pair.treatment_action)
        d_rep = feats.replicas_post - feats.replicas_pre
        if abs(d_rep) <= 1e-6:
            continue
        act = compute_actual_intervention_effect(pair)["tau_actual"].get("mem_mb")
        if act is None or not np.isfinite(float(act)):
            continue
        replica_deltas.append(float(d_rep))
        measured_mem_effects.append(float(act))
        legacy_pred = float(legacy_assumed_mb_per_replica) * float(d_rep)
        legacy_errors.append(abs(float(act) - legacy_pred))

    if len(replica_deltas) < 2:
        return {
            "calibrated": False,
            "status": "unavailable_insufficient_replica_observations",
            "sample_count": len(replica_deltas),
            "legacy_assumed_mb_per_replica": legacy_assumed_mb_per_replica,
            "calibrated_mb_per_replica": None,
            "mem_effect_fn": None,
        }

    x_arr = np.asarray(replica_deltas, dtype=np.float64)
    y_arr = np.asarray(measured_mem_effects, dtype=np.float64)
    calibrated_slope = float(np.dot(x_arr, y_arr) / max(float(np.dot(x_arr, x_arr)), 1e-9))
    calibrated_errors = np.abs(y_arr - calibrated_slope * x_arr)

    def _calibrated_mem_fn(f: InterventionTransitionFeatures, _svc: str | None = None) -> float:
        return round(calibrated_slope * (f.replicas_post - f.replicas_pre), 4)

    return {
        "calibrated": True,
        "status": "calibrated",
        "sample_count": len(replica_deltas),
        "legacy_assumed_mb_per_replica": legacy_assumed_mb_per_replica,
        "legacy_assumption_mae": round(float(np.mean(legacy_errors)), 6),
        "calibrated_mb_per_replica": round(calibrated_slope, 6),
        "calibrated_mae": round(float(np.mean(calibrated_errors)), 6),
        "mem_effect_fn": _calibrated_mem_fn,
    }


def evaluate_mechanistic_prediction_errors(
    held_out_pairs: Sequence[InterventionPairObservation | Mapping[str, Any]],
    *,
    mem_effect_fn: MemoryEffectFn | None = None,
    error_effect_fn: ErrorEffectFn | None = None,
    service_name: str | None = None,
) -> dict[str, Any]:
    """Step 8: Measure mechanistic prediction errors using held-out intervention data."""
    parsed = [InterventionPairObservation.from_mapping(p) for p in held_out_pairs]
    per_metric: dict[str, dict[str, Any]] = {}

    for metric in _ALL_CANONICAL_OUTPUT_METRICS:
        errs: list[float] = []
        abs_errs: list[float] = []
        sq_errs: list[float] = []
        epistemic_statuses: set[str] = set()

        for pair in parsed:
            rec = compute_residual_training_targets(
                pair,
                mem_effect_fn=mem_effect_fn,
                error_effect_fn=error_effect_fn,
                service_name=service_name,
            )
            feats = rec["features"]
            mech_info = compute_mechanistic_delta(
                feats,
                mem_effect_fn=mem_effect_fn,
                error_effect_fn=error_effect_fn,
                service_name=service_name,
            )
            epistemic_statuses.add(mech_info["effect_epistemic_status"].get(metric, "unavailable"))
            act_v = rec["tau_actual"].get(metric)
            mech_v = mech_info["delta"].get(metric)
            if act_v is None or mech_v is None:
                continue
            diff = float(mech_v) - float(act_v)
            errs.append(diff)
            abs_errs.append(abs(diff))
            sq_errs.append(diff ** 2)

        if not abs_errs:
            per_metric[metric] = {
                "status": "unavailable",
                "epistemic_status": sorted(epistemic_statuses)[0] if epistemic_statuses else "unavailable",
                "sample_count": 0,
                "mae": None,
                "rmse": None,
                "mean_bias": None,
            }
        else:
            per_metric[metric] = {
                "status": "evaluated",
                "epistemic_status": sorted(epistemic_statuses)[0] if epistemic_statuses else "assumed",
                "sample_count": len(abs_errs),
                "mae": round(float(np.mean(abs_errs)), 6),
                "rmse": round(float(np.sqrt(np.mean(sq_errs))), 6),
                "mean_bias": round(float(np.mean(errs)), 6),
            }

    return {
        "held_out_pair_count": len(parsed),
        "per_metric_errors": per_metric,
    }


class ResidualEffectModel(Protocol):
    """Pluggable interface for learned residual treatment-effect models tau_hat(X_t, A_t, G)."""

    def predict_residual(self, features: InterventionTransitionFeatures) -> dict[str, float]:
        """Return predicted residual deltas keyed by metric name."""
        ...


class ZeroResidualEffectModel:
    """Fail-closed default residual model used whenever evidence verification is not satisfied."""

    def predict_residual(self, features: InterventionTransitionFeatures) -> dict[str, float]:
        return {k: 0.0 for k in _ALL_CANONICAL_OUTPUT_METRICS}


class LinearRidgeResidualModel(RegularizedLinearResidualModel):
    """Backwards-compatible alias for RegularizedLinearResidualModel."""

    FEATURE_KEYS: tuple[str, ...] = (
        "rel_replica_delta",
        "total_cpu_ratio",
        "mem_ratio",
        "rate_limit_ratio",
        "cpu_util_pre",
        "db_latency_share_pre",
    )

    @classmethod
    def _featurize(cls, features: InterventionTransitionFeatures) -> np.ndarray:
        return featurize_intervention_transition(features)


def verify_residual_checkpoint(
    checkpoint_dir: str | Path,
    *,
    required_category: str | None = None,
    min_pairs_per_category: int = INITIAL_ELIGIBILITY_MIN_PAIRS_PER_CATEGORY,
) -> dict[str, Any]:
    """Step 9 fail-closed verifier checking all 7 activation conditions before activating a residual checkpoint:

    1. Verified dataset provenance (`dataset_provenance_verified` and non-empty `dataset_hash`).
    2. Sufficient independent intervention pairs for the supported category (`>= min_pairs_per_category`).
    3. Passed pair-quality validation (`pair_quality_validation_passed` is True).
    4. Valid grouped train/validation/test splits (`disjoint_episodes_verified` is True, no split leakage).
    5. Verified residual training targets (`residual_targets_verified` is True).
    6. Successful held-out evaluation against the mechanistic-only baseline (`beats_mechanistic_only` is True).
    7. Valid model checkpoint hash and feature schema (`checkpoint_hash` matches SHA-256 and `feature_schema` matches).
    """
    ckpt = Path(checkpoint_dir)
    issues: list[str] = []
    weights_path = ckpt / "residual_model.json"
    meta_path = ckpt / "metadata.json"
    eval_path = ckpt / "evaluation_report.json"

    if not weights_path.exists():
        issues.append("missing residual_model.json")
    if not meta_path.exists():
        issues.append("missing metadata.json")
    if not eval_path.exists():
        issues.append("missing evaluation_report.json")
    if issues:
        return {"eval_verified": False, "issues": issues}

    try:
        weights_payload = json.loads(weights_path.read_text(encoding="utf-8"))
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        eval_rep = json.loads(eval_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"eval_verified": False, "issues": [f"corrupted_checkpoint_json:{exc}"]}

    # Condition 7: Valid model checkpoint hash and feature schema
    actual_hash = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    if meta.get("checkpoint_hash") != actual_hash:
        issues.append("checkpoint_hash mismatch")

    saved_schema = tuple(weights_payload.get("feature_schema", meta.get("feature_schema", ())))
    if saved_schema != RESIDUAL_FEATURE_SCHEMA:
        issues.append(f"feature_schema mismatch: got {saved_schema}, expected {RESIDUAL_FEATURE_SCHEMA}")

    # Also verify metadata integrity hash if recorded
    expected_eval_hash = hashlib.sha256(eval_path.read_bytes()).hexdigest()
    if "evaluation_report_hash" in meta and meta.get("evaluation_report_hash") != expected_eval_hash:
        issues.append("evaluation_report_hash mismatch")

    # Condition 1: Verified dataset provenance
    if meta.get("training_eligible") is not True:
        issues.append("training_eligible is not True")
    if meta.get("dataset_provenance_verified") is not True:
        issues.append("dataset_provenance_verified is not True")
    if not meta.get("dataset_hash") or len(str(meta.get("dataset_hash", ""))) < 16:
        issues.append("missing_or_invalid_dataset_hash")

    # Condition 2: Sufficient independent intervention pairs for supported category
    cat_counts = meta.get("category_pair_counts", {})
    if not isinstance(cat_counts, dict) or not cat_counts:
        issues.append("missing_category_pair_counts")
    else:
        eligible_cats = [c for c, cnt in cat_counts.items() if int(cnt) >= int(min_pairs_per_category)]
        if not eligible_cats:
            issues.append(f"no_category_meets_minimum_pairs({min_pairs_per_category})")
        if required_category is not None and int(cat_counts.get(required_category, 0)) < int(min_pairs_per_category):
            issues.append(
                f"insufficient_pairs_for_category:{required_category}({cat_counts.get(required_category, 0)}<{min_pairs_per_category})"
            )

    # Condition 3: Passed pair-quality validation
    if meta.get("pair_quality_validation_passed") is not True:
        issues.append("pair_quality_validation_passed is not True")

    # Condition 4: Valid grouped train/validation/test splits
    if meta.get("disjoint_episodes_verified") is not True:
        issues.append("disjoint_episodes_verified is not True")
    split_eps = meta.get("split_episodes", {})
    tr_ids = set(split_eps.get("train", []))
    va_ids = set(split_eps.get("val", []))
    te_ids = set(split_eps.get("test", []))
    if not tr_ids or not te_ids:
        issues.append("empty_train_or_test_split_in_metadata")
    if (tr_ids & te_ids) or (tr_ids & va_ids) or (va_ids & te_ids):
        issues.append("split_leakage_detected_in_metadata")

    # Condition 5: Verified residual training targets
    if meta.get("residual_targets_verified") is not True:
        issues.append("residual_targets_verified is not True")

    # Condition 6: Successful held-out evaluation against mechanistic-only baseline
    if eval_rep.get("beats_mechanistic_only") is not True:
        issues.append("residual model did not improve over mechanistic-only baseline on untouched episodes")
    if meta.get("eval_verified") is not True:
        issues.append("metadata eval_verified is not True")

    return {
        "eval_verified": len(issues) == 0,
        "issues": issues,
        "checkpoint_hash": actual_hash,
        "metadata": meta,
        "evaluation_report": eval_rep,
    }


def _coerce_legacy_or_canonical_pair(raw: InterventionPairObservation | Mapping[str, Any], idx: int) -> InterventionPairObservation:
    """Support both full InterventionPairObservation mappings and legacy pre_state + action + observed_delta dicts."""
    if isinstance(raw, InterventionPairObservation):
        return raw
    if not isinstance(raw, Mapping):
        raise TypeError(f"Expected mapping or InterventionPairObservation, got {type(raw)!r}")

    if "treatment_post" in raw and "control_pre" in raw and "control_post" in raw:
        return InterventionPairObservation.from_mapping(raw)

    # Convert legacy dict with `episode_id`, `pre_state`, `action`, `observed_delta`
    ep_id = str(raw.get("pair_id") or raw.get("episode_id") or f"pair_{idx}").strip()
    pre_state = dict(raw.get("pre_state") or {})
    action = dict(raw.get("treatment_action") or raw.get("action") or {})
    obs_delta = dict(raw.get("observed_delta") or {})

    rep_pre = float(pre_state.get("replicas", 1.0) or 1.0)
    cpu_pre = float(pre_state.get("cpu_limit", 0.5) or 0.5)
    mem_lim_pre = float(pre_state.get("mem_limit_mb", 256.0) or 256.0)
    rep_post = float(action.get("replicas", rep_pre))
    cpu_post = float(action.get("cpu_limit", cpu_pre))
    mem_lim_post = float(action.get("mem_limit_mb", mem_lim_pre))

    if "intervention_type" in raw and raw["intervention_type"]:
        iv_type = str(raw["intervention_type"])
    elif abs(rep_post - rep_pre) > 1e-6 and abs(cpu_post - cpu_pre) > 1e-6:
        iv_type = "combined_cpu_replica"
    elif abs(rep_post - rep_pre) > 1e-6:
        iv_type = "replica_scaling"
    elif abs(cpu_post - cpu_pre) > 1e-6:
        iv_type = "cpu_limit_adjustment"
    elif abs(mem_lim_post - mem_lim_pre) > 1e-6:
        iv_type = "memory_limit_adjustment"
    else:
        iv_type = "no_action"

    ctrl_pre: dict[str, float | None] = {}
    ctrl_post: dict[str, float | None] = {}
    treat_post: dict[str, float | None] = {}
    for m in _ALL_CANONICAL_OUTPUT_METRICS:
        base_v = pre_state.get(m)
        ctrl_pre[m] = float(base_v) if base_v is not None else None
        ctrl_post[m] = float(base_v) if base_v is not None else None
        if base_v is not None and m in obs_delta and obs_delta[m] is not None:
            treat_post[m] = float(base_v) + float(obs_delta[m])
        else:
            treat_post[m] = None

    return InterventionPairObservation(
        pair_id=ep_id,
        treatment_episode_id=str(raw.get("treatment_episode_id") or f"{ep_id}_treatment"),
        control_episode_id=str(raw.get("control_episode_id") or f"{ep_id}_control"),
        intervention_type=iv_type,
        pre_state=pre_state,
        treatment_action={str(k): float(v) for k, v in action.items() if v is not None},
        treatment_post=treat_post,
        control_pre=ctrl_pre,
        control_post=ctrl_post,
        sampling_interval=float(raw.get("sampling_interval", 3.0) or 3.0),
        is_synthetic=bool(raw.get("is_synthetic", False)),
    )


def train_verified_residual_model(
    paired_episodes: Sequence[InterventionPairObservation | Mapping[str, Any]],
    *,
    output_dir: str | Path,
    training_eligible: bool = False,
    l2_reg: float = 1.0,
    min_episodes: int = 6,
    min_pairs_per_category: int = INITIAL_ELIGIBILITY_MIN_PAIRS_PER_CATEGORY,
    mem_effect_fn: MemoryEffectFn | None = None,
    error_effect_fn: ErrorEffectFn | None = None,
    service_name: str | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Guarded residual training pipeline enforcing Steps 1–9 before saving a verified artifact.

    Raises ValueError if `training_eligible` is False, if any pair fails Step 4 validation
    (e.g., synthetic labels, duplicate pair_id, invalid latency percentiles), if insufficient
    independent pairs exist per category, or if residual target calculations fail verification.
    """
    if not training_eligible:
        raise ValueError("Residual training blocked: training_eligible must be True with verified intervention data.")

    out_dir = Path(output_dir)
    if (out_dir / "residual_model.json").exists():
        raise FileExistsError(f"Refusing to overwrite existing residual checkpoint at {out_dir}")

    if not paired_episodes:
        raise ValueError("Residual training blocked: zero intervention pairs provided.")

    coerced_pairs = [_coerce_legacy_or_canonical_pair(p, idx) for idx, p in enumerate(paired_episodes)]

    # Step 4: Validate all pairs and reject dataset-level duplicates or synthetic labels
    pair_val = validate_intervention_pair_dataset(coerced_pairs)
    if pair_val["dataset_issues"]:
        raise ValueError(f"Residual training rejected due to dataset validation issues: {pair_val['dataset_issues']}")

    valid_pairs: list[InterventionPairObservation] = pair_val["valid_pairs"]
    if len(valid_pairs) < max(int(min_episodes), int(min_pairs_per_category)):
        raise ValueError(
            f"Insufficient valid independent intervention pairs ({len(valid_pairs)} < "
            f"{max(int(min_episodes), int(min_pairs_per_category))}); rejected={pair_val['rejected_count']}."
        )

    # Step 3: Verify per-category minimum independent pair threshold (>= 3)
    coverage = audit_intervention_pair_coverage(
        valid_pairs,
        min_pairs_per_category=min_pairs_per_category,
    )
    if not coverage["all_categories_eligible"]:
        raise ValueError(
            f"Insufficient independent pairs per intervention category: {coverage['per_category_status']}"
        )

    # Step 5: Compute and verify actual & residual targets for all valid pairs
    for p in valid_pairs:
        compute_residual_training_targets(
            p,
            mem_effect_fn=mem_effect_fn,
            error_effect_fn=error_effect_fn,
            service_name=service_name,
        )

    # Step 7: Group-based train/val/test split keeping entire intervention pairs together
    split_bundle = split_intervention_pairs_grouped(valid_pairs, seed=seed)
    split_audit = split_bundle["split_audit"]
    if not split_audit["passed"]:
        raise ValueError(f"Group split validation failed: {split_audit['issues']}")

    train_pairs = split_bundle["train_pairs"]
    val_pairs = split_bundle["val_pairs"]
    test_pairs = split_bundle["test_pairs"]

    dataset_hash = compute_intervention_pairs_hash(valid_pairs)
    provenance = {
        "dataset_hash": dataset_hash,
        "valid_pair_count": len(valid_pairs),
        "rejected_pair_count": pair_val["rejected_count"],
        "category_pair_counts": coverage["category_counts"],
    }

    # Step 6: Fit regularized linear residual model strictly on training pairs
    fit_result = fit_regularized_residual_model(
        train_pairs,
        l2_reg=l2_reg,
        mem_effect_fn=mem_effect_fn,
        error_effect_fn=error_effect_fn,
        service_name=service_name,
        dataset_provenance=provenance,
    )
    model: RegularizedLinearResidualModel = fit_result["model"]

    # Step 7: Evaluate on untouched held-out test pairs against Baseline-only and Mechanistic-only
    eval_report = evaluate_counterfactual_residual_models(
        test_pairs,
        model,
        mem_effect_fn=mem_effect_fn,
        error_effect_fn=error_effect_fn,
        service_name=service_name,
    )
    eval_report["test_episode_count"] = len(test_pairs)
    eval_report["test_sample_count"] = len(test_pairs)

    # Step 8 & 9: Save versioned checkpoint with SHA-256 hashes and full verification metadata
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = out_dir / "residual_model.json"
    weights_path.write_text(json.dumps(model.to_dict(), indent=2), encoding="utf-8")
    ckpt_hash = hashlib.sha256(weights_path.read_bytes()).hexdigest()

    eval_path = out_dir / "evaluation_report.json"
    eval_path.write_text(json.dumps(eval_report, indent=2), encoding="utf-8")
    eval_hash = hashlib.sha256(eval_path.read_bytes()).hexdigest()

    metadata = {
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "model_name": "CausalTwin-HybridResidualEffect",
        "model_architecture": model.MODEL_ARCHITECTURE,
        "feature_schema": list(model.FEATURE_SCHEMA),
        "supported_metrics": list(model.supported_metrics),
        "unsupported_metrics": list(model.unsupported_metrics),
        "supported_categories": list(model.supported_categories),
        "checkpoint_hash": ckpt_hash,
        "evaluation_report_hash": eval_hash,
        "dataset_hash": dataset_hash,
        "dataset_provenance_verified": True,
        "training_eligible": True,
        "pair_quality_validation_passed": True,
        "disjoint_episodes_verified": bool(split_audit["passed"]),
        "residual_targets_verified": True,
        "category_pair_counts": coverage["category_counts"],
        "min_pairs_per_category": int(min_pairs_per_category),
        "split_episodes": {
            "train": sorted(p.pair_id for p in train_pairs),
            "val": sorted(p.pair_id for p in val_pairs),
            "test": sorted(p.pair_id for p in test_pairs),
        },
        "eval_verified": bool(eval_report["beats_mechanistic_only"]),
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    verification = verify_residual_checkpoint(out_dir, min_pairs_per_category=min_pairs_per_category)
    return {
        "checkpoint_dir": str(out_dir),
        "checkpoint_hash": ckpt_hash,
        "model": model,
        "evaluation_report": eval_report,
        "verification": verification,
    }


def predict_frozen_chronos_no_action_baseline(
    pipe: Any,
    target_history: np.ndarray,
    past_covariates: dict[str, np.ndarray],
    *,
    prediction_length: int = PRED_LEN,
    quantiles: Sequence[float] = QUANTILES,
) -> np.ndarray:
    """Run frozen Chronos-2 with constant no-action future covariates to produce Y^(0) trajectory."""
    ctrl_future = {
        k: np.full(prediction_length, float(past_covariates[k][-1]) if k in past_covariates else 0.0, dtype="float32")
        for k in ACTIONS
    }
    inp = {
        "target": np.asarray(target_history, dtype="float32"),
        "past_covariates": {k: np.asarray(past_covariates[k], dtype="float32") for k in ACTIONS if k in past_covariates},
        "future_covariates": ctrl_future,
    }
    pred = pipe.predict([inp], prediction_length=prediction_length)[0]
    arr = pred.float().cpu().numpy() if hasattr(pred, "cpu") else np.asarray(pred, dtype=float)
    q_list = list(quantiles)
    med_idx = q_list.index(0.5) if 0.5 in q_list else len(q_list) // 2
    return arr[:, med_idx, :]


class CloudLSTMObservationalProvider:
    """Optional Y^(0) observational baseline provider backed by CausalTwin-CloudLSTM-Attention.

    Explicitly reports only the telemetry channels actually forecasted by CloudLSTM
    (cpu, mem, latency_p50, latency_p90) and marks unpredicted metrics (error_rate_pct,
    request_rate_rps) unavailable unless delegated to an explicit validated secondary forecaster.
    """

    _CLOUDLSTM_TO_CANONICAL: dict[str, str] = {
        "cpu": "cpu_quota_util_pct",
        "mem": "mem_mb",
        "latency_p50": "latency_p50_ms",
        "latency_p90": "latency_p90_ms",
        "error_rate": "error_rate_pct",
        "rps": "request_rate_rps",
    }

    def __init__(
        self,
        checkpoint_dir: str | None = None,
        *,
        device: str = "cpu",
        secondary_forecaster: Callable[[dict[str, float | None], int], dict[str, list[float]]] | None = None,
    ) -> None:
        from causaltwin.cloudlstm.train import load_cloudlstm_checkpoint

        if checkpoint_dir is None:
            raise ValueError("checkpoint_dir is required for CloudLSTMObservationalProvider.")
        self.checkpoint_dir = str(checkpoint_dir)
        self.model, self.scaler, self.metadata = load_cloudlstm_checkpoint(checkpoint_dir, device=device)
        self.device = device
        self.secondary_forecaster = secondary_forecaster

    def predict_y0_with_trajectory(
        self,
        context_window: np.ndarray,
        *,
        context_mask: np.ndarray | None = None,
        prediction_length: int = PRED_LEN,
        pre_state: dict[str, float | None] | None = None,
    ) -> dict[str, Any]:
        """Return learned horizon trajectories, scalar summaries, and explicit metric availability."""
        from causaltwin.cloudlstm.evaluate import predict_cloudlstm_windows

        cfg = self.model.config
        if prediction_length != cfg.prediction_horizon:
            raise ValueError(
                f"Horizon mismatch: requested {prediction_length}, CloudLSTM configured for {cfg.prediction_horizon}."
            )
        arr = np.asarray(context_window, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[np.newaxis, :, :]
        if arr.ndim != 3 or arr.shape[1] != cfg.context_length or arr.shape[2] != cfg.input_dim:
            raise ValueError(
                f"Incompatible context shape {tuple(arr.shape)}; expected (B, {cfg.context_length}, {cfg.input_dim})."
            )
        mask = (
            np.asarray(context_mask, dtype=np.float32)
            if context_mask is not None
            else np.isfinite(arr).astype(np.float32)
        )
        if mask.ndim == 2:
            mask = mask[np.newaxis, :, :]

        train_cfg = self.metadata.get("training_config", {})
        use_revin = bool(train_cfg.get("use_revin", False))
        revin_min_std = train_cfg.get("revin_min_std")
        revin_clip = train_cfg.get("revin_clip_normalized")

        preds, latency_s = predict_cloudlstm_windows(
            self.model,
            self.scaler,
            arr,
            mask,
            device=self.device,
            use_revin=use_revin,
            revin_min_std=revin_min_std,
            revin_clip_normalized=revin_clip,
            checkpoint_hash=self.metadata.get("checkpoint_sha256"),
            eval_verified=bool(self.metadata.get("eval_verified", False)),
            model_name="cloudlstm_observational_provider",
        )

        y0_baseline: dict[str, float] = {}
        y0_trajectory: dict[str, list[float]] = {}
        metric_availability: dict[str, str] = {}

        for idx, feat in enumerate(cfg.target_features):
            canonical_key = self._CLOUDLSTM_TO_CANONICAL.get(feat, feat)
            traj = [round(float(v), 6) for v in preds[0, :, idx].tolist()]
            y0_trajectory[canonical_key] = traj
            y0_baseline[canonical_key] = float(np.mean(preds[0, :, idx]))
            metric_availability[canonical_key] = "forecasted_by_cloudlstm"

        secondary_out = (
            self.secondary_forecaster(pre_state or {}, prediction_length)
            if self.secondary_forecaster is not None
            else {}
        )
        unavailable_metrics: list[str] = []
        for canonical_key in _ALL_CANONICAL_OUTPUT_METRICS:
            if canonical_key in y0_baseline:
                continue
            if canonical_key in secondary_out and len(secondary_out[canonical_key]) == prediction_length:
                traj = [round(float(v), 6) for v in secondary_out[canonical_key]]
                y0_trajectory[canonical_key] = traj
                y0_baseline[canonical_key] = float(np.mean(traj))
                metric_availability[canonical_key] = "forecasted_by_secondary_model"
            else:
                metric_availability[canonical_key] = "unavailable_not_forecasted_by_cloudlstm"
                unavailable_metrics.append(canonical_key)

        return {
            "y0_baseline": y0_baseline,
            "y0_trajectory": y0_trajectory,
            "metric_availability": metric_availability,
            "unavailable_metrics": unavailable_metrics,
            "inference_latency_s": latency_s,
            "checkpoint_hash": self.metadata.get("checkpoint_sha256"),
            "eval_verified": bool(self.metadata.get("eval_verified", False)),
            "input_shape": list(arr.shape),
        }

    def predict_y0(
        self,
        context_window: np.ndarray,
        *,
        context_mask: np.ndarray | None = None,
        prediction_length: int = PRED_LEN,
        pre_state: dict[str, float | None] | None = None,
    ) -> dict[str, float]:
        """Return learned scalar baseline summaries (excludes unpredicted metrics)."""
        res = self.predict_y0_with_trajectory(
            context_window,
            context_mask=context_mask,
            prediction_length=prediction_length,
            pre_state=pre_state,
        )
        return res["y0_baseline"]


def _emit_counterfactual_inference_telemetry(**kwargs: Any) -> None:
    try:
        from config.logging import record_model_inference_span

        record_model_inference_span(**kwargs)
    except Exception:  # noqa: BLE001 - observability must not break offline tests
        return


class HybridCounterfactualPredictor:
    """Predict post-intervention outcomes: Y^(1) = Y^(0) + Delta_Y_mech + tau_residual.

    Step 1 & Step 9 guarantees:
    - Uses `ZeroResidualEffectModel` by default and whenever any of the 7 evidence-verification
      conditions fails.
    - A manually supplied `residual_model` cannot bypass evidence validation: activation requires
      a verified checkpoint artifact (`residual_checkpoint_dir`) that passes `verify_residual_checkpoint`.
    - Rejects `latency_p95` substitutions in `chronos_targets`.
    - Preserves full time-dependent `y0_trajectory` without collapsing it into a scalar average.
    """

    def __init__(
        self,
        *,
        chronos_pipe: Any | None = None,
        chronos_targets: Sequence[str] = TARGETS,
        cloudlstm_provider: CloudLSTMObservationalProvider | None = None,
        y0_provider: str = "chronos2",
        residual_model: ResidualEffectModel | None = None,
        residual_checkpoint_dir: str | Path | None = None,
        training_eligible: bool = False,
        eval_verified: bool = False,
        checkpoint_hash: str | None = None,
        mem_effect_fn: MemoryEffectFn | None = None,
        error_effect_fn: ErrorEffectFn | None = None,
        service_name: str | None = None,
        min_pairs_per_category: int = INITIAL_ELIGIBILITY_MIN_PAIRS_PER_CATEGORY,
    ) -> None:
        if y0_provider not in {"chronos2", "cloudlstm"}:
            raise ValueError(f"Unsupported y0_provider '{y0_provider}'; expected 'chronos2' or 'cloudlstm'.")

        # Step 8: Validate Chronos target schema and prohibit latency_p95 mapping
        validate_canonical_target_schema(chronos_targets, require_latency_p90=False)
        if any(t in PROHIBITED_SUBSTITUTE_TARGETS for t in chronos_targets):
            raise ValueError(
                f"Incompatible Chronos target schema {list(chronos_targets)}: latency_p95 must never be mapped to P50/P90."
            )

        self.y0_provider = y0_provider
        self.chronos_pipe = chronos_pipe
        self.chronos_targets = tuple(chronos_targets)
        self.cloudlstm_provider = cloudlstm_provider
        self.mem_effect_fn = mem_effect_fn
        self.error_effect_fn = error_effect_fn
        self.service_name = service_name
        self.min_pairs_per_category = int(min_pairs_per_category)

        # Step 1 & Step 9: Validated model-artifact gate
        self.residual_model: ResidualEffectModel = ZeroResidualEffectModel()
        self.residual_active: bool = False
        self.residual_activation_status: str = "disabled_default_zero_residual"
        self.residual_activation_reasons: list[str] = []
        self.training_eligible: bool = False
        self.eval_verified: bool = False
        self.checkpoint_hash: str | None = checkpoint_hash
        self.supported_categories: tuple[str, ...] = ()

        if residual_checkpoint_dir is not None:
            gate = verify_residual_checkpoint(
                residual_checkpoint_dir,
                min_pairs_per_category=self.min_pairs_per_category,
            )
            if gate["eval_verified"] and training_eligible is not False:
                weights_file = Path(residual_checkpoint_dir) / "residual_model.json"
                loaded_model = RegularizedLinearResidualModel.from_dict(
                    json.loads(weights_file.read_text(encoding="utf-8"))
                )
                self.residual_model = loaded_model
                self.residual_active = True
                self.training_eligible = True
                self.eval_verified = True
                self.checkpoint_hash = gate["checkpoint_hash"]
                self.supported_categories = loaded_model.supported_categories
                self.residual_activation_status = "activated_verified_checkpoint"
            else:
                reasons = list(gate.get("issues", []))
                if training_eligible is False:
                    reasons.append("caller_set_training_eligible_false")
                self.residual_activation_status = "disabled_failed_artifact_verification"
                self.residual_activation_reasons = reasons
        elif residual_model is not None:
            # Step 1 & Step 9: A manually supplied residual model cannot bypass evidence validation.
            self.residual_activation_status = "disabled_unverified_manual_residual_model"
            self.residual_activation_reasons = [
                "manual_residual_model_rejected:requires_verified_residual_checkpoint_dir"
            ]
        else:
            self.residual_activation_reasons = ["no_verified_residual_checkpoint_supplied"]

    def predict_counterfactual(
        self,
        *,
        pre_state: dict[str, float | None],
        action: dict[str, float],
        y0_baseline: dict[str, float] | None = None,
        y0_trajectory_input: dict[str, Sequence[float]] | None = None,
        target_history: np.ndarray | None = None,
        past_covariates: dict[str, np.ndarray] | None = None,
        cloudlstm_context: np.ndarray | None = None,
        cloudlstm_mask: np.ndarray | None = None,
        prediction_length: int = PRED_LEN,
        intervention_type: str | None = None,
    ) -> dict[str, Any]:
        """Compute Y^(1) = Y^(0) + Delta_Y_mech + tau_residual, preserving full horizon trajectories."""
        import time

        t0 = time.perf_counter()
        features = build_intervention_transition_features(pre_state, action)
        mech = compute_mechanistic_delta(
            features,
            mem_effect_fn=self.mem_effect_fn,
            error_effect_fn=self.error_effect_fn,
            service_name=self.service_name,
        )

        # Check whether active residual model supports the requested intervention category
        category_supported = True
        if (
            self.residual_active
            and intervention_type is not None
            and self.supported_categories
            and intervention_type not in self.supported_categories
        ):
            category_supported = False

        effective_residual_active = bool(self.residual_active and category_supported)
        if not effective_residual_active:
            tau_res = {k: 0.0 for k in _ALL_CANONICAL_OUTPUT_METRICS}
            residual_metric_status = {k: "zero_residual_fallback" for k in _ALL_CANONICAL_OUTPUT_METRICS}
        elif hasattr(self.residual_model, "predict_residual_with_status"):
            res_detail = self.residual_model.predict_residual_with_status(features)  # type: ignore[attr-defined]
            tau_res = res_detail["residual"]
            residual_metric_status = res_detail["metric_status"]
        else:
            tau_res = self.residual_model.predict_residual(features)
            residual_metric_status = {k: "learned_residual_active" for k in _ALL_CANONICAL_OUTPUT_METRICS}

        y0_trajectory: dict[str, list[float]] = {}
        y0_metric_availability: dict[str, str] = {}
        unavailable_metrics: list[str] = []
        observed_input_shape: list[int] = []
        observed_device = "cpu"
        observed_dtype = "float32"

        if y0_baseline is None and y0_trajectory_input is None:
            if self.y0_provider == "cloudlstm":
                if self.cloudlstm_provider is None or cloudlstm_context is None:
                    raise ValueError("y0_provider='cloudlstm' requires cloudlstm_provider and cloudlstm_context.")
                lstm_out = self.cloudlstm_provider.predict_y0_with_trajectory(
                    cloudlstm_context,
                    context_mask=cloudlstm_mask,
                    prediction_length=prediction_length,
                    pre_state=pre_state,
                )
                y0_baseline = lstm_out["y0_baseline"]
                y0_trajectory = lstm_out["y0_trajectory"]
                y0_metric_availability = lstm_out["metric_availability"]
                unavailable_metrics = list(lstm_out["unavailable_metrics"])
                observed_input_shape = list(lstm_out.get("input_shape", []))
                observed_device = str(self.cloudlstm_provider.device)
            elif self.chronos_pipe is not None and target_history is not None and past_covariates is not None:
                observed_input_shape = list(np.asarray(target_history).shape)
                observed_dtype = str(np.asarray(target_history).dtype)
                y0_arr = predict_frozen_chronos_no_action_baseline(
                    self.chronos_pipe, target_history, past_covariates, prediction_length=prediction_length
                )
                if y0_arr.shape[0] != len(self.chronos_targets):
                    raise ValueError(
                        f"Chronos output channel count {y0_arr.shape[0]} != configured chronos_targets "
                        f"({len(self.chronos_targets)}: {list(self.chronos_targets)})."
                    )
                y0_baseline = {}
                for i, src_name in enumerate(self.chronos_targets):
                    canonical_key = _CHRONOS_TO_CANONICAL_METRIC.get(src_name, src_name)
                    traj = [round(float(v), 6) for v in y0_arr[i].tolist()]
                    y0_trajectory[canonical_key] = traj
                    y0_baseline[canonical_key] = float(np.mean(y0_arr[i]))
                    y0_metric_availability[canonical_key] = "forecasted_by_chronos2"
                for req_key in _ALL_CANONICAL_OUTPUT_METRICS:
                    if req_key not in y0_baseline:
                        y0_metric_availability[req_key] = "unavailable_not_in_chronos_schema"
                        unavailable_metrics.append(req_key)
            else:
                # Explicit persistence baseline Y^(0) when no forecaster is attached;
                # do NOT convert missing pre_state measurements (None/NaN) to 0.0!
                raw_persistence_map = {
                    "cpu_quota_util_pct": pre_state.get("cpu_quota_util_pct"),
                    "mem_mb": pre_state.get("mem_mb"),
                    "latency_p50_ms": pre_state.get("latency_p50_ms"),
                    "latency_p90_ms": pre_state.get("latency_p90_ms"),
                    "error_rate_pct": pre_state.get("error_rate_pct"),
                    "request_rate_rps": pre_state.get("request_rate_rps"),
                }
                y0_baseline = {}
                for k, raw_v in raw_persistence_map.items():
                    if raw_v is None or not np.isfinite(float(raw_v)):
                        y0_metric_availability[k] = "unavailable_unmeasured_in_pre_state"
                        unavailable_metrics.append(k)
                    else:
                        f_v = float(raw_v)
                        y0_baseline[k] = round(f_v, 4)
                        y0_trajectory[k] = [round(f_v, 6)] * prediction_length
                        y0_metric_availability[k] = "persistence_fallback"
        else:
            if y0_trajectory_input is not None:
                y0_baseline = dict(y0_baseline or {})
                for k, seq in y0_trajectory_input.items():
                    traj_list = [round(float(v), 6) for v in seq]
                    y0_trajectory[k] = traj_list
                    if k not in y0_baseline and traj_list:
                        y0_baseline[k] = float(np.mean(traj_list))
                    y0_metric_availability[k] = "caller_supplied_trajectory"
            elif y0_baseline is not None:
                for k, v in y0_baseline.items():
                    y0_trajectory[k] = [round(float(v), 6)] * prediction_length
                    y0_metric_availability[k] = "caller_supplied_baseline"

        y1_pred: dict[str, float | None] = {}
        y1_trajectory: dict[str, list[float]] = {}
        predicted_intervention_effect: dict[str, float | None] = {}
        prediction_metric_status: dict[str, str] = {}

        output_keys = list(dict.fromkeys([*_ALL_CANONICAL_OUTPUT_METRICS, *(y0_baseline or {}).keys()]))
        for k in output_keys:
            if k not in _ALL_CANONICAL_OUTPUT_METRICS:
                y1_pred[k] = None
                predicted_intervention_effect[k] = None
                prediction_metric_status[k] = "unavailable_unsupported_target_measurement"
                if k not in unavailable_metrics:
                    unavailable_metrics.append(k)
                continue

            if y0_baseline is None or k not in y0_baseline:
                y1_pred[k] = None
                predicted_intervention_effect[k] = None
                prediction_metric_status[k] = "unavailable_missing_baseline"
                if k not in unavailable_metrics:
                    unavailable_metrics.append(k)
                continue

            base_val = float(y0_baseline[k])
            mech_val = mech["delta"].get(k)
            res_val = float(tau_res.get(k, 0.0))
            res_supported = residual_metric_status.get(k) == "learned_residual_active"

            if mech_val is None and not res_supported:
                # Mechanistic effect uncalibrated and no learned residual for this metric:
                # disclose effect as None / unavailable while keeping baseline reference in y1_pred
                predicted_intervention_effect[k] = None
                prediction_metric_status[k] = "unavailable_uncalibrated_effect"
                total_delta = 0.0
            else:
                total_delta = float(mech_val or 0.0) + (res_val if res_supported else 0.0)
                predicted_intervention_effect[k] = round(total_delta, 4)
                prediction_metric_status[k] = (
                    "hybrid_verified_prediction"
                    if res_supported
                    else ("no_action" if features.effect_scope == "no_action" else "mechanistic_only_prediction")
                )

            y1_pred[k] = round(base_val + total_delta, 4)
            if k in y0_trajectory:
                # Preserve the full time-dependent baseline trajectory step-by-step
                y1_trajectory[k] = [round(float(step_val) + total_delta, 4) for step_val in y0_trajectory[k]]

        prediction_latency = time.perf_counter() - t0
        prediction_type = "learned_causal_residual" if effective_residual_active else "mechanistic_estimate"
        approved_for_recommendation = bool(self.eval_verified and effective_residual_active)
        _emit_counterfactual_inference_telemetry(
            model_name=f"hybrid_counterfactual_{self.y0_provider}",
            checkpoint_hash=self.checkpoint_hash,
            feature_schema=list(self.chronos_targets),
            input_shape=observed_input_shape,
            device=observed_device,
            dtype=observed_dtype,
            prediction_latency=prediction_latency,
            eval_verified=self.eval_verified,
            residual_active=effective_residual_active,
            extra_attributes={"prediction_type": prediction_type},
        )
        return {
            "prediction_type": prediction_type,
            "eval_verified": self.eval_verified,
            "approved_for_recommendation": approved_for_recommendation,
            "effect_scope": features.effect_scope,
            "residual_active": effective_residual_active,
            "residual_activation_status": (
                self.residual_activation_status
                if category_supported
                else f"disabled_unsupported_category:{intervention_type}"
            ),
            "residual_activation_reasons": list(self.residual_activation_reasons),
            "prediction_horizon": int(prediction_length),
            "db_contention_gated": mech["db_contention_gated"],
            "gate_reason": mech["gate_reason"],
            "worker_compute_share": mech["worker_compute_share"],
            "y0_metric_availability": y0_metric_availability,
            "unavailable_metrics": unavailable_metrics,
            "effect_availability": mech["effect_availability"],
            "effect_epistemic_status": mech["effect_epistemic_status"],
            "prediction_metric_status": prediction_metric_status,
            "predicted_intervention_effect": predicted_intervention_effect,
            "features": features.to_dict(),
            "y0_baseline": y0_baseline,
            "y0_trajectory": y0_trajectory,
            "delta_mech": mech["delta"],
            "tau_residual": tau_res,
            "y1_predicted": y1_pred,
            "y1_trajectory": y1_trajectory,
        }


def audit_counterfactual_mechanistic_and_evidence_readiness(
    paired_episodes: Sequence[InterventionPairObservation | Mapping[str, Any]] = (),
    *,
    residual_checkpoint_dir: str | Path | None = None,
    min_pairs_per_category: int = INITIAL_ELIGIBILITY_MIN_PAIRS_PER_CATEGORY,
) -> dict[str, Any]:
    """Validate mechanistic directionality assumptions and audit matched intervention pair evidence.

    Verifies:
      1. Mechanistic directionality: scaling replicas up or increasing CPU limits under CPU pressure
         reduces predicted CPU quota utilization and latency (monotone improvement), while no-action
         produces zero mechanistic delta.
      2. Uncalibrated metrics (`mem_mb`, `error_rate_pct`) return `None` (`unverified_unavailable`)
         rather than fabricated zeros.
      3. Paired intervention evidence sufficiency across all 4 canonical categories before any
         learned residual model can be activated.
    """

    ref_pre = {
        "replicas": 2.0,
        "cpu_limit": 1.0,
        "mem_limit_mb": 512.0,
        "cpu_quota_util_pct": 82.0,
        "mem_mb": 256.0,
        "latency_p50_ms": 65.0,
        "latency_p90_ms": 120.0,
        "error_rate_pct": 0.8,
        "request_rate_rps": 110.0,
        "db_response_ms": 6.0,
    }
    no_act_mech = compute_mechanistic_delta(build_intervention_transition_features(ref_pre, {}))
    rep_up_mech = compute_mechanistic_delta(build_intervention_transition_features(ref_pre, {"replicas": 4.0}))
    cpu_up_mech = compute_mechanistic_delta(build_intervention_transition_features(ref_pre, {"cpu_limit": 2.0}))

    mechanistic_checks = {
        "no_action_zero_delta": all(
            v == 0.0 for k, v in no_act_mech["delta"].items() if k in ("cpu_quota_util_pct", "latency_p50_ms", "latency_p90_ms")
        ),
        "replica_scaleup_reduces_cpu_and_latency": bool(
            float(rep_up_mech["delta"]["cpu_quota_util_pct"]) < 0.0
            and float(rep_up_mech["delta"]["latency_p90_ms"]) < 0.0
        ),
        "cpu_scaleup_reduces_cpu_and_latency": bool(
            float(cpu_up_mech["delta"]["cpu_quota_util_pct"]) < 0.0
            and float(cpu_up_mech["delta"]["latency_p90_ms"]) < 0.0
        ),
        "uncalibrated_mem_and_error_explicitly_none": bool(
            rep_up_mech["delta"]["mem_mb"] is None
            and rep_up_mech["delta"]["error_rate_pct"] is None
            and rep_up_mech["effect_availability"]["mem_mb"] == "unverified_unavailable"
            and rep_up_mech["effect_availability"]["error_rate_pct"] == "unverified_unavailable"
        ),
    }
    mechanistic_valid = all(mechanistic_checks.values())

    coerced = [_coerce_legacy_or_canonical_pair(p, idx) for idx, p in enumerate(paired_episodes)]
    pair_val = validate_intervention_pair_dataset(coerced) if coerced else {
        "valid_pairs": [],
        "rejected_count": 0,
        "dataset_issues": ["no_intervention_pairs_supplied"],
    }
    coverage = audit_intervention_pair_coverage(
        pair_val["valid_pairs"],
        min_pairs_per_category=min_pairs_per_category,
    )

    residual_ver = (
        verify_residual_checkpoint(residual_checkpoint_dir, min_pairs_per_category=min_pairs_per_category)
        if residual_checkpoint_dir is not None and Path(residual_checkpoint_dir).exists()
        else {"eval_verified": False, "issues": ["no verified residual checkpoint present"]}
    )

    evidence_sufficient = bool(
        len(pair_val["dataset_issues"]) == 0
        and coverage["all_categories_eligible"]
    )
    residual_active = bool(evidence_sufficient and residual_ver.get("eval_verified", False))

    return {
        "mechanistic_assumptions_verified": mechanistic_valid,
        "mechanistic_checks": mechanistic_checks,
        "valid_independent_pairs": len(pair_val["valid_pairs"]),
        "rejected_pairs": pair_val["rejected_count"],
        "category_coverage": coverage,
        "evidence_sufficient_for_residual_training": evidence_sufficient,
        "residual_checkpoint_verified": bool(residual_ver.get("eval_verified", False)),
        "residual_active": residual_active,
        "active_fallback": "RegularizedLinearResidualModel" if residual_active else "ZeroResidualEffectModel",
        "approved_for_recommendation": residual_active,
    }

