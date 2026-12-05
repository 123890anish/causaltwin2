"""Step 6: Regularized residual treatment-effect model trained strictly on verified intervention pairs."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from chronous.counterfactual_dataset import (
    CANONICAL_PAIR_METRICS,
    INITIAL_ELIGIBILITY_MIN_PAIRS_PER_CATEGORY,
    InterventionPairObservation,
    audit_intervention_pair_coverage,
    compute_intervention_pairs_hash,
)
from chronous.counterfactual_targets import (
    compute_residual_training_targets,
    verify_residual_target_calculation,
)
from chronous.counterfactual_validation import validate_intervention_pair_dataset

RESIDUAL_FEATURE_SCHEMA: tuple[str, ...] = (
    # Action type indicators
    "is_replica_scale",
    "is_cpu_tune",
    "is_mem_tune",
    "is_load_shed",
    "is_combined_intervention",
    # Action magnitudes
    "rel_replica_delta",
    "per_replica_cpu_delta_ratio",
    "total_cpu_delta_ratio",
    "mem_delta_ratio",
    "rate_limit_delta_ratio",
    # Pre-intervention state & workload
    "cpu_util_pre_norm",
    "mem_util_pre",
    "latency_p50_pre_norm",
    "latency_p90_pre_norm",
    "rps_pre_norm",
    # Bottleneck indicators
    "db_latency_share_pre",
    "db_conn_pool_util_pre",
    "cpu_throttling_rate_pre",
)


def featurize_intervention_transition(features: Any) -> np.ndarray:
    """Convert InterventionTransitionFeatures into a consistent 18-dimensional numerical vector."""
    is_combined = 1.0 if getattr(features, "effect_scope", "") == "combined_intervention" else 0.0
    vec = [
        1.0 if bool(getattr(features, "is_replica_scale", False)) else 0.0,
        1.0 if bool(getattr(features, "is_cpu_tune", False)) else 0.0,
        1.0 if bool(getattr(features, "is_mem_tune", False)) else 0.0,
        1.0 if bool(getattr(features, "is_load_shed", False)) else 0.0,
        is_combined,
        float(getattr(features, "rel_replica_delta", 0.0)),
        float(getattr(features, "per_replica_cpu_ratio", 1.0)) - 1.0,
        float(getattr(features, "total_cpu_ratio", 1.0)) - 1.0,
        float(getattr(features, "mem_ratio", 1.0)) - 1.0,
        float(getattr(features, "rate_limit_ratio", 1.0)) - 1.0,
        float(getattr(features, "cpu_util_pre", 0.0)) / 100.0,
        float(getattr(features, "mem_util_pre", 0.0)),
        float(getattr(features, "latency_p50_ms_pre", 0.0)) / 100.0,
        float(getattr(features, "latency_p90_ms_pre", 0.0)) / 100.0,
        float(getattr(features, "rps_pre", 0.0)) / 100.0,
        float(getattr(features, "db_latency_share_pre", 0.0)),
        float(getattr(features, "db_conn_pool_util_pre", 0.0) or 0.0),
        float(getattr(features, "cpu_throttling_rate_pre", 0.0) or 0.0),
    ]
    arr = np.asarray(vec, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite values in transition feature vector: {vec}")
    return arr


class RegularizedLinearResidualModel:
    """L2-regularized linear residual model predicting tau_hat(X_t, A_t) across canonical target metrics."""

    MODEL_ARCHITECTURE: str = "RegularizedLinearResidualModel_RidgeL2"
    FEATURE_SCHEMA: tuple[str, ...] = RESIDUAL_FEATURE_SCHEMA

    def __init__(
        self,
        weights: Mapping[str, Sequence[float]],
        bias: Mapping[str, float],
        *,
        supported_metrics: Sequence[str] | None = None,
        supported_categories: Sequence[str] | None = None,
        residual_std: Mapping[str, float] | None = None,
        l2_reg: float = 1.0,
        dataset_provenance: Mapping[str, Any] | None = None,
    ) -> None:
        self.weights: dict[str, list[float]] = {
            str(k): [float(v) for v in vec] for k, vec in weights.items()
        }
        self.bias: dict[str, float] = {str(k): float(v) for k, v in bias.items()}
        self.supported_metrics: tuple[str, ...] = tuple(
            supported_metrics if supported_metrics is not None else sorted(self.weights.keys())
        )
        self.unsupported_metrics: tuple[str, ...] = tuple(
            m for m in CANONICAL_PAIR_METRICS if m not in self.supported_metrics
        )
        self.supported_categories: tuple[str, ...] = tuple(supported_categories or ())
        self.residual_std: dict[str, float] = {
            str(k): max(float(v), 1e-3) for k, v in (residual_std or {}).items()
        }
        self.l2_reg = float(l2_reg)
        self.dataset_provenance: dict[str, Any] = dict(dataset_provenance or {})

        for metric, w_vec in self.weights.items():
            if len(w_vec) != len(self.FEATURE_SCHEMA):
                raise ValueError(
                    f"Weight dimension mismatch for '{metric}': got {len(w_vec)}, expected {len(self.FEATURE_SCHEMA)}."
                )

    def predict_residual(self, features: Any) -> dict[str, float]:
        """Predict numeric residual deltas keyed by canonical output metric.

        Guarantees:
        - Returns 0.0 across all metrics for no-action interventions.
        - Returns 0.0 for unsupported metrics in the scalar interface (use `predict_residual_with_status`
          to inspect unavailable status).
        """
        if getattr(features, "effect_scope", "") == "no_action":
            return {m: 0.0 for m in CANONICAL_PAIR_METRICS}

        x = featurize_intervention_transition(features)
        out: dict[str, float] = {}
        for metric in CANONICAL_PAIR_METRICS:
            if metric in self.supported_metrics and metric in self.weights:
                w = np.asarray(self.weights[metric], dtype=np.float64)
                b = float(self.bias.get(metric, 0.0))
                val = float(np.dot(w, x) + b)
                out[metric] = round(val, 6) if np.isfinite(val) else 0.0
            else:
                out[metric] = 0.0
        return out

    def predict_residual_with_status(self, features: Any) -> dict[str, Any]:
        """Predict residual deltas along with explicit per-metric availability and [q10, q90] intervals."""
        is_no_action = getattr(features, "effect_scope", "") == "no_action"
        scalar_preds = self.predict_residual(features)
        residual_optional: dict[str, float | None] = {}
        metric_status: dict[str, str] = {}
        intervals_q10: dict[str, float | None] = {}
        intervals_q90: dict[str, float | None] = {}

        z_80 = 1.2815515655446004  # 10th-90th percentile normal multiplier
        for metric in CANONICAL_PAIR_METRICS:
            if is_no_action:
                residual_optional[metric] = 0.0
                metric_status[metric] = "no_action_zero_residual"
                intervals_q10[metric] = 0.0
                intervals_q90[metric] = 0.0
            elif metric in self.supported_metrics and metric in self.weights:
                val = scalar_preds[metric]
                std = float(self.residual_std.get(metric, 1.0))
                residual_optional[metric] = val
                metric_status[metric] = "learned_residual_active"
                intervals_q10[metric] = round(val - z_80 * std, 6)
                intervals_q90[metric] = round(val + z_80 * std, 6)
            else:
                residual_optional[metric] = None
                metric_status[metric] = "unavailable_unsupported_target_metric"
                intervals_q10[metric] = None
                intervals_q90[metric] = None

        return {
            "residual": scalar_preds,
            "residual_optional": residual_optional,
            "metric_status": metric_status,
            "interval_q10": intervals_q10,
            "interval_q90": intervals_q90,
            "supported_metrics": list(self.supported_metrics),
            "unsupported_metrics": list(self.unsupported_metrics),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_architecture": self.MODEL_ARCHITECTURE,
            "feature_schema": list(self.FEATURE_SCHEMA),
            "supported_metrics": list(self.supported_metrics),
            "unsupported_metrics": list(self.unsupported_metrics),
            "supported_categories": list(self.supported_categories),
            "l2_reg": self.l2_reg,
            "weights": self.weights,
            "bias": self.bias,
            "residual_std": self.residual_std,
            "dataset_provenance": self.dataset_provenance,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "RegularizedLinearResidualModel":
        schema = tuple(payload.get("feature_schema", ()))
        if schema != cls.FEATURE_SCHEMA:
            raise ValueError(
                f"Incompatible residual feature_schema: got {schema}, expected {cls.FEATURE_SCHEMA}."
            )
        return cls(
            weights=payload["weights"],
            bias=payload["bias"],
            supported_metrics=payload.get("supported_metrics"),
            supported_categories=payload.get("supported_categories"),
            residual_std=payload.get("residual_std"),
            l2_reg=float(payload.get("l2_reg", 1.0)),
            dataset_provenance=payload.get("dataset_provenance"),
        )


def fit_regularized_residual_model(
    train_pairs: Sequence[InterventionPairObservation | Mapping[str, Any]],
    *,
    l2_reg: float = 1.0,
    mem_effect_fn: Callable[..., float] | None = None,
    error_effect_fn: Callable[..., float] | None = None,
    service_name: str | None = None,
    dataset_provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit a regularized ridge regression residual model strictly on validated training pairs.

    Refuses synthetic labels, duplicate pair IDs, or multi-window splits of a single experiment.
    """
    validation = validate_intervention_pair_dataset(train_pairs)
    if not validation["dataset_passed"] or validation["rejected_count"] > 0:
        raise ValueError(
            f"Cannot fit residual model on invalid or duplicate training pairs: "
            f"dataset_issues={validation['dataset_issues']}, rejected={validation['rejected_count']}"
        )

    valid_pairs: list[InterventionPairObservation] = validation["valid_pairs"]
    if len(valid_pairs) < 2:
        raise ValueError(f"At least 2 validated independent training pairs required, got {len(valid_pairs)}.")

    target_records = [
        compute_residual_training_targets(
            p,
            mem_effect_fn=mem_effect_fn,
            error_effect_fn=error_effect_fn,
            service_name=service_name,
        )
        for p in valid_pairs
    ]

    X = np.stack([featurize_intervention_transition(r["features"]) for r in target_records], axis=0)
    n_samples, n_features = X.shape
    X_aug = np.hstack([X, np.ones((n_samples, 1), dtype=np.float64)])
    reg_mat = np.eye(n_features + 1, dtype=np.float64) * max(float(l2_reg), 1e-6)
    reg_mat[-1, -1] = 0.0  # Do not penalize intercept

    weights: dict[str, list[float]] = {}
    bias: dict[str, float] = {}
    residual_std: dict[str, float] = {}
    supported_metrics: list[str] = []

    for metric in CANONICAL_PAIR_METRICS:
        valid_indices = [
            idx
            for idx, r in enumerate(target_records)
            if r["tau_residual_target"].get(metric) is not None
            and np.isfinite(float(r["tau_residual_target"][metric]))
        ]
        if len(valid_indices) < 2:
            continue

        X_m = X_aug[valid_indices]
        y_m = np.array(
            [float(target_records[idx]["tau_residual_target"][metric]) for idx in valid_indices],
            dtype=np.float64,
        )
        coef = np.linalg.solve(X_m.T @ X_m + reg_mat, X_m.T @ y_m)
        preds_m = X_m @ coef
        dof = max(1, len(valid_indices) - 1)
        err_std = float(np.sqrt(np.sum((y_m - preds_m) ** 2) / dof))

        weights[metric] = [round(float(v), 8) for v in coef[:-1]]
        bias[metric] = round(float(coef[-1]), 8)
        residual_std[metric] = round(max(err_std, 0.05), 6)
        supported_metrics.append(metric)

    if not supported_metrics:
        raise ValueError("No target metrics had sufficient valid residual training targets.")

    supported_categories = sorted({p.intervention_type for p in valid_pairs})
    prov = dict(dataset_provenance or {})
    prov.setdefault("train_pair_count", len(valid_pairs))
    prov.setdefault("train_pair_ids", sorted(p.pair_id for p in valid_pairs))
    prov.setdefault("train_pairs_hash", compute_intervention_pairs_hash(valid_pairs))

    model = RegularizedLinearResidualModel(
        weights=weights,
        bias=bias,
        supported_metrics=supported_metrics,
        supported_categories=supported_categories,
        residual_std=residual_std,
        l2_reg=l2_reg,
        dataset_provenance=prov,
    )
    return {
        "model": model,
        "target_records": target_records,
        "supported_metrics": supported_metrics,
        "supported_categories": supported_categories,
    }
