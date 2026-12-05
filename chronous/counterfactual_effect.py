"""Hybrid Counterfactual Intervention Effect Predictor: Frozen Y^(0) + Mechanistic Prior + Pluggable Residual."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

import numpy as np

from chronous.schemas import ACTIONS, PRED_LEN, QUANTILES, TARGETS

_CHRONOS_TO_CANONICAL_METRIC: dict[str, str] = {
    "cpu": "cpu_quota_util_pct",
    "mem": "mem_mb",
    "latency_p50": "latency_p50_ms",
    "latency_p90": "latency_p90_ms",
    "latency_p95": "latency_p95_ms",
    "error_rate": "error_rate_pct",
    "rps": "request_rate_rps",
}

_ALL_CANONICAL_OUTPUT_METRICS: tuple[str, ...] = (
    "cpu_quota_util_pct",
    "mem_mb",
    "latency_p50_ms",
    "latency_p90_ms",
    "error_rate_pct",
    "request_rate_rps",
)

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
    pre_state: dict[str, float | None],
    action: dict[str, float],
    *,
    time_since_action_s: float = 0.0,
) -> InterventionTransitionFeatures:
    """Build continuous, scale-invariant capacity-ratio and DB-bottleneck features."""
    rep_pre = max(float(pre_state.get("replicas", 1.0) or 1.0), 1e-6)
    cpu_pre = max(float(pre_state.get("cpu_limit", 0.5) or 0.5), 1e-6)
    mem_lim_pre = max(float(pre_state.get("mem_limit_mb", 256.0) or 256.0), 1e-6)

    rep_post = max(float(action.get("replicas", rep_pre)), 1e-6)
    cpu_post = max(float(action.get("cpu_limit", cpu_pre)), 1e-6)
    mem_lim_post = max(float(action.get("mem_limit_mb", mem_lim_pre)), 1e-6)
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
    err_pre = float(pre_state.get("error_rate_pct", 0.0) or 0.0)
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

    Memory and error-rate effects are never invented from hardcoded constants:
    pass empirically calibrated `mem_effect_fn(features, service_name)` and
    `error_effect_fn(features, service_name)`, otherwise they are explicitly marked
    `"unverified_unavailable"` in `effect_availability`.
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
    else:
        delta_mem = None
        mem_status = "unverified_unavailable"

    # 4. Error-rate effect: empirically calibrated g(action, pre_state, workload), never assumed 0.0
    if error_effect_fn is not None:
        delta_err: float | None = round(float(error_effect_fn(features, service_name)), 4)
        err_status = "empirically_calibrated"
    else:
        delta_err = None
        err_status = "unverified_unavailable"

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
        "db_contention_gated": db_gated,
        "worker_compute_share": round(float(worker_share), 6),
        "gate_reason": gate_reason,
    }


class ResidualEffectModel(Protocol):
    """Pluggable interface for learned residual treatment-effect models tau_hat(X_t, A_t, G)."""

    def predict_residual(self, features: InterventionTransitionFeatures) -> dict[str, float]:
        """Return predicted residual deltas keyed by metric name."""
        ...


class ZeroResidualEffectModel:
    """Fail-closed default residual model used whenever training_eligible=False."""

    def predict_residual(self, features: InterventionTransitionFeatures) -> dict[str, float]:
        return {k: 0.0 for k in _ALL_CANONICAL_OUTPUT_METRICS}


class LinearRidgeResidualModel:
    """Simple, deterministic, inspectable residual model fitted strictly on verified intervention pairs."""

    FEATURE_KEYS: tuple[str, ...] = (
        "rel_replica_delta",
        "total_cpu_ratio",
        "mem_ratio",
        "rate_limit_ratio",
        "cpu_util_pre",
        "db_latency_share_pre",
    )

    def __init__(self, weights: dict[str, list[float]], bias: dict[str, float]) -> None:
        self.weights = {k: [float(v) for v in vec] for k, vec in weights.items()}
        self.bias = {k: float(v) for k, v in bias.items()}

    @classmethod
    def _featurize(cls, features: InterventionTransitionFeatures) -> np.ndarray:
        return np.array([float(getattr(features, k)) for k in cls.FEATURE_KEYS], dtype=np.float64)

    def predict_residual(self, features: InterventionTransitionFeatures) -> dict[str, float]:
        x = self._featurize(features)
        out: dict[str, float] = {}
        for metric in _ALL_CANONICAL_OUTPUT_METRICS:
            if metric in self.weights:
                w = np.asarray(self.weights[metric], dtype=np.float64)
                b = self.bias.get(metric, 0.0)
                val = float(np.dot(w, x) + b)
                out[metric] = round(val, 6) if np.isfinite(val) else 0.0
            else:
                out[metric] = 0.0
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_type": "LinearRidgeResidualModel",
            "feature_keys": list(self.FEATURE_KEYS),
            "weights": self.weights,
            "bias": self.bias,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "LinearRidgeResidualModel":
        return cls(weights=payload["weights"], bias=payload["bias"])


def verify_residual_checkpoint(checkpoint_dir: str | Path) -> dict[str, Any]:
    """Fail-closed verifier for saved residual effect checkpoints before loading."""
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

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    eval_rep = json.loads(eval_path.read_text(encoding="utf-8"))

    actual_hash = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    if meta.get("checkpoint_hash") != actual_hash:
        issues.append("checkpoint_hash mismatch")
    if meta.get("training_eligible") is not True:
        issues.append("training_eligible is not True")
    if meta.get("disjoint_episodes_verified") is not True:
        issues.append("disjoint_episodes_verified is not True")
    if eval_rep.get("beats_mechanistic_only") is not True:
        issues.append("residual model did not improve over mechanistic-only baseline on untouched episodes")

    return {"eval_verified": len(issues) == 0, "issues": issues, "checkpoint_hash": actual_hash, "metadata": meta}


def train_verified_residual_model(
    paired_episodes: Sequence[dict[str, Any]],
    *,
    output_dir: str | Path,
    training_eligible: bool = False,
    l2_reg: float = 1.0,
    min_episodes: int = 6,
    seed: int = 42,
) -> dict[str, Any]:
    """Guarded 9-step residual training pipeline requiring verified paired intervention episodes.

    Steps:
    1. Extract pre-intervention features
    2. Match treatment and control pairs
    3. Compute observed residual differences (observed_delta - mechanistic_delta)
    4. Filter invalid / non-finite / no-action pairs
    5. Split at episode level (disjoint train / val / test)
    6. Train residual model strictly when `training_eligible=True`
    7. Evaluate on untouched test episodes vs mechanistic-only baseline
    8. Save versioned checkpoint with SHA-256 hash (refusing overwrite)
    9. Verify checkpoint before returning
    """
    if not training_eligible:
        raise ValueError("Residual training blocked: training_eligible must be True with verified intervention data.")

    out_dir = Path(output_dir)
    if (out_dir / "residual_model.json").exists():
        raise FileExistsError(f"Refusing to overwrite existing residual checkpoint at {out_dir}")

    # Steps 1-4: Extract features, match treatment/control, compute residual targets, filter invalid pairs
    valid_samples: list[dict[str, Any]] = []
    for pair in paired_episodes:
        ep_id = str(pair.get("episode_id", "")).strip()
        pre_state = pair.get("pre_state")
        action = pair.get("action")
        obs_delta = pair.get("observed_delta")
        if not ep_id or not isinstance(pre_state, dict) or not isinstance(action, dict) or not isinstance(obs_delta, dict):
            continue
        feats = build_intervention_transition_features(pre_state, action)
        if feats.effect_scope == "no_action":
            continue
        mech = compute_mechanistic_delta(feats)["delta"]
        res_targets: dict[str, float] = {}
        ok = True
        for metric in ("cpu_quota_util_pct", "latency_p50_ms", "latency_p90_ms", "request_rate_rps"):
            if metric not in obs_delta:
                ok = False
                break
            ov = float(obs_delta[metric])
            mv = float(mech.get(metric) or 0.0)
            if not (np.isfinite(ov) and np.isfinite(mv)):
                ok = False
                break
            res_targets[metric] = ov - mv
        if not ok:
            continue
        valid_samples.append({"episode_id": ep_id, "features": feats, "residual_targets": res_targets})

    unique_eps = sorted({s["episode_id"] for s in valid_samples})
    if len(unique_eps) < min_episodes:
        raise ValueError(
            f"Insufficient valid independent intervention episodes ({len(unique_eps)} < {min_episodes})."
        )

    # Step 5: Episode-level disjoint train/val/test split
    rng = np.random.default_rng(seed)
    perm = list(rng.permutation(unique_eps))
    n_test = max(1, len(perm) // 5)
    n_val = max(1, len(perm) // 5)
    test_eps = set(perm[:n_test])
    val_eps = set(perm[n_test : n_test + n_val])
    train_eps = set(perm[n_test + n_val :])
    assert train_eps.isdisjoint(val_eps) and train_eps.isdisjoint(test_eps) and val_eps.isdisjoint(test_eps)

    tr_samples = [s for s in valid_samples if s["episode_id"] in train_eps]
    te_samples = [s for s in valid_samples if s["episode_id"] in test_eps]

    # Step 6: Fit ridge regression per metric strictly on training episodes
    X_tr = np.stack([LinearRidgeResidualModel._featurize(s["features"]) for s in tr_samples], axis=0)
    X_aug = np.hstack([X_tr, np.ones((len(X_tr), 1), dtype=np.float64)])
    reg_mat = np.eye(X_aug.shape[1], dtype=np.float64) * float(l2_reg)
    reg_mat[-1, -1] = 0.0  # do not regularize bias

    weights: dict[str, list[float]] = {}
    bias: dict[str, float] = {}
    target_metrics = ("cpu_quota_util_pct", "latency_p50_ms", "latency_p90_ms", "request_rate_rps")
    for metric in target_metrics:
        y_vec = np.array([s["residual_targets"][metric] for s in tr_samples], dtype=np.float64)
        coef = np.linalg.solve(X_aug.T @ X_aug + reg_mat, X_aug.T @ y_vec)
        weights[metric] = [round(float(v), 8) for v in coef[:-1]]
        bias[metric] = round(float(coef[-1]), 8)

    model = LinearRidgeResidualModel(weights=weights, bias=bias)

    # Step 7: Evaluate on untouched test episodes vs mechanistic-only baseline (zero residual)
    mech_errs: list[float] = []
    res_errs: list[float] = []
    for s in te_samples:
        pred_r = model.predict_residual(s["features"])
        for metric in target_metrics:
            true_r = s["residual_targets"][metric]
            mech_errs.append(abs(true_r))
            res_errs.append(abs(true_r - pred_r[metric]))
    mech_mae = float(np.mean(mech_errs))
    res_mae = float(np.mean(res_errs))

    # Step 8: Save versioned checkpoint with SHA-256 hash
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = out_dir / "residual_model.json"
    weights_path.write_text(json.dumps(model.to_dict(), indent=2), encoding="utf-8")
    ckpt_hash = hashlib.sha256(weights_path.read_bytes()).hexdigest()

    eval_report = {
        "test_episode_count": len(test_eps),
        "test_sample_count": len(te_samples),
        "mechanistic_only_mae": round(mech_mae, 6),
        "hybrid_with_residual_mae": round(res_mae, 6),
        "beats_mechanistic_only": bool(res_mae < mech_mae),
    }
    (out_dir / "evaluation_report.json").write_text(json.dumps(eval_report, indent=2), encoding="utf-8")
    metadata = {
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "model_name": "CausalTwin-HybridResidualEffect",
        "checkpoint_hash": ckpt_hash,
        "training_eligible": True,
        "disjoint_episodes_verified": True,
        "split_episodes": {
            "train": sorted(train_eps),
            "val": sorted(val_eps),
            "test": sorted(test_eps),
        },
        "eval_verified": bool(eval_report["beats_mechanistic_only"]),
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Step 9: Verify checkpoint before returning
    verification = verify_residual_checkpoint(out_dir)
    return {
        "checkpoint_dir": str(out_dir),
        "checkpoint_hash": ckpt_hash,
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

        # Handle metrics not forecasted by CloudLSTM without silently echoing pre_state as learned forecasts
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
    """Predict post-intervention outcomes: Y^(1) = Y^(0) + Delta_Y_mech + tau_residual."""

    def __init__(
        self,
        *,
        chronos_pipe: Any | None = None,
        chronos_targets: Sequence[str] = TARGETS,
        cloudlstm_provider: CloudLSTMObservationalProvider | None = None,
        y0_provider: str = "chronos2",
        residual_model: ResidualEffectModel | None = None,
        training_eligible: bool = False,
        eval_verified: bool = False,
        checkpoint_hash: str | None = None,
        mem_effect_fn: MemoryEffectFn | None = None,
        error_effect_fn: ErrorEffectFn | None = None,
        service_name: str | None = None,
    ) -> None:
        if y0_provider not in {"chronos2", "cloudlstm"}:
            raise ValueError(f"Unsupported y0_provider '{y0_provider}'; expected 'chronos2' or 'cloudlstm'.")
        self.y0_provider = y0_provider
        self.chronos_pipe = chronos_pipe
        self.chronos_targets = tuple(chronos_targets)
        self.cloudlstm_provider = cloudlstm_provider
        self.training_eligible = bool(training_eligible)
        self.eval_verified = bool(eval_verified)
        self.checkpoint_hash = checkpoint_hash
        self.mem_effect_fn = mem_effect_fn
        self.error_effect_fn = error_effect_fn
        self.service_name = service_name
        # Fail-closed: force zero residual model whenever training_eligible is False
        self.residual_model: ResidualEffectModel = (
            residual_model if (self.training_eligible and residual_model is not None) else ZeroResidualEffectModel()
        )
        self.residual_active = bool(self.training_eligible and residual_model is not None)

    def predict_counterfactual(
        self,
        *,
        pre_state: dict[str, float | None],
        action: dict[str, float],
        y0_baseline: dict[str, float] | None = None,
        target_history: np.ndarray | None = None,
        past_covariates: dict[str, np.ndarray] | None = None,
        cloudlstm_context: np.ndarray | None = None,
        cloudlstm_mask: np.ndarray | None = None,
        prediction_length: int = PRED_LEN,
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
        tau_res = self.residual_model.predict_residual(features)

        y0_trajectory: dict[str, list[float]] = {}
        y0_metric_availability: dict[str, str] = {}
        unavailable_metrics: list[str] = []
        observed_input_shape: list[int] = []
        observed_device = "cpu"
        observed_dtype = "float32"

        if y0_baseline is None:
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
                unavailable_metrics = lstm_out["unavailable_metrics"]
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
                # Explicit persistence baseline Y^(0) when no forecaster is attached
                y0_baseline = {
                    "cpu_quota_util_pct": features.cpu_util_pre,
                    "mem_mb": features.mem_mb_pre,
                    "latency_p50_ms": features.latency_p50_ms_pre,
                    "latency_p90_ms": features.latency_p90_ms_pre,
                    "error_rate_pct": features.error_rate_pct_pre,
                    "request_rate_rps": features.rps_pre,
                }
                for k, v in y0_baseline.items():
                    y0_trajectory[k] = [round(float(v), 6)] * prediction_length
                    y0_metric_availability[k] = "persistence_fallback"
        else:
            for k, v in y0_baseline.items():
                y0_trajectory[k] = [round(float(v), 6)] * prediction_length
                y0_metric_availability[k] = "caller_supplied_baseline"

        y1_pred: dict[str, float | None] = {}
        y1_trajectory: dict[str, list[float]] = {}
        output_keys = list(dict.fromkeys([*_ALL_CANONICAL_OUTPUT_METRICS, *y0_baseline.keys()]))
        for k in output_keys:
            if k not in y0_baseline:
                y1_pred[k] = None
                continue
            base_val = float(y0_baseline[k])
            mech_val = mech["delta"].get(k)
            res_val = float(tau_res.get(k, 0.0))
            if mech_val is None and not self.residual_active:
                # Mechanistic effect uncalibrated and residual inactive: preserve baseline numeric
                # value while effect_availability explicitly discloses "unverified_unavailable".
                total_delta = 0.0
            else:
                total_delta = float(mech_val or 0.0) + res_val
            y1_pred[k] = round(base_val + total_delta, 4)
            if k in y0_trajectory:
                y1_trajectory[k] = [round(float(step_val) + total_delta, 4) for step_val in y0_trajectory[k]]

        prediction_latency = time.perf_counter() - t0
        prediction_type = "learned_causal_residual" if self.residual_active else "mechanistic_estimate"
        approved_for_recommendation = bool(self.eval_verified and self.residual_active)
        _emit_counterfactual_inference_telemetry(
            model_name=f"hybrid_counterfactual_{self.y0_provider}",
            checkpoint_hash=self.checkpoint_hash,
            feature_schema=list(self.chronos_targets),
            input_shape=observed_input_shape,
            device=observed_device,
            dtype=observed_dtype,
            prediction_latency=prediction_latency,
            eval_verified=self.eval_verified,
            residual_active=self.residual_active,
            extra_attributes={"prediction_type": prediction_type},
        )
        return {
            "prediction_type": prediction_type,
            "eval_verified": self.eval_verified,
            "approved_for_recommendation": approved_for_recommendation,
            "effect_scope": features.effect_scope,
            "residual_active": self.residual_active,
            "prediction_horizon": int(prediction_length),
            "db_contention_gated": mech["db_contention_gated"],
            "gate_reason": mech["gate_reason"],
            "worker_compute_share": mech["worker_compute_share"],
            "y0_metric_availability": y0_metric_availability,
            "unavailable_metrics": unavailable_metrics,
            "effect_availability": mech["effect_availability"],
            "features": features.to_dict(),
            "y0_baseline": y0_baseline,
            "y0_trajectory": y0_trajectory,
            "delta_mech": mech["delta"],
            "tau_residual": tau_res,
            "y1_predicted": y1_pred,
            "y1_trajectory": y1_trajectory,
        }
