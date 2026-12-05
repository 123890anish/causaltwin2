"""Step 2 & Step 3: Measured treatment/control intervention-pair dataset builder and coverage auditor."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

INITIAL_ELIGIBILITY_MIN_PAIRS_PER_CATEGORY: int = 3

CANONICAL_PAIR_METRICS: tuple[str, ...] = (
    "cpu_quota_util_pct",
    "mem_mb",
    "latency_p50_ms",
    "latency_p90_ms",
    "error_rate_pct",
    "request_rate_rps",
)

REQUIRED_FINITE_PAIR_METRICS: tuple[str, ...] = (
    "cpu_quota_util_pct",
    "mem_mb",
    "latency_p50_ms",
    "latency_p90_ms",
    "request_rate_rps",
)

SUPPORTED_INTERVENTION_TYPES: frozenset[str] = frozenset(
    {
        "replica_scaling",
        "replica_scaling_1_to_2",
        "replica_scaling_2_to_4",
        "cpu_limit_adjustment",
        "memory_limit_adjustment",
        "combined_cpu_replica",
    }
)


@dataclass
class InterventionPairObservation:
    """Single independent matched treatment/control intervention experiment pair.

    Do not create additional independent pairs by splitting one experiment into multiple windows.
    """

    pair_id: str
    treatment_episode_id: str
    control_episode_id: str
    intervention_type: str
    pre_state: dict[str, float | None]
    treatment_action: dict[str, float]
    treatment_post: dict[str, float | None]
    control_pre: dict[str, float | None]
    control_post: dict[str, float | None]
    sampling_interval: float
    validation_status: str = "pending_validation"

    # Optional telemetry trajectories, control actions, timestamps, and provenance fields
    control_action: dict[str, float] | None = None
    treatment_pre_trajectory: dict[str, list[float]] | None = None
    treatment_post_trajectory: dict[str, list[float]] | None = None
    control_pre_trajectory: dict[str, list[float]] | None = None
    control_post_trajectory: dict[str, list[float]] | None = None
    treatment_timestamps: list[str] | None = None
    control_timestamps: list[str] | None = None
    control_sampling_interval: float | None = None
    workload_concurrency: int | None = None
    control_workload_concurrency: int | None = None
    base_experiment_id: str | None = None
    window_index: int | None = None
    is_synthetic: bool = False
    unrelated_changes: list[str] = field(default_factory=list)
    validation_issues: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_mapping(cls, raw: InterventionPairObservation | Mapping[str, Any]) -> "InterventionPairObservation":
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, Mapping):
            raise TypeError(f"Expected InterventionPairObservation or mapping, got {type(raw)!r}")

        def _clean_metric_dict(d: Any) -> dict[str, float | None]:
            if not isinstance(d, Mapping):
                return {}
            out: dict[str, float | None] = {}
            for k, v in d.items():
                if v is None:
                    out[str(k)] = None
                elif isinstance(v, (list, tuple, np.ndarray)):
                    arr = np.asarray(v, dtype=float)
                    finite = arr[np.isfinite(arr)]
                    out[str(k)] = float(np.mean(finite)) if len(finite) > 0 else float("nan")
                else:
                    try:
                        fval = float(v)
                        out[str(k)] = None if math.isnan(fval) else fval
                    except (TypeError, ValueError):
                        out[str(k)] = float("nan")
            return out

        def _extract_traj(d: Any, explicit_traj: Any) -> dict[str, list[float]] | None:
            if isinstance(explicit_traj, Mapping):
                return {
                    str(k): [float(x) for x in v]
                    for k, v in explicit_traj.items()
                    if isinstance(v, (list, tuple, np.ndarray))
                }
            if isinstance(d, Mapping):
                traj: dict[str, list[float]] = {}
                for k, v in d.items():
                    if isinstance(v, (list, tuple, np.ndarray)):
                        traj[str(k)] = [float(x) for x in v]
                if traj:
                    return traj
            return None

        pre_raw = raw.get("pre_state") or raw.get("treatment_pre") or {}
        treat_post_raw = raw.get("treatment_post") or {}
        ctrl_pre_raw = raw.get("control_pre") or {}
        ctrl_post_raw = raw.get("control_post") or {}

        action_raw = raw.get("treatment_action") or raw.get("action") or {}
        treatment_action = {
            str(k): float(v)
            for k, v in (action_raw.items() if isinstance(action_raw, Mapping) else [])
            if v is not None
        }
        ctrl_act_raw = raw.get("control_action")
        control_action = (
            {str(k): float(v) for k, v in ctrl_act_raw.items() if v is not None}
            if isinstance(ctrl_act_raw, Mapping)
            else None
        )

        is_synth = bool(
            raw.get("is_synthetic", False)
            or str(raw.get("source_type", "")).lower() == "synthetic"
            or "synthetic_multiplier" in raw
            or (isinstance(raw.get("metadata"), Mapping) and raw["metadata"].get("is_synthetic", False))
        )

        return cls(
            pair_id=str(raw.get("pair_id", "")).strip(),
            treatment_episode_id=str(raw.get("treatment_episode_id") or raw.get("treatment_experiment_id") or "").strip(),
            control_episode_id=str(raw.get("control_episode_id") or raw.get("control_experiment_id") or "").strip(),
            intervention_type=str(raw.get("intervention_type", "")).strip(),
            pre_state=_clean_metric_dict(pre_raw),
            treatment_action=treatment_action,
            treatment_post=_clean_metric_dict(treat_post_raw),
            control_pre=_clean_metric_dict(ctrl_pre_raw),
            control_post=_clean_metric_dict(ctrl_post_raw),
            sampling_interval=float(raw.get("sampling_interval", 0.0) or 0.0),
            validation_status=str(raw.get("validation_status", "pending_validation")),
            control_action=control_action,
            treatment_pre_trajectory=_extract_traj(pre_raw, raw.get("treatment_pre_trajectory")),
            treatment_post_trajectory=_extract_traj(treat_post_raw, raw.get("treatment_post_trajectory")),
            control_pre_trajectory=_extract_traj(ctrl_pre_raw, raw.get("control_pre_trajectory")),
            control_post_trajectory=_extract_traj(ctrl_post_raw, raw.get("control_post_trajectory")),
            treatment_timestamps=list(raw["treatment_timestamps"]) if raw.get("treatment_timestamps") is not None else None,
            control_timestamps=list(raw["control_timestamps"]) if raw.get("control_timestamps") is not None else None,
            control_sampling_interval=(
                float(raw["control_sampling_interval"]) if raw.get("control_sampling_interval") is not None else None
            ),
            workload_concurrency=(
                int(raw["workload_concurrency"]) if raw.get("workload_concurrency") is not None else None
            ),
            control_workload_concurrency=(
                int(raw["control_workload_concurrency"]) if raw.get("control_workload_concurrency") is not None else None
            ),
            base_experiment_id=str(raw["base_experiment_id"]) if raw.get("base_experiment_id") else None,
            window_index=int(raw["window_index"]) if raw.get("window_index") is not None else None,
            is_synthetic=is_synth,
            unrelated_changes=list(raw.get("unrelated_changes", [])),
            validation_issues=list(raw.get("validation_issues", [])),
            metadata=dict(raw.get("metadata", {})) if isinstance(raw.get("metadata"), Mapping) else {},
        )


def classify_intervention_category(
    intervention_type: str,
    pre_state: Mapping[str, float | None] | None = None,
    treatment_action: Mapping[str, float] | None = None,
    *,
    fine_grained_replicas: bool = False,
) -> str:
    """Resolve canonical intervention category from intervention_type and transition parameters."""
    iv = str(intervention_type).strip()
    if fine_grained_replicas and iv == "replica_scaling":
        rep_pre = float((pre_state or {}).get("replicas") or 1.0)
        rep_post = float((treatment_action or {}).get("replicas") or rep_pre)
        if math.isclose(rep_pre, 1.0, abs_tol=1e-3) and math.isclose(rep_post, 2.0, abs_tol=1e-3):
            return "replica_scaling_1_to_2"
        if math.isclose(rep_pre, 2.0, abs_tol=1e-3) and math.isclose(rep_post, 4.0, abs_tol=1e-3):
            return "replica_scaling_2_to_4"
    return iv


def estimate_statistical_power_sample_size(
    *,
    observed_effect_std: float = 8.0,
    minimum_detectable_effect: float = 10.0,
    alpha: float = 0.05,
    power: float = 0.80,
    min_eligibility_floor: int = INITIAL_ELIGIBILITY_MIN_PAIRS_PER_CATEGORY,
) -> dict[str, Any]:
    """Calculate variance- and power-based sample size requirement per intervention category.

    The minimum of 3 pairs is only an initial eligibility threshold and does not establish
    reliable generalization; this function computes the sample size required for statistical power.
    """
    if observed_effect_std <= 0.0 or minimum_detectable_effect <= 0.0:
        raise ValueError("observed_effect_std and minimum_detectable_effect must be positive.")
    z_alpha = 1.959963984540054 if math.isclose(alpha, 0.05, abs_tol=1e-3) else 2.5758293035489004
    z_beta = 0.8416212335729143 if math.isclose(power, 0.80, abs_tol=1e-3) else 1.2815515655446004
    standardized_effect = float(minimum_detectable_effect) / float(observed_effect_std)
    n_powered = int(math.ceil(2.0 * ((z_alpha + z_beta) / standardized_effect) ** 2))
    return {
        "initial_eligibility_floor": int(min_eligibility_floor),
        "floor_establishes_generalization": False,
        "observed_effect_std": round(float(observed_effect_std), 4),
        "minimum_detectable_effect": round(float(minimum_detectable_effect), 4),
        "standardized_effect_cohens_d": round(standardized_effect, 4),
        "alpha": float(alpha),
        "target_power": float(power),
        "powered_pairs_per_category": max(int(min_eligibility_floor), n_powered),
    }


def audit_intervention_pair_coverage(
    pairs: Sequence[InterventionPairObservation | Mapping[str, Any]],
    *,
    min_pairs_per_category: int = INITIAL_ELIGIBILITY_MIN_PAIRS_PER_CATEGORY,
    required_categories: Sequence[str] | None = None,
    fine_grained_replicas: bool = False,
) -> dict[str, Any]:
    """Audit valid independent intervention pair counts per category against the eligibility threshold."""
    parsed = [InterventionPairObservation.from_mapping(p) for p in pairs]
    valid_pairs = [p for p in parsed if p.validation_status == "valid"]

    counts: dict[str, int] = {}
    if required_categories:
        for cat in required_categories:
            counts[str(cat)] = 0

    for p in valid_pairs:
        cat = classify_intervention_category(
            p.intervention_type,
            p.pre_state,
            p.treatment_action,
            fine_grained_replicas=fine_grained_replicas,
        )
        counts[cat] = counts.get(cat, 0) + 1

    categories_to_check = list(required_categories) if required_categories else sorted(counts.keys())
    per_category_status: dict[str, dict[str, Any]] = {}
    deficient_categories: list[str] = []

    for cat in categories_to_check:
        n_valid = int(counts.get(cat, 0))
        shortfall = max(0, int(min_pairs_per_category) - n_valid)
        eligible = n_valid >= int(min_pairs_per_category)
        if not eligible:
            deficient_categories.append(cat)
        per_category_status[cat] = {
            "valid_independent_pairs": n_valid,
            "minimum_required": int(min_pairs_per_category),
            "shortfall": shortfall,
            "eligible": eligible,
            "recommended_action": "Eligible (initial threshold met)" if eligible else f"Collect {shortfall} more independent pair(s)",
        }

    all_categories_eligible = bool(len(categories_to_check) > 0 and len(deficient_categories) == 0)
    return {
        "total_pairs_inspected": len(parsed),
        "valid_independent_pair_count": len(valid_pairs),
        "min_pairs_per_category": int(min_pairs_per_category),
        "category_counts": counts,
        "per_category_status": per_category_status,
        "deficient_categories": deficient_categories,
        "all_categories_eligible": all_categories_eligible,
        "eligible_categories": [c for c in categories_to_check if c not in deficient_categories],
    }


def compute_intervention_pairs_hash(pairs: Sequence[InterventionPairObservation]) -> str:
    """Compute a deterministic SHA-256 content hash over all validated intervention pairs."""
    h = hashlib.sha256()
    canonical_items = [
        {
            "pair_id": p.pair_id,
            "treatment_episode_id": p.treatment_episode_id,
            "control_episode_id": p.control_episode_id,
            "intervention_type": p.intervention_type,
            "pre_state": p.pre_state,
            "treatment_action": p.treatment_action,
            "treatment_post": p.treatment_post,
            "control_pre": p.control_pre,
            "control_post": p.control_post,
            "sampling_interval": p.sampling_interval,
            "validation_status": p.validation_status,
        }
        for p in sorted(pairs, key=lambda x: x.pair_id)
    ]
    h.update(json.dumps(canonical_items, sort_keys=True, default=str).encode("utf-8"))
    return h.hexdigest()


def build_counterfactual_intervention_pair_dataset(
    raw_pairs: Sequence[InterventionPairObservation | Mapping[str, Any]],
    *,
    min_pairs_per_category: int = INITIAL_ELIGIBILITY_MIN_PAIRS_PER_CATEGORY,
    required_categories: Sequence[str] | None = None,
    max_pre_difference_ratio: float = 0.35,
    max_trend_slope_diff: float = 15.0,
) -> dict[str, Any]:
    """Validate and package independent treatment/control pairs into a provenance-tracked dataset."""
    from chronous.counterfactual_validation import validate_intervention_pair_dataset

    validation_result = validate_intervention_pair_dataset(
        raw_pairs,
        max_pre_difference_ratio=max_pre_difference_ratio,
        max_trend_slope_diff=max_trend_slope_diff,
    )
    valid_pairs: list[InterventionPairObservation] = validation_result["valid_pairs"]
    rejected_pairs: list[InterventionPairObservation] = validation_result["rejected_pairs"]

    coverage = audit_intervention_pair_coverage(
        valid_pairs,
        min_pairs_per_category=min_pairs_per_category,
        required_categories=required_categories,
    )
    dataset_eligible = bool(
        validation_result["dataset_passed"]
        and len(valid_pairs) >= min_pairs_per_category
        and coverage["all_categories_eligible"]
    )
    return {
        "dataset_hash": compute_intervention_pairs_hash(valid_pairs),
        "dataset_passed_validation": bool(validation_result["dataset_passed"]),
        "dataset_level_issues": validation_result["dataset_issues"],
        "valid_pairs": valid_pairs,
        "rejected_pairs": rejected_pairs,
        "valid_pair_count": len(valid_pairs),
        "rejected_pair_count": len(rejected_pairs),
        "coverage": coverage,
        "training_eligible": dataset_eligible,
    }


def load_stage9c_intervention_pairs(
    dataset_roots: Sequence[str | Path],
    *,
    step_interval_s: float = 3.0,
) -> list[InterventionPairObservation]:
    """Load actual treatment and control observations from Stage 9C campaign directories.

    Each experiment pair is loaded as a single independent observation; experiments are never
    split into multiple sub-windows.
    """
    loaded_pairs: list[InterventionPairObservation] = []
    for root in dataset_roots:
        root_path = Path(root)
        outcomes_parquet = root_path / "processed" / "intervention_outcomes.parquet"
        outcomes_csv = root_path / "processed" / "intervention_outcomes.csv"
        if outcomes_parquet.exists():
            df = pd.read_parquet(outcomes_parquet)
        elif outcomes_csv.exists():
            df = pd.read_csv(outcomes_csv)
        else:
            continue

        if df.empty or "pair_id" not in df.columns:
            continue

        for pair_id, grp in df.groupby("pair_id", sort=False):
            treat_rows = grp[grp["treatment_assignment"] == "treatment"]
            ctrl_rows = grp[grp["treatment_assignment"] == "control"]
            if len(treat_rows) != 1 or len(ctrl_rows) != 1:
                continue
            t = treat_rows.iloc[0]
            c = ctrl_rows.iloc[0]

            init_reps = float(t.get("initial_replicas", 1.0) or 1.0)
            init_cpus = float(t.get("initial_per_replica_cpus", t.get("initial_cpus", 0.5)) or 0.5)
            init_mem = float(t.get("initial_mem_mb", 256.0) or 256.0)

            rep_delta = float(t.get("replica_delta", 0.0) or 0.0)
            final_reps = init_reps + rep_delta
            final_cpus = float(t.get("final_per_replica_cpus", init_cpus) or init_cpus)
            final_mem = init_mem
            params_raw = t.get("intervention_parameters")
            if isinstance(params_raw, str) and params_raw.strip():
                try:
                    p_dict = json.loads(params_raw)
                    if "target_mem_mb" in p_dict:
                        final_mem = float(p_dict["target_mem_mb"])
                    if "target_replicas" in p_dict:
                        final_reps = float(p_dict["target_replicas"])
                    if "target_cpus" in p_dict:
                        final_cpus = float(p_dict["target_cpus"])
                except Exception:
                    pass

            pre_state: dict[str, float | None] = {
                "replicas": init_reps,
                "cpu_limit": init_cpus,
                "mem_limit_mb": init_mem,
                "cpu_quota_util_pct": float(t["pre_cpu_quota_util_pct"]) if pd.notna(t.get("pre_cpu_quota_util_pct")) else None,
                "mem_mb": float(t["pre_mem_mb"]) if pd.notna(t.get("pre_mem_mb")) else None,
                "latency_p50_ms": float(t["pre_p50_ms"]) if pd.notna(t.get("pre_p50_ms")) else None,
                "latency_p90_ms": float(t["pre_p90_ms"]) if pd.notna(t.get("pre_p90_ms")) else None,
                "error_rate_pct": float(t["pre_error_pct"]) if pd.notna(t.get("pre_error_pct")) else None,
                "request_rate_rps": float(t["pre_rps"]) if pd.notna(t.get("pre_rps")) else None,
            }
            treatment_action: dict[str, float] = {
                "replicas": final_reps,
                "cpu_limit": final_cpus,
                "mem_limit_mb": final_mem,
            }
            treatment_post: dict[str, float | None] = {
                "cpu_quota_util_pct": float(t["post_cpu_quota_util_pct"]) if pd.notna(t.get("post_cpu_quota_util_pct")) else None,
                "mem_mb": float(t["post_mem_mb"]) if pd.notna(t.get("post_mem_mb")) else None,
                "latency_p50_ms": float(t["post_p50_ms"]) if pd.notna(t.get("post_p50_ms")) else None,
                "latency_p90_ms": float(t["post_p90_ms"]) if pd.notna(t.get("post_p90_ms")) else None,
                "error_rate_pct": float(t["post_error_pct"]) if pd.notna(t.get("post_error_pct")) else None,
                "request_rate_rps": float(t["post_rps"]) if pd.notna(t.get("post_rps")) else None,
            }
            control_pre: dict[str, float | None] = {
                "replicas": float(c.get("initial_replicas", init_reps) or init_reps),
                "cpu_limit": float(c.get("initial_per_replica_cpus", c.get("initial_cpus", init_cpus)) or init_cpus),
                "mem_limit_mb": float(c.get("initial_mem_mb", init_mem) or init_mem),
                "cpu_quota_util_pct": float(c["pre_cpu_quota_util_pct"]) if pd.notna(c.get("pre_cpu_quota_util_pct")) else None,
                "mem_mb": float(c["pre_mem_mb"]) if pd.notna(c.get("pre_mem_mb")) else None,
                "latency_p50_ms": float(c["pre_p50_ms"]) if pd.notna(c.get("pre_p50_ms")) else None,
                "latency_p90_ms": float(c["pre_p90_ms"]) if pd.notna(c.get("pre_p90_ms")) else None,
                "error_rate_pct": float(c["pre_error_pct"]) if pd.notna(c.get("pre_error_pct")) else None,
                "request_rate_rps": float(c["pre_rps"]) if pd.notna(c.get("pre_rps")) else None,
            }
            control_post: dict[str, float | None] = {
                "cpu_quota_util_pct": float(c["post_cpu_quota_util_pct"]) if pd.notna(c.get("post_cpu_quota_util_pct")) else None,
                "mem_mb": float(c["post_mem_mb"]) if pd.notna(c.get("post_mem_mb")) else None,
                "latency_p50_ms": float(c["post_p50_ms"]) if pd.notna(c.get("post_p50_ms")) else None,
                "latency_p90_ms": float(c["post_p90_ms"]) if pd.notna(c.get("post_p90_ms")) else None,
                "error_rate_pct": float(c["post_error_pct"]) if pd.notna(c.get("post_error_pct")) else None,
                "request_rate_rps": float(c["post_rps"]) if pd.notna(c.get("post_rps")) else None,
            }
            control_action: dict[str, float] = {
                "replicas": float(c.get("initial_replicas", init_reps) or init_reps) + float(c.get("replica_delta", 0.0) or 0.0),
                "cpu_limit": float(c.get("final_per_replica_cpus", control_pre["cpu_limit"]) or control_pre["cpu_limit"]),
                "mem_limit_mb": float(control_pre["mem_limit_mb"] or init_mem),
            }

            t_valid = str(t.get("experiment_validity", "valid")) == "valid"
            c_valid = str(c.get("experiment_validity", "valid")) == "valid"
            initial_status = "pending_validation" if (t_valid and c_valid) else "rejected:invalid_experiment_run"

            loaded_pairs.append(
                InterventionPairObservation(
                    pair_id=str(pair_id),
                    treatment_episode_id=str(t["experiment_id"]),
                    control_episode_id=str(c["experiment_id"]),
                    intervention_type=str(t["intervention_type"]),
                    pre_state=pre_state,
                    treatment_action=treatment_action,
                    treatment_post=treatment_post,
                    control_pre=control_pre,
                    control_post=control_post,
                    control_action=control_action,
                    sampling_interval=float(step_interval_s),
                    validation_status=initial_status,
                    workload_concurrency=int(t["workload_concurrency"]) if pd.notna(t.get("workload_concurrency")) else None,
                    control_workload_concurrency=int(c["workload_concurrency"]) if pd.notna(c.get("workload_concurrency")) else None,
                    metadata={"source_root": str(root_path.as_posix()), "scenario_id": str(t.get("scenario_id", ""))},
                )
            )
    return loaded_pairs
