"""Step 4: Strict validation of treatment/control intervention pairs and pre-intervention parallel trends."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from chronous.counterfactual_dataset import (
    REQUIRED_FINITE_PAIR_METRICS,
    InterventionPairObservation,
)

PROHIBITED_LATENCY_KEYS: frozenset[str] = frozenset({"latency_p95", "latency_p95_ms", "p95_ms"})


def check_pre_intervention_parallel_trends(
    treatment_pre_trajectory: Mapping[str, Sequence[float]] | None,
    control_pre_trajectory: Mapping[str, Sequence[float]] | None,
    *,
    max_slope_diff: float = 15.0,
    max_normalized_slope_diff: float = 0.25,
    metrics: Sequence[str] = ("cpu_quota_util_pct", "latency_p50_ms", "latency_p90_ms", "request_rate_rps"),
) -> dict[str, Any]:
    """Verify treatment and control pre-intervention trajectories satisfy the parallel-trends assumption.

    A large difference in pre-intervention slopes invalidates a simple Difference-in-Differences
    (DiD) estimate.
    """
    if not treatment_pre_trajectory or not control_pre_trajectory:
        return {
            "passed": True,
            "checked": False,
            "reason": "no_multi_step_pre_trajectory_supplied",
            "per_metric_slopes": {},
            "issues": [],
        }

    issues: list[str] = []
    per_metric_slopes: dict[str, dict[str, float]] = {}

    for metric in metrics:
        t_seq = treatment_pre_trajectory.get(metric)
        c_seq = control_pre_trajectory.get(metric)
        if t_seq is None or c_seq is None:
            continue
        t_arr = np.asarray(t_seq, dtype=float)
        c_arr = np.asarray(c_seq, dtype=float)
        if len(t_arr) < 2 or len(c_arr) < 2:
            continue
        if not (np.all(np.isfinite(t_arr)) and np.all(np.isfinite(c_arr))):
            issues.append(f"non_finite_pre_trajectory:{metric}")
            continue

        t_x = np.arange(len(t_arr), dtype=float)
        c_x = np.arange(len(c_arr), dtype=float)
        t_slope = float(np.polyfit(t_x, t_arr, 1)[0])
        c_slope = float(np.polyfit(c_x, c_arr, 1)[0])
        slope_diff = abs(t_slope - c_slope)
        baseline_scale = max(float(np.mean(np.abs(t_arr))), float(np.mean(np.abs(c_arr))), 1.0)
        norm_slope_diff = slope_diff / baseline_scale

        per_metric_slopes[metric] = {
            "treatment_slope": round(t_slope, 6),
            "control_slope": round(c_slope, 6),
            "abs_slope_diff": round(slope_diff, 6),
            "normalized_slope_diff": round(norm_slope_diff, 6),
        }
        if slope_diff > max_slope_diff or norm_slope_diff > max_normalized_slope_diff:
            issues.append(
                f"pre_intervention_trend_divergence:{metric}(slope_diff={slope_diff:.3f},norm={norm_slope_diff:.3f})"
            )

    return {
        "passed": len(issues) == 0,
        "checked": len(per_metric_slopes) > 0,
        "reason": "parallel_trends_verified" if len(issues) == 0 else "pre_intervention_trend_divergence",
        "per_metric_slopes": per_metric_slopes,
        "issues": issues,
    }


def _check_timestamp_series(
    timestamps: Sequence[str] | None,
    *,
    expected_interval_s: float,
    arm_label: str,
) -> list[str]:
    if not timestamps:
        return []
    issues: list[str] = []
    ts = pd.to_datetime(list(timestamps), utc=True, errors="coerce")
    if ts.isna().any():
        issues.append(f"{arm_label}_invalid_timestamps")
        return issues
    if not ts.is_monotonic_increasing:
        issues.append(f"{arm_label}_non_monotonic_timestamps")
    if ts.duplicated().any():
        issues.append(f"{arm_label}_duplicate_timestamps")
    if len(ts) >= 2 and expected_interval_s > 0:
        diffs = pd.Series(ts).diff().dt.total_seconds().dropna()
        max_gap = max(expected_interval_s * 2.5, expected_interval_s + 5.0)
        if (diffs > max_gap).any():
            issues.append(f"{arm_label}_sampling_gap_detected")
    return issues


def validate_intervention_pair(
    raw_pair: InterventionPairObservation | Mapping[str, Any],
    *,
    max_pre_difference_ratio: float = 0.35,
    max_trend_slope_diff: float = 15.0,
    max_normalized_trend_slope_diff: float = 0.25,
) -> dict[str, Any]:
    """Validate a single treatment/control intervention pair against all Step 4 quality gates.

    Never fabricates or repairs invalid measurements; returns a copy of the pair with
    `validation_status` set to `'valid'` or `'rejected:<reason>'` and `validation_issues` populated.
    """
    pair = InterventionPairObservation.from_mapping(raw_pair)
    issues: list[str] = []

    if pair.validation_status.startswith("rejected:"):
        issues.append(pair.validation_status)

    # 1. Synthetic label rejection
    if pair.is_synthetic:
        issues.append("synthetic_treatment_labels_prohibited")

    # 2. Window-splitting rejection
    if pair.window_index is not None and int(pair.window_index) > 0:
        issues.append("window_split_sub_pair_prohibited")

    # 3. Treatment and control identifiers unique and properly linked
    if not pair.pair_id:
        issues.append("missing_pair_id")
    if not pair.treatment_episode_id:
        issues.append("missing_treatment_episode_id")
    if not pair.control_episode_id:
        issues.append("missing_control_episode_id")
    if (
        pair.treatment_episode_id
        and pair.control_episode_id
        and pair.treatment_episode_id == pair.control_episode_id
    ):
        issues.append("treatment_and_control_episode_id_identical")

    # 4. Sampling interval and timestamp compatibility
    if not np.isfinite(pair.sampling_interval) or pair.sampling_interval <= 0.0:
        issues.append("invalid_sampling_interval")
    if pair.control_sampling_interval is not None:
        if (
            not np.isfinite(pair.control_sampling_interval)
            or abs(pair.control_sampling_interval - pair.sampling_interval) > 1e-3
        ):
            issues.append("incompatible_treatment_control_sampling_intervals")

    issues.extend(
        _check_timestamp_series(
            pair.treatment_timestamps,
            expected_interval_s=pair.sampling_interval,
            arm_label="treatment",
        )
    )
    issues.extend(
        _check_timestamp_series(
            pair.control_timestamps,
            expected_interval_s=pair.sampling_interval,
            arm_label="control",
        )
    )

    # 5. Unrelated changes & workload comparability
    if pair.unrelated_changes:
        issues.append(f"unrelated_changes_detected:{','.join(str(x) for x in pair.unrelated_changes)}")
    if (
        pair.workload_concurrency is not None
        and pair.control_workload_concurrency is not None
        and pair.workload_concurrency != pair.control_workload_concurrency
    ):
        issues.append("unrelated_workload_concurrency_mismatch")
    if pair.metadata.get("zero_filled_missing") is True:
        issues.append("silent_zero_fill_detected")

    # 6. Prohibited latency percentile (e.g. latency_p95) and required measurements check
    for block_name, block in (
        ("pre_state", pair.pre_state),
        ("treatment_post", pair.treatment_post),
        ("control_pre", pair.control_pre),
        ("control_post", pair.control_post),
    ):
        if not block:
            issues.append(f"empty_{block_name}")
            continue
        bad_lat = [k for k in block.keys() if k in PROHIBITED_LATENCY_KEYS]
        if bad_lat:
            issues.append(f"incorrect_latency_percentile_in_{block_name}:{','.join(bad_lat)}")

        for req_metric in REQUIRED_FINITE_PAIR_METRICS:
            val = block.get(req_metric)
            if val is None or not np.isfinite(float(val)):
                issues.append(f"missing_or_non_finite_{block_name}.{req_metric}")

        # Unit consistency checks
        cpu_v = block.get("cpu_quota_util_pct")
        if cpu_v is not None and np.isfinite(float(cpu_v)):
            if float(cpu_v) < 0.0 or float(cpu_v) > 100.0:
                issues.append(f"invalid_cpu_unit_bounds_{block_name}:{cpu_v}")

        mem_v = block.get("mem_mb")
        if mem_v is not None and np.isfinite(float(mem_v)):
            if float(mem_v) <= 0.0:
                issues.append(f"invalid_or_zero_filled_mem_mb_{block_name}:{mem_v}")

        p50_v = block.get("latency_p50_ms")
        p90_v = block.get("latency_p90_ms")
        if p50_v is not None and np.isfinite(float(p50_v)) and float(p50_v) <= 0.0:
            issues.append(f"invalid_or_zero_filled_latency_p50_ms_{block_name}:{p50_v}")
        if p90_v is not None and np.isfinite(float(p90_v)) and float(p90_v) <= 0.0:
            issues.append(f"invalid_or_zero_filled_latency_p90_ms_{block_name}:{p90_v}")
        if (
            p50_v is not None
            and p90_v is not None
            and np.isfinite(float(p50_v))
            and np.isfinite(float(p90_v))
            and float(p90_v) < float(p50_v)
        ):
            issues.append(f"latency_quantile_inversion_p90_lt_p50_{block_name}")

        rps_v = block.get("request_rate_rps")
        if rps_v is not None and np.isfinite(float(rps_v)):
            if float(rps_v) < 0.0:
                issues.append(f"negative_request_rate_rps_{block_name}:{rps_v}")

        err_v = block.get("error_rate_pct")
        if err_v is not None:
            if not np.isfinite(float(err_v)) or float(err_v) < 0.0 or float(err_v) > 100.0:
                issues.append(f"invalid_error_rate_pct_bounds_{block_name}:{err_v}")

    # 7. Verify intervention actually occurred on treatment
    rep_pre = float(pair.pre_state.get("replicas") or 1.0)
    cpu_pre = float(pair.pre_state.get("cpu_limit") or 0.5)
    mem_lim_pre = float(pair.pre_state.get("mem_limit_mb") or 256.0)

    rep_post = float(pair.treatment_action.get("replicas", rep_pre))
    cpu_post = float(pair.treatment_action.get("cpu_limit", cpu_pre))
    mem_lim_post = float(pair.treatment_action.get("mem_limit_mb", mem_lim_pre))
    rate_ratio = float(pair.treatment_action.get("rate_limit_ratio", 1.0))

    action_changed = (
        abs(rep_post - rep_pre) > 1e-6
        or abs(cpu_post - cpu_pre) > 1e-6
        or abs(mem_lim_post - mem_lim_pre) > 1e-6
        or abs(rate_ratio - 1.0) > 1e-6
    )
    if not action_changed or pair.intervention_type in {"no_action", "no_action_control", "baseline_observation"}:
        issues.append("treatment_intervention_did_not_occur")

    # 8. Verify control did NOT receive the intervention
    if pair.control_action:
        c_rep_pre = float(pair.control_pre.get("replicas") or rep_pre)
        c_cpu_pre = float(pair.control_pre.get("cpu_limit") or cpu_pre)
        c_mem_pre = float(pair.control_pre.get("mem_limit_mb") or mem_lim_pre)
        c_rep_post = float(pair.control_action.get("replicas", c_rep_pre))
        c_cpu_post = float(pair.control_action.get("cpu_limit", c_cpu_pre))
        c_mem_post = float(pair.control_action.get("mem_limit_mb", c_mem_pre))
        c_rate = float(pair.control_action.get("rate_limit_ratio", 1.0))
        if (
            abs(c_rep_post - c_rep_pre) > 1e-6
            or abs(c_cpu_post - c_cpu_pre) > 1e-6
            or abs(c_mem_post - c_mem_pre) > 1e-6
            or abs(c_rate - 1.0) > 1e-6
        ):
            issues.append("control_received_intervention")

    # 9. Verify treatment and control pre-intervention levels are comparable
    for metric in REQUIRED_FINITE_PAIR_METRICS:
        t_val = pair.pre_state.get(metric)
        c_val = pair.control_pre.get(metric)
        if t_val is not None and c_val is not None and np.isfinite(float(t_val)) and np.isfinite(float(c_val)):
            denom = max(abs(float(t_val)), abs(float(c_val)), 1.0)
            rel_diff = abs(float(t_val) - float(c_val)) / denom
            if rel_diff > max_pre_difference_ratio:
                issues.append(f"pre_intervention_baseline_mismatch:{metric}(rel_diff={rel_diff:.3f})")

    # 10. Pre-intervention parallel trend check
    trend_check = check_pre_intervention_parallel_trends(
        pair.treatment_pre_trajectory,
        pair.control_pre_trajectory,
        max_slope_diff=max_trend_slope_diff,
        max_normalized_slope_diff=max_normalized_trend_slope_diff,
    )
    if not trend_check["passed"]:
        issues.extend(trend_check["issues"])

    passed = len(issues) == 0
    status = "valid" if passed else f"rejected:{issues[0]}"
    validated_pair = replace(
        pair,
        validation_status=status,
        validation_issues=issues,
    )
    return {
        "passed": passed,
        "validation_status": status,
        "issues": issues,
        "trend_check": trend_check,
        "pair": validated_pair,
    }


def validate_intervention_pair_dataset(
    pairs: Sequence[InterventionPairObservation | Mapping[str, Any]],
    *,
    max_pre_difference_ratio: float = 0.35,
    max_trend_slope_diff: float = 15.0,
) -> dict[str, Any]:
    """Validate a collection of intervention pairs, enforcing cross-pair identifier uniqueness."""
    seen_pair_ids: set[str] = set()
    seen_episode_ids: set[str] = set()
    seen_base_experiments: set[str] = set()

    valid_pairs: list[InterventionPairObservation] = []
    rejected_pairs: list[InterventionPairObservation] = []
    dataset_issues: list[str] = []

    for raw in pairs:
        single = validate_intervention_pair(
            raw,
            max_pre_difference_ratio=max_pre_difference_ratio,
            max_trend_slope_diff=max_trend_slope_diff,
        )
        p: InterventionPairObservation = single["pair"]
        pair_issues = list(single["issues"])

        if p.pair_id in seen_pair_ids:
            pair_issues.append(f"duplicate_pair_id:{p.pair_id}")
            dataset_issues.append(f"duplicate_pair_id:{p.pair_id}")
        else:
            seen_pair_ids.add(p.pair_id)

        if p.treatment_episode_id in seen_episode_ids:
            pair_issues.append(f"duplicate_treatment_episode_id:{p.treatment_episode_id}")
            dataset_issues.append(f"duplicate_treatment_episode_id:{p.treatment_episode_id}")
        elif p.treatment_episode_id:
            seen_episode_ids.add(p.treatment_episode_id)

        if p.control_episode_id in seen_episode_ids:
            pair_issues.append(f"duplicate_control_episode_id:{p.control_episode_id}")
            dataset_issues.append(f"duplicate_control_episode_id:{p.control_episode_id}")
        elif p.control_episode_id:
            seen_episode_ids.add(p.control_episode_id)

        if p.base_experiment_id:
            if p.base_experiment_id in seen_base_experiments:
                pair_issues.append(f"window_split_duplicate_base_experiment:{p.base_experiment_id}")
                dataset_issues.append(f"window_split_duplicate_base_experiment:{p.base_experiment_id}")
            else:
                seen_base_experiments.add(p.base_experiment_id)

        if p.is_synthetic:
            dataset_issues.append(f"synthetic_pair_in_dataset:{p.pair_id}")

        if len(pair_issues) == 0:
            valid_pairs.append(p)
        else:
            rejected_pairs.append(
                replace(
                    p,
                    validation_status=f"rejected:{pair_issues[0]}",
                    validation_issues=pair_issues,
                )
            )

    return {
        "dataset_passed": len(dataset_issues) == 0 and len(valid_pairs) > 0,
        "dataset_issues": dataset_issues,
        "valid_pairs": valid_pairs,
        "rejected_pairs": rejected_pairs,
        "valid_count": len(valid_pairs),
        "rejected_count": len(rejected_pairs),
    }
