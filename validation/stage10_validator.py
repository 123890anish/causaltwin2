"""Stage 10: Offline Intervention Results Validation Pipeline for CausalTwin AI."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from validation.stage9c_runner import (
    METRIC_UNITS,
    PILOT_V1_OUTPUT_ROOT,
    PROJECT_ROOT,
    SIGN_CONVENTIONS,
    STAGE9C_INTERVENTIONS,
    VALIDATED_STAGE9B_STEP_INTERVAL_S,
    validate_dataset_for_training,
)

TREATMENT_CATEGORIES: tuple[str, ...] = (
    "replica_scaling",
    "cpu_limit_adjustment",
    "memory_limit_adjustment",
    "combined_cpu_replica",
)

INDIVIDUAL_TREATMENTS: frozenset[str] = frozenset(
    {
        "replica_scaling",
        "cpu_limit_adjustment",
        "memory_limit_adjustment",
    }
)

REQUIRED_RAW_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "step_idx",
    "phase",
    "replica_count",
    "cpu_quota_util_pct",
    "cpu_quota_util_interval_pct",
    "total_cpu_pct",
    "mem_mb",
    "latency_p50_ms",
    "latency_p90_ms",
    "request_rate_rps",
    "error_rate_pct",
    "db_response_ms",
    "cpu_limit",
    "mem_limit_mb",
    "restart_count",
    "experiment_id",
    "missing_samples",
    "collection_errors",
)

NUMERIC_RAW_COLUMNS: tuple[str, ...] = (
    "step_idx",
    "replica_count",
    "cpu_quota_util_pct",
    "cpu_quota_util_interval_pct",
    "total_cpu_pct",
    "mem_mb",
    "latency_p50_ms",
    "latency_p90_ms",
    "request_rate_rps",
    "error_rate_pct",
    "db_response_ms",
    "cpu_limit",
    "mem_limit_mb",
    "restart_count",
    "missing_samples",
)

EVALUATION_METRICS: tuple[str, ...] = (
    "p50_ms",
    "p90_ms",
    "cpu_quota_util_pct",
    "mem_mb",
    "error_pct",
    "rps",
    "db_response_ms",
)

# Two-sided 95% Student's t critical values for small degrees of freedom (df = 1..20).
_T_CRIT_95: dict[int, float] = {
    1: 12.7062047364,
    2: 4.3026527299,
    3: 3.1824463053,
    4: 2.7764451052,
    5: 2.5705818366,
    6: 2.4469118488,
    7: 2.3646242510,
    8: 2.3060041350,
    9: 2.2621571627,
    10: 2.2281388520,
    11: 2.2009851601,
    12: 2.1788128297,
    13: 2.1603686565,
    14: 2.1447866879,
    15: 2.1314495456,
    16: 2.1199052992,
    17: 2.1098155778,
    18: 2.1009220402,
    19: 2.0930240544,
    20: 2.0859634473,
}


def _t_critical_95(df: int) -> float:
    """Return two-sided 95% Student's t critical value for df >= 1."""
    if df <= 0:
        raise ValueError(f"Degrees of freedom must be >= 1, got {df}")
    if df in _T_CRIT_95:
        return _T_CRIT_95[df]
    return 1.9599639845


def _resolve_root(dataset_root: Path) -> Path:
    return dataset_root if dataset_root.is_absolute() else PROJECT_ROOT / dataset_root


def load_stage9c_artifacts(dataset_root: Path = PILOT_V1_OUTPUT_ROOT) -> dict[str, Any]:
    """Load Stage 9C manifest, processed tables, and raw telemetry without fabricating missing data."""
    root = _resolve_root(dataset_root)
    proc_dir = root / "processed"
    raw_dir = root / "raw"

    required_files = {
        "manifest": proc_dir / "experiment_manifest.json",
        "outcomes_parquet": proc_dir / "intervention_outcomes.parquet",
        "metadata_parquet": proc_dir / "intervention_metadata.parquet",
        "paired_parquet": proc_dir / "paired_effects.parquet",
    }
    missing_files = [str(p.as_posix()) for p in required_files.values() if not p.exists()]
    if not root.exists():
        missing_files.insert(0, str(root.as_posix()))

    if missing_files:
        return {
            "dataset_present": False,
            "status": "NOT_VERIFIED",
            "dataset_root": str(root.as_posix()),
            "missing_files": missing_files,
            "manifest": None,
            "outcomes_df": pd.DataFrame(),
            "metadata_df": pd.DataFrame(),
            "paired_df": pd.DataFrame(),
            "raw_dfs": {},
        }

    manifest = json.loads(required_files["manifest"].read_text(encoding="utf-8"))
    outcomes_df = pd.read_parquet(required_files["outcomes_parquet"])
    metadata_df = pd.read_parquet(required_files["metadata_parquet"])
    paired_df = pd.read_parquet(required_files["paired_parquet"])

    raw_dfs: dict[str, pd.DataFrame] = {}
    source_df = metadata_df if not metadata_df.empty else outcomes_df
    if not source_df.empty and "experiment_id" in source_df.columns:
        for _, row in source_df.iterrows():
            exp_id = str(row["experiment_id"])
            raw_path_str = str(row.get("raw_telemetry_path", "") or "")
            candidates: list[Path] = []
            if raw_path_str:
                p = Path(raw_path_str)
                candidates.append(p if p.is_absolute() else PROJECT_ROOT / p)
            candidates.append(raw_dir / f"{exp_id}.csv")
            for cand in candidates:
                if cand.exists() and cand.is_file():
                    raw_dfs[exp_id] = pd.read_csv(cand)
                    break

    return {
        "dataset_present": True,
        "status": "LOADED",
        "dataset_root": str(root.as_posix()),
        "missing_files": [],
        "manifest": manifest,
        "outcomes_df": outcomes_df,
        "metadata_df": metadata_df,
        "paired_df": paired_df,
        "raw_dfs": raw_dfs,
    }


def _check_label_consistency(assignment: str, iv_type: str) -> tuple[bool, str]:
    if assignment not in {"treatment", "control", "baseline"}:
        return False, f"invalid_treatment_assignment:{assignment}"
    if iv_type not in STAGE9C_INTERVENTIONS:
        return False, f"invalid_intervention_type:{iv_type}"
    if assignment == "treatment" and iv_type not in INDIVIDUAL_TREATMENTS and iv_type != "combined_cpu_replica":
        return False, f"treatment_cannot_have_intervention_type:{iv_type}"
    if assignment == "control" and iv_type != "no_action_control":
        return False, f"control_must_have_no_action_control_got:{iv_type}"
    if assignment == "baseline" and iv_type != "baseline_observation":
        return False, f"baseline_must_have_baseline_observation_got:{iv_type}"
    return True, "ok"


def validate_raw_telemetry_dataframe(
    raw_df: pd.DataFrame,
    *,
    expected_experiment_id: str | None = None,
    expected_step_interval_s: float = VALIDATED_STAGE9B_STEP_INTERVAL_S,
) -> tuple[bool, list[str]]:
    """Stage 10.1 deep validation of a single experiment's raw telemetry CSV."""
    reasons: list[str] = []
    if raw_df.empty:
        return False, ["empty_raw_telemetry"]

    missing_cols = [c for c in REQUIRED_RAW_COLUMNS if c not in raw_df.columns]
    if missing_cols:
        reasons.append(f"missing_columns:{','.join(missing_cols)}")
        return False, reasons

    phases = set(raw_df["phase"].astype(str))
    if "pre_intervention" not in phases or "post_intervention" not in phases:
        reasons.append("missing_pre_or_post_phase")

    for col in NUMERIC_RAW_COLUMNS:
        series = pd.to_numeric(raw_df[col], errors="coerce")
        if series.isna().any():
            reasons.append(f"nan_or_non_numeric_{col}")
        elif np.isinf(series.to_numpy(dtype=float)).any():
            reasons.append(f"inf_values_{col}")

    if raw_df["experiment_id"].isna().any():
        reasons.append("missing_experiment_id")
    elif expected_experiment_id is not None:
        exp_ids = set(raw_df["experiment_id"].astype(str))
        if exp_ids != {expected_experiment_id}:
            reasons.append(f"experiment_id_mismatch:{sorted(exp_ids)}!={expected_experiment_id}")

    try:
        ts = pd.to_datetime(raw_df["timestamp"], format="ISO8601", utc=True)
    except Exception:
        reasons.append("invalid_timestamp_format")
        ts = None

    if ts is not None:
        if ts.isna().any():
            reasons.append("missing_timestamps")
        else:
            if not ts.is_monotonic_increasing:
                reasons.append("non_monotonic_timestamps")
            if ts.duplicated().any():
                reasons.append("duplicate_timestamps")

    # Sampling gaps: step_idx continuity and timestamp gaps within each phase
    for phase_name in ("pre_intervention", "post_intervention"):
        p_df = raw_df[raw_df["phase"].astype(str) == phase_name]
        if p_df.empty:
            continue
        steps = pd.to_numeric(p_df["step_idx"], errors="coerce")
        if not steps.isna().any() and len(steps) > 1:
            diffs = steps.diff().dropna()
            if (diffs != 1).any():
                reasons.append(f"sampling_step_gap_{phase_name}")
        if ts is not None and len(p_df) > 1:
            p_ts = pd.to_datetime(p_df["timestamp"], format="ISO8601", utc=True)
            dt_s = p_ts.diff().dt.total_seconds().dropna()
            if (dt_s > max(expected_step_interval_s * 2.5, expected_step_interval_s + 5.0)).any():
                reasons.append(f"sampling_time_gap_{phase_name}")

    if (pd.to_numeric(raw_df["missing_samples"], errors="coerce").fillna(1) > 0).any():
        reasons.append("nonzero_missing_samples")

    # Unit and physical bounds checks
    if (pd.to_numeric(raw_df["latency_p50_ms"], errors="coerce") < 0).any():
        reasons.append("negative_latency_p50_ms")
    if (pd.to_numeric(raw_df["latency_p90_ms"], errors="coerce") < pd.to_numeric(raw_df["latency_p50_ms"], errors="coerce")).any():
        reasons.append("unit_or_quantile_inversion_p90_lt_p50")
    if (pd.to_numeric(raw_df["mem_mb"], errors="coerce") < 0).any():
        reasons.append("negative_mem_mb")
    err_vals = pd.to_numeric(raw_df["error_rate_pct"], errors="coerce")
    if ((err_vals < 0) | (err_vals > 100)).any():
        reasons.append("error_rate_pct_out_of_0_100_bounds")
    if (pd.to_numeric(raw_df["request_rate_rps"], errors="coerce") < 0).any():
        reasons.append("negative_request_rate_rps")
    if (pd.to_numeric(raw_df["db_response_ms"], errors="coerce") < 0).any():
        reasons.append("negative_db_response_ms")
    if (pd.to_numeric(raw_df["cpu_limit"], errors="coerce") <= 0).any():
        reasons.append("non_positive_cpu_limit")
    if (pd.to_numeric(raw_df["mem_limit_mb"], errors="coerce") <= 0).any():
        reasons.append("non_positive_mem_limit_mb")
    if (pd.to_numeric(raw_df["replica_count"], errors="coerce") < 1).any():
        reasons.append("invalid_replica_count_lt_1")

    if "limit_mismatch" in raw_df.columns:
        lm = raw_df["limit_mismatch"].astype(str).str.lower().isin({"true", "1"})
        if lm.any():
            reasons.append("container_limit_mismatch")

    return (len(reasons) == 0), sorted(set(reasons))


def validate_stage10_raw_telemetry(
    artifacts: dict[str, Any],
    *,
    expected_step_interval_s: float = VALIDATED_STAGE9B_STEP_INTERVAL_S,
    expected_units: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Stage 10.1: Validate manifest units, experiment metadata, and raw telemetry CSVs."""
    if not artifacts.get("dataset_present"):
        return {
            "status": "NOT_VERIFIED",
            "reason": "missing_stage9c_pilot_dataset",
            "missing_files": artifacts.get("missing_files", []),
            "units_status": "NOT_VERIFIED",
            "unit_mismatches": [],
            "experiments_checked": 0,
            "experiments_passed": 0,
            "experiments_failed": 0,
            "experiment_results": [],
        }

    manifest = artifacts.get("manifest") or {}
    target_units = expected_units or METRIC_UNITS
    actual_units = manifest.get("units") or {}
    unit_mismatches: list[str] = []
    for k, expected_u in target_units.items():
        if actual_units.get(k) != expected_u:
            unit_mismatches.append(f"{k}:expected={expected_u},actual={actual_units.get(k)}")
    units_status = "PASS" if not unit_mismatches else "FAIL"

    meta_df = artifacts["metadata_df"]
    if meta_df.empty:
        meta_df = artifacts["outcomes_df"]
    raw_dfs: dict[str, pd.DataFrame] = artifacts.get("raw_dfs", {})

    exp_results: list[dict[str, Any]] = []
    passed = 0
    failed = 0

    for _, row in meta_df.iterrows():
        exp_id = str(row.get("experiment_id", "") or "").strip()
        pair_id = str(row.get("pair_id", "") or "").strip()
        arm = str(row.get("treatment_assignment", "") or "").strip()
        iv_type = str(row.get("intervention_type", "") or "").strip()
        reasons: list[str] = []

        if not exp_id:
            reasons.append("missing_experiment_id")
        if not pair_id:
            reasons.append("missing_pair_id")

        lbl_ok, lbl_msg = _check_label_consistency(arm, iv_type)
        if not lbl_ok:
            reasons.append(lbl_msg)

        ooms = pd.to_numeric(row.get("oom_events", 0), errors="coerce")
        if pd.notna(ooms) and int(ooms) != 0:
            reasons.append(f"oom_events={int(ooms)}")

        restarts = pd.to_numeric(row.get("restart_count", 0), errors="coerce")
        if pd.notna(restarts) and int(restarts) > 0:
            reasons.append(f"restart_count={int(restarts)}")

        validity = str(row.get("experiment_validity", "") or "")
        if validity != "valid":
            reasons.append(f"experiment_validity={validity or 'missing'}")

        if arm in {"control", "baseline"}:
            rep_delta = pd.to_numeric(row.get("replica_delta", 0), errors="coerce")
            cpu_delta = pd.to_numeric(row.get("per_replica_cpu_delta", 0), errors="coerce")
            if pd.notna(rep_delta) and int(rep_delta) != 0:
                reasons.append(f"unexpected_control_replica_delta={int(rep_delta)}")
            if pd.notna(cpu_delta) and abs(float(cpu_delta)) > 1e-6:
                reasons.append(f"unexpected_control_cpu_delta={float(cpu_delta)}")

        if exp_id in raw_dfs:
            raw_ok, raw_reasons = validate_raw_telemetry_dataframe(
                raw_dfs[exp_id],
                expected_experiment_id=exp_id,
                expected_step_interval_s=expected_step_interval_s,
            )
            if not raw_ok:
                reasons.extend(raw_reasons)
        else:
            reasons.append("missing_raw_telemetry_csv")

        status = "PASS" if not reasons else "FAIL"
        if status == "PASS":
            passed += 1
        else:
            failed += 1
        exp_results.append(
            {
                "experiment_id": exp_id,
                "pair_id": pair_id,
                "treatment_assignment": arm,
                "intervention_type": iv_type,
                "status": status,
                "reasons": reasons,
            }
        )

    overall_status = "PASS" if (units_status == "PASS" and failed == 0 and passed > 0) else "FAIL"
    return {
        "status": overall_status,
        "units_status": units_status,
        "unit_mismatches": unit_mismatches,
        "experiments_checked": len(exp_results),
        "experiments_passed": passed,
        "experiments_failed": failed,
        "experiment_results": exp_results,
    }


def _extract_db_ms_windows(
    row: pd.Series,
    raw_dfs: dict[str, pd.DataFrame] | None,
) -> tuple[float, float]:
    """Return (pre_db_response_ms, post_db_response_ms) from outcomes row or raw telemetry."""
    if "pre_db_response_ms" in row and "post_db_response_ms" in row:
        pre_v = pd.to_numeric(row["pre_db_response_ms"], errors="coerce")
        post_v = pd.to_numeric(row["post_db_response_ms"], errors="coerce")
        if pd.notna(pre_v) and pd.notna(post_v):
            return float(pre_v), float(post_v)

    exp_id = str(row.get("experiment_id", ""))
    if raw_dfs and exp_id in raw_dfs:
        rdf = raw_dfs[exp_id]
        if not rdf.empty and "phase" in rdf.columns and "db_response_ms" in rdf.columns:
            pre_s = pd.to_numeric(rdf[rdf["phase"] == "pre_intervention"]["db_response_ms"], errors="coerce").dropna()
            post_s = pd.to_numeric(rdf[rdf["phase"] == "post_intervention"]["db_response_ms"], errors="coerce").dropna()
            if not pre_s.empty and not post_s.empty:
                return float(pre_s.mean()), float(post_s.mean())
    return math.nan, math.nan


def _windows_match(t_exp_id: str, c_exp_id: str, raw_dfs: dict[str, pd.DataFrame] | None) -> tuple[bool, str]:
    if not raw_dfs or t_exp_id not in raw_dfs or c_exp_id not in raw_dfs:
        return True, "raw_windows_not_checked"
    t_df = raw_dfs[t_exp_id]
    c_df = raw_dfs[c_exp_id]
    for phase in ("pre_intervention", "post_intervention"):
        t_n = int((t_df["phase"] == phase).sum())
        c_n = int((c_df["phase"] == phase).sum())
        if t_n == 0 or c_n == 0 or t_n != c_n:
            return False, f"mismatched_window_length_{phase}:treat={t_n},ctrl={c_n}"
    return True, "ok"


def compute_validated_paired_did(
    outcomes_df: pd.DataFrame,
    raw_dfs: dict[str, pd.DataFrame] | None = None,
    *,
    expected_step_interval_s: float = VALIDATED_STAGE9B_STEP_INTERVAL_S,
) -> dict[str, Any]:
    """Stage 10.3: Compute matched-pair DiD with strict pair, label, window, and telemetry checks."""
    if outcomes_df.empty:
        return {
            "status": "NOT_VERIFIED",
            "paired_df": pd.DataFrame(),
            "rejected_pairs": [],
            "methodological_note": (
                "DiD = (Treatment_post - Treatment_pre) - (Control_post - Control_pre). "
                "Measures paired association only; does not prove causality."
            ),
        }

    rows: list[dict[str, Any]] = []
    rejected_pairs: list[dict[str, Any]] = []

    for pair_id, grp in outcomes_df.groupby("pair_id", sort=False):
        pair_str = str(pair_id)
        if pair_str.startswith("baseline"):
            continue

        valid_grp = grp[grp["experiment_validity"] == "valid"] if "experiment_validity" in grp.columns else grp
        treat = valid_grp[valid_grp["treatment_assignment"] == "treatment"]
        ctrl = valid_grp[valid_grp["treatment_assignment"] == "control"]

        if len(treat) != 1 or len(ctrl) != 1:
            rejected_pairs.append(
                {
                    "pair_id": pair_str,
                    "reason": f"incomplete_or_invalid_pair:valid_treat={len(treat)},valid_ctrl={len(ctrl)}",
                }
            )
            continue

        t = treat.iloc[0]
        c = ctrl.iloc[0]
        t_iv = str(t.get("intervention_type", ""))
        c_iv = str(c.get("intervention_type", ""))
        t_ok, t_msg = _check_label_consistency("treatment", t_iv)
        c_ok, c_msg = _check_label_consistency("control", c_iv)
        if not t_ok or not c_ok:
            rejected_pairs.append({"pair_id": pair_str, "reason": f"label_mismatch:{t_msg};{c_msg}"})
            continue

        t_exp_id = str(t["experiment_id"])
        c_exp_id = str(c["experiment_id"])
        if raw_dfs:
            raw_fail_reasons: list[str] = []
            for eid in (t_exp_id, c_exp_id):
                if eid in raw_dfs:
                    r_ok, r_reasons = validate_raw_telemetry_dataframe(
                        raw_dfs[eid],
                        expected_experiment_id=eid,
                        expected_step_interval_s=expected_step_interval_s,
                    )
                    if not r_ok:
                        raw_fail_reasons.append(f"{eid}:{','.join(r_reasons)}")
            if raw_fail_reasons:
                rejected_pairs.append(
                    {
                        "pair_id": pair_str,
                        "reason": f"raw_telemetry_validation_failed:{';'.join(raw_fail_reasons)}",
                    }
                )
                continue

        win_ok, win_msg = _windows_match(t_exp_id, c_exp_id, raw_dfs)
        if not win_ok:
            rejected_pairs.append({"pair_id": pair_str, "reason": win_msg})
            continue

        effect_scope = "combined_intervention" if t_iv == "combined_cpu_replica" else "single_intervention"
        row: dict[str, Any] = {
            "pair_id": pair_str,
            "scenario_id": str(t.get("scenario_id", "")),
            "intervention_type": t_iv,
            "effect_scope": effect_scope,
            "workload_concurrency": int(t.get("workload_concurrency", 1)),
            "treatment_experiment_id": str(t["experiment_id"]),
            "control_experiment_id": str(c["experiment_id"]),
        }

        non_finite = False
        for metric in ("p50_ms", "p90_ms", "cpu_quota_util_pct", "mem_mb", "error_pct", "rps"):
            vals = [
                pd.to_numeric(t.get(f"pre_{metric}"), errors="coerce"),
                pd.to_numeric(t.get(f"post_{metric}"), errors="coerce"),
                pd.to_numeric(c.get(f"pre_{metric}"), errors="coerce"),
                pd.to_numeric(c.get(f"post_{metric}"), errors="coerce"),
            ]
            if any(pd.isna(v) or not math.isfinite(float(v)) for v in vals):
                non_finite = True
                break
            t_pre, t_post, c_pre, c_post = (float(v) for v in vals)
            t_delta = t_post - t_pre
            c_delta = c_post - c_pre
            row[f"treat_pre_{metric}"] = round(t_pre, 4)
            row[f"treat_post_{metric}"] = round(t_post, 4)
            row[f"ctrl_pre_{metric}"] = round(c_pre, 4)
            row[f"ctrl_post_{metric}"] = round(c_post, 4)
            row[f"treat_delta_{metric}"] = round(t_delta, 4)
            row[f"ctrl_delta_{metric}"] = round(c_delta, 4)
            row[f"did_{metric}"] = round(t_delta - c_delta, 4)

        if non_finite:
            rejected_pairs.append({"pair_id": pair_str, "reason": "non_finite_metric_values"})
            continue

        t_db_pre, t_db_post = _extract_db_ms_windows(t, raw_dfs)
        c_db_pre, c_db_post = _extract_db_ms_windows(c, raw_dfs)
        if all(math.isfinite(v) for v in (t_db_pre, t_db_post, c_db_pre, c_db_post)):
            t_db_delta = t_db_post - t_db_pre
            c_db_delta = c_db_post - c_db_pre
            row["treat_delta_db_response_ms"] = round(t_db_delta, 4)
            row["ctrl_delta_db_response_ms"] = round(c_db_delta, 4)
            row["did_db_response_ms"] = round(t_db_delta - c_db_delta, 4)
        else:
            row["treat_delta_db_response_ms"] = math.nan
            row["ctrl_delta_db_response_ms"] = math.nan
            row["did_db_response_ms"] = math.nan

        rows.append(row)

    paired_df = pd.DataFrame(rows)
    status = "PASS" if not paired_df.empty and not rejected_pairs else ("PARTIAL" if not paired_df.empty else "FAIL")
    return {
        "status": status,
        "paired_df": paired_df,
        "rejected_pairs": rejected_pairs,
        "methodological_note": (
            "DiD = (Treatment_post - Treatment_pre) - (Control_post - Control_pre). "
            "Measures paired association in an exploratory pilot; does not prove causality."
        ),
    }


def evaluate_treatment_vs_control(
    outcomes_df: pd.DataFrame,
    raw_dfs: dict[str, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Stage 10.2: Compare treatment runs against matched no-action controls per category."""
    did_res = compute_validated_paired_did(outcomes_df, raw_dfs=raw_dfs)
    paired_df: pd.DataFrame = did_res["paired_df"]
    if paired_df.empty:
        return {
            "status": "NOT_VERIFIED" if outcomes_df.empty else "FAIL",
            "categories": {},
            "rejected_pairs": did_res["rejected_pairs"],
        }

    categories: dict[str, Any] = {}
    for cat in TREATMENT_CATEGORIES:
        sub = paired_df[paired_df["intervention_type"] == cat]
        if sub.empty:
            categories[cat] = {"status": "NOT_VERIFIED", "n_pairs": 0, "metrics": {}}
            continue
        metrics_summary: dict[str, Any] = {}
        for m in EVALUATION_METRICS:
            t_col = f"treat_delta_{m}"
            c_col = f"ctrl_delta_{m}"
            d_col = f"did_{m}"
            if d_col not in sub.columns or sub[d_col].isna().all():
                metrics_summary[m] = {"status": "NOT_VERIFIED"}
                continue
            metrics_summary[m] = {
                "status": "VERIFIED",
                "mean_treat_delta": round(float(sub[t_col].mean()), 4),
                "mean_ctrl_delta": round(float(sub[c_col].mean()), 4),
                "mean_did": round(float(sub[d_col].mean()), 4),
            }
        categories[cat] = {
            "status": "VERIFIED",
            "effect_scope": "combined_intervention" if cat == "combined_cpu_replica" else "single_intervention",
            "n_pairs": int(len(sub)),
            "metrics": metrics_summary,
        }
    return {"status": "VERIFIED", "categories": categories, "rejected_pairs": did_res["rejected_pairs"]}


def evaluate_paired_statistics(paired_df: pd.DataFrame) -> dict[str, Any]:
    """Stage 10.4: Compute small-sample DiD statistics, CIs, consistency, and outlier sensitivity."""
    if paired_df.empty:
        return {
            "status": "NOT_VERIFIED",
            "categories": {},
            "exploratory_caveat": (
                "Two matched pairs per category (df=1) provide exploratory evidence only; "
                "not sufficient for statistical significance or reliable generalization."
            ),
        }

    categories: dict[str, Any] = {}
    for cat in TREATMENT_CATEGORIES:
        sub = paired_df[paired_df["intervention_type"] == cat]
        if sub.empty:
            categories[cat] = {"status": "NOT_VERIFIED", "n_pairs": 0, "metrics": {}}
            continue

        scope = "combined_intervention" if cat == "combined_cpu_replica" else "single_intervention"
        metrics_stats: dict[str, Any] = {}
        for m in EVALUATION_METRICS:
            col = f"did_{m}"
            if col not in sub.columns:
                continue
            vals = pd.to_numeric(sub[col], errors="coerce").dropna().to_numpy(dtype=float)
            n = int(len(vals))
            if n == 0:
                metrics_stats[m] = {"status": "NOT_VERIFIED", "n_pairs": 0}
                continue

            mean_v = float(np.mean(vals))
            median_v = float(np.median(vals))
            std_v = float(np.std(vals, ddof=1)) if n >= 2 else None
            ci_95: tuple[float, float] | None = None
            if n >= 2 and std_v is not None:
                se = std_v / math.sqrt(n)
                half_w = _t_critical_95(n - 1) * se
                ci_95 = (round(mean_v - half_w, 4), round(mean_v + half_w, 4))

            if np.all(vals < 0):
                direction = "negative"
                consistent = True
            elif np.all(vals > 0):
                direction = "positive"
                consistent = True
            elif np.all(vals == 0):
                direction = "zero"
                consistent = True
            else:
                direction = "mixed"
                consistent = False

            loo_means = [float(np.mean(np.delete(vals, i))) for i in range(n)] if n >= 2 else [mean_v]
            rep_diff = round(float(np.max(vals) - np.min(vals)), 4) if n >= 2 else None

            metrics_stats[m] = {
                "status": "VERIFIED",
                "n_pairs": n,
                "pair_values": [
                    {"pair_id": str(pid), "did": round(float(v), 4)}
                    for pid, v in zip(sub.loc[sub[col].notna(), "pair_id"], vals)
                ],
                "mean": round(mean_v, 4),
                "median": round(median_v, 4),
                "std": round(std_v, 4) if std_v is not None else None,
                "ci_95": ci_95,
                "direction": direction,
                "consistent_direction": consistent,
                "loo_mean_range": (round(min(loo_means), 4), round(max(loo_means), 4)),
                "repetition_spread": rep_diff,
            }

        categories[cat] = {
            "status": "VERIFIED",
            "effect_scope": scope,
            "n_pairs": int(len(sub)),
            "metrics": metrics_stats,
        }

    return {
        "status": "VERIFIED",
        "categories": categories,
        "exploratory_caveat": (
            "Two matched pairs per category (df=1, t_0.975=12.71) provide exploratory evidence only; "
            "confidence intervals are extremely wide and cannot establish statistical significance or generalization."
        ),
    }


def compare_interventions(paired_df: pd.DataFrame, stats_summary: dict[str, Any]) -> dict[str, Any]:
    """Stage 10.5: Side-by-side comparison keeping individual and combined interventions strictly separate."""
    if paired_df.empty or stats_summary.get("status") == "NOT_VERIFIED":
        return {
            "status": "NOT_VERIFIED",
            "individual_treatments": list(INDIVIDUAL_TREATMENTS),
            "combined_treatments": ["combined_cpu_replica"],
            "rows": [],
        }

    rows: list[dict[str, Any]] = []
    for cat in TREATMENT_CATEGORIES:
        cat_stats = stats_summary["categories"].get(cat, {})
        scope = "combined_intervention" if cat == "combined_cpu_replica" else "single_intervention"
        if cat == "combined_cpu_replica" and scope != "combined_intervention":
            raise AssertionError("Combined intervention must be labeled combined_intervention")
        m_stats = cat_stats.get("metrics", {})
        rows.append(
            {
                "intervention_type": cat,
                "effect_scope": scope,
                "n_pairs": cat_stats.get("n_pairs", 0),
                "mean_did_p50_ms": m_stats.get("p50_ms", {}).get("mean"),
                "mean_did_p90_ms": m_stats.get("p90_ms", {}).get("mean"),
                "mean_did_cpu_quota_util_pct": m_stats.get("cpu_quota_util_pct", {}).get("mean"),
                "mean_did_mem_mb": m_stats.get("mem_mb", {}).get("mean"),
                "mean_did_error_pct": m_stats.get("error_pct", {}).get("mean"),
                "mean_did_rps": m_stats.get("rps", {}).get("mean"),
                "mean_did_db_response_ms": m_stats.get("db_response_ms", {}).get("mean"),
            }
        )
    return {
        "status": "VERIFIED",
        "individual_treatments": sorted(INDIVIDUAL_TREATMENTS),
        "combined_treatments": ["combined_cpu_replica"],
        "rows": rows,
    }


def assess_dataset_quality(
    artifacts: dict[str, Any],
    raw_validation: dict[str, Any],
    did_result: dict[str, Any],
    dataset_root: Path = PILOT_V1_OUTPUT_ROOT,
) -> dict[str, Any]:
    """Stage 10.6: Evaluate dataset quality, coverage, confounders, and training protection."""
    root = _resolve_root(dataset_root)
    if not artifacts.get("dataset_present"):
        return {
            "status": "NOT_VERIFIED",
            "valid_experiments": 0,
            "total_experiments": 0,
            "complete_matched_pairs": 0,
            "planned_matched_pairs": 8,
            "evidence_status": "NOT_VERIFIED",
            "training_eligible": False,
            "training_gate_ok": False,
            "training_gate_reason": "missing_manifest",
            "confounding_factors": [
                "Live Stage 9C pilot has not been executed yet.",
                "Concurrency=1 exploratory regime limits saturation observability.",
                "Single-host Docker Desktop execution shares host CPU/memory.",
            ],
            "recommendations": [
                "Authorize and execute the 17-run Stage 9C exploratory pilot.",
                "Re-run Stage 10 validation on the collected pilot artifacts.",
            ],
        }

    manifest = artifacts["manifest"]
    outcomes_df: pd.DataFrame = artifacts["outcomes_df"]
    metadata_df: pd.DataFrame = artifacts["metadata_df"]
    paired_df: pd.DataFrame = did_result["paired_df"]

    total_exp = int(len(metadata_df)) if not metadata_df.empty else int(len(outcomes_df))
    valid_exp = int((outcomes_df["experiment_validity"] == "valid").sum()) if not outcomes_df.empty else 0
    complete_pairs = int(len(paired_df))
    train_ok, train_reason = validate_dataset_for_training(root)

    concurrencies = sorted(outcomes_df["workload_concurrency"].dropna().unique().tolist()) if not outcomes_df.empty else []
    configs_covered = sorted(paired_df["intervention_type"].unique().tolist()) if not paired_df.empty else []

    recommendations: list[str] = []
    if complete_pairs < 8:
        recommendations.append(f"Only {complete_pairs}/8 matched pairs are complete; repeat failed/incomplete pairs.")
    for cat in TREATMENT_CATEGORIES:
        cat_n = int((paired_df["intervention_type"] == cat).sum()) if not paired_df.empty else 0
        if cat_n < 5:
            recommendations.append(f"Increase {cat} sample size beyond n={cat_n} pairs before confirmatory inference.")
    if len(concurrencies) <= 1:
        recommendations.append("Follow exploratory concurrency=1 pilot with higher-concurrency regimes in a separate campaign.")

    return {
        "status": "ASSESSED",
        "valid_experiments": valid_exp,
        "total_experiments": total_exp,
        "complete_matched_pairs": complete_pairs,
        "planned_matched_pairs": 8,
        "raw_validation_passed": raw_validation["experiments_passed"],
        "raw_validation_failed": raw_validation["experiments_failed"],
        "configurations_covered": configs_covered,
        "workload_concurrencies": concurrencies,
        "evidence_status": manifest.get("evidence_status"),
        "training_eligible": bool(manifest.get("training_eligible", False)),
        "training_gate_ok": bool(train_ok),
        "training_gate_reason": train_reason,
        "confounding_factors": [
            "Exploratory sample size (2 matched pairs per category) yields df=1.",
            "Single-host Docker Desktop environment may introduce host-level background contention.",
            "Fixed concurrency=1 regime may under-stress CPU/memory limits relative to production load.",
        ],
        "recommendations": recommendations,
    }


def _render_stage10_reports(
    *,
    dataset_root: Path,
    artifacts: dict[str, Any],
    raw_val: dict[str, Any],
    tc_comp: dict[str, Any],
    did_res: dict[str, Any],
    stats_res: dict[str, Any],
    iv_comp: dict[str, Any],
    quality_res: dict[str, Any],
    report_dir: Path,
) -> list[Path]:
    report_dir.mkdir(parents=True, exist_ok=True)
    present = bool(artifacts.get("dataset_present"))
    status_label = "VERIFIED" if present else "NOT VERIFIED"

    # 1. Telemetry Validation Report
    r1 = report_dir / "stage10_telemetry_validation_report.md"
    r1_lines = [
        "# Stage 10.1 — Raw Telemetry Validation Report",
        "",
        f"**Dataset Root:** `{dataset_root.as_posix()}`  ",
        f"**Overall Status:** **{raw_val['status']}**",
        "",
        "## Checks Summary",
        "",
        "| Check | Status | Details |",
        "|---|---|---|",
        f"| Dataset artifacts present | {'PASS' if present else 'NOT VERIFIED'} | Missing: {artifacts.get('missing_files', [])} |",
        f"| Manifest unit consistency | {raw_val['units_status']} | Mismatches: {raw_val['unit_mismatches']} |",
        f"| Raw telemetry & metadata checks | {raw_val['status']} | Checked={raw_val['experiments_checked']}, Passed={raw_val['experiments_passed']}, Failed={raw_val['experiments_failed']} |",
        "",
    ]
    if not present:
        r1_lines.append("> [!NOTE]\n> Real Stage 9C pilot telemetry is not yet available. All empirical checks are marked **NOT VERIFIED**.")
    r1.write_text("\n".join(r1_lines) + "\n", encoding="utf-8")

    # 2. Paired Effect Analysis
    r2 = report_dir / "stage10_paired_effect_analysis.md"
    r2_lines = [
        "# Stage 10.2 & 10.3 — Treatment/Control & Paired Difference-in-Differences Analysis",
        "",
        f"**Status:** **{status_label if present else 'NOT VERIFIED'}**  ",
        f"**Formula:** `DiD = (Treatment after - Treatment before) - (Control after - Control before)`",
        "",
        f"> [!IMPORTANT]\n> {did_res['methodological_note']}",
        "",
        "## Category Summary",
        "",
        "| Category | Effect Scope | Pairs | Mean DiD p50 (ms) | Mean DiD p90 (ms) | Mean DiD CPU (%) | Mean DiD Mem (MB) | Mean DiD Error (%) | Mean DiD RPS | Mean DiD DB (ms) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    if present and iv_comp["rows"]:
        for row in iv_comp["rows"]:
            r2_lines.append(
                f"| {row['intervention_type']} | {row['effect_scope']} | {row['n_pairs']} | "
                f"{row['mean_did_p50_ms']} | {row['mean_did_p90_ms']} | {row['mean_did_cpu_quota_util_pct']} | "
                f"{row['mean_did_mem_mb']} | {row['mean_did_error_pct']} | {row['mean_did_rps']} | {row['mean_did_db_response_ms']} |"
            )
    else:
        for cat in TREATMENT_CATEGORIES:
            scope = "combined_intervention" if cat == "combined_cpu_replica" else "single_intervention"
            r2_lines.append(f"| {cat} | {scope} | 0 | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED |")
    r2.write_text("\n".join(r2_lines) + "\n", encoding="utf-8")

    # 3. Statistical Evaluation
    r3 = report_dir / "stage10_statistical_evaluation.md"
    r3_lines = [
        "# Stage 10.4 — Statistical Evaluation",
        "",
        f"**Status:** **{stats_res['status']}**",
        "",
        f"> [!WARNING]\n> {stats_res['exploratory_caveat']}",
        "",
        "## Category Metrics",
        "",
    ]
    if present and stats_res["categories"]:
        for cat in TREATMENT_CATEGORIES:
            cinfo = stats_res["categories"].get(cat, {})
            r3_lines.append(f"### {cat} (`{cinfo.get('effect_scope', 'N/A')}`, n={cinfo.get('n_pairs', 0)})")
            r3_lines.append("")
            r3_lines.append("| Metric | Mean | Median | Std | 95% CI | Direction | Consistent | LOO Range |")
            r3_lines.append("|---|---:|---:|---:|---|---|---|---:|")
            for m, ms in (cinfo.get("metrics") or {}).items():
                if ms.get("status") != "VERIFIED":
                    r3_lines.append(f"| {m} | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED |")
                else:
                    r3_lines.append(
                        f"| {m} | {ms['mean']} | {ms['median']} | {ms['std']} | {ms['ci_95']} | "
                        f"{ms['direction']} | {ms['consistent_direction']} | {ms['loo_mean_range']} |"
                    )
            r3_lines.append("")
    else:
        r3_lines.append("All statistical metrics are **NOT VERIFIED** pending execution of the Stage 9C pilot.")
    r3.write_text("\n".join(r3_lines) + "\n", encoding="utf-8")

    # 4. Intervention Comparison
    r4 = report_dir / "stage10_intervention_comparison.md"
    r4_lines = [
        "# Stage 10.5 — Intervention Comparison",
        "",
        f"**Status:** **{iv_comp['status']}**",
        "",
        "- Individual treatments (`single_intervention`): `replica_scaling`, `cpu_limit_adjustment`, `memory_limit_adjustment`",
        "- Combined treatment (`combined_intervention`): `combined_cpu_replica` (never attributed to individual treatments)",
        "",
    ]
    if not present:
        r4_lines.append("Cross-intervention comparison is **NOT VERIFIED** pending Stage 9C pilot data.")
    else:
        r4_lines.append("| Intervention | Scope | Pairs | Mean DiD p50 (ms) | Mean DiD p90 (ms) | Mean DiD CPU (%) | Mean DiD RPS |")
        r4_lines.append("|---|---|---:|---:|---:|---:|---:|")
        for row in iv_comp["rows"]:
            r4_lines.append(
                f"| {row['intervention_type']} | {row['effect_scope']} | {row['n_pairs']} | "
                f"{row['mean_did_p50_ms']} | {row['mean_did_p90_ms']} | {row['mean_did_cpu_quota_util_pct']} | {row['mean_did_rps']} |"
            )
    r4.write_text("\n".join(r4_lines) + "\n", encoding="utf-8")

    # 5. Dataset Quality Report
    r5 = report_dir / "stage10_dataset_quality_report.md"
    r5_lines = [
        "# Stage 10.6 — Dataset Quality & Training Eligibility Report",
        "",
        f"**Status:** **{quality_res['status']}**  ",
        f"**Valid Experiments:** {quality_res['valid_experiments']} / {quality_res['total_experiments']}  ",
        f"**Complete Matched Pairs:** {quality_res['complete_matched_pairs']} / {quality_res['planned_matched_pairs']}  ",
        f"**`evidence_status`:** `{quality_res['evidence_status']}`  ",
        f"**`training_eligible`:** `{quality_res['training_eligible']}`  ",
        f"**Training Gate (`validate_dataset_for_training`):** `eligible={quality_res['training_gate_ok']}` (`{quality_res['training_gate_reason']}`)",
        "",
        "## Confounding Factors",
        "",
        *[f"- {c}" for c in quality_res["confounding_factors"]],
        "",
        "## Recommendations",
        "",
        *[f"- {rec}" for rec in quality_res["recommendations"]],
        "",
    ]
    r5.write_text("\n".join(r5_lines) + "\n", encoding="utf-8")

    return [r1, r2, r3, r4, r5]


def run_stage10_validation(
    dataset_root: Path = PILOT_V1_OUTPUT_ROOT,
    *,
    report_dir: Path = PROJECT_ROOT / "reports" / "stage9_intervention",
    write_reports: bool = True,
) -> dict[str, Any]:
    """Execute the full Stage 10 offline validation pipeline on Stage 9C outputs."""
    artifacts = load_stage9c_artifacts(dataset_root)
    raw_val = validate_stage10_raw_telemetry(artifacts)
    tc_comp = evaluate_treatment_vs_control(artifacts["outcomes_df"], raw_dfs=artifacts["raw_dfs"])
    did_res = compute_validated_paired_did(artifacts["outcomes_df"], raw_dfs=artifacts["raw_dfs"])
    stats_res = evaluate_paired_statistics(did_res["paired_df"])
    iv_comp = compare_interventions(did_res["paired_df"], stats_res)
    quality_res = assess_dataset_quality(artifacts, raw_val, did_res, dataset_root=dataset_root)

    written_reports: list[str] = []
    if write_reports:
        paths = _render_stage10_reports(
            dataset_root=dataset_root,
            artifacts=artifacts,
            raw_val=raw_val,
            tc_comp=tc_comp,
            did_res=did_res,
            stats_res=stats_res,
            iv_comp=iv_comp,
            quality_res=quality_res,
            report_dir=report_dir,
        )
        written_reports = [str(p.as_posix()) for p in paths]

    return {
        "dataset_present": artifacts["dataset_present"],
        "raw_validation": raw_val,
        "treatment_vs_control": tc_comp,
        "paired_did": did_res,
        "statistics": stats_res,
        "intervention_comparison": iv_comp,
        "dataset_quality": quality_res,
        "written_reports": written_reports,
    }
