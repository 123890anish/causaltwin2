"""Offline unit tests for Stage 10 Intervention Results Validation (synthetic test fixtures only)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from validation.stage9c_runner import (
    METRIC_UNITS,
    PILOT_TRAINING_RESTRICTION,
    build_stage9c_dataset,
    validate_dataset_for_training,
)
from validation.stage10_validator import (
    compare_interventions,
    compute_validated_paired_did,
    evaluate_paired_statistics,
    load_stage9c_artifacts,
    run_stage10_validation,
    validate_raw_telemetry_dataframe,
    validate_stage10_raw_telemetry,
)


def _make_raw_df(exp_id: str, *, pre_db: float = 10.0, post_db: float = 8.0, n_steps: int = 3) -> pd.DataFrame:
    rows = []
    base_ts = pd.Timestamp("2026-12-04T00:00:00Z")
    step_global = 0
    for phase, db_val in (("pre_intervention", pre_db), ("post_intervention", post_db)):
        for s in range(n_steps):
            rows.append(
                {
                    "timestamp": (base_ts + pd.Timedelta(seconds=3 * step_global)).isoformat().replace("+00:00", "Z"),
                    "step_idx": s,
                    "phase": phase,
                    "replica_count": 1,
                    "cpu_quota_util_pct": 40.0,
                    "cpu_quota_util_interval_pct": 40.0,
                    "total_cpu_pct": 20.0,
                    "mem_mb": 120.0,
                    "latency_p50_ms": 20.0,
                    "latency_p90_ms": 30.0,
                    "request_rate_rps": 10.0,
                    "error_rate_pct": 0.0,
                    "db_response_ms": db_val,
                    "cpu_limit": 0.5,
                    "mem_limit_mb": 256.0,
                    "restart_count": 0,
                    "experiment_id": exp_id,
                    "missing_samples": 0,
                    "collection_errors": "",
                    "limit_mismatch": False,
                }
            )
            step_global += 1
    return pd.DataFrame(rows)


def _make_outcome(
    exp_id: str,
    pair_id: str,
    arm: str,
    iv_type: str,
    *,
    pre_p50: float,
    post_p50: float,
    raw_path: str = "",
    validity: str = "valid",
    oom_events: int = 0,
    restart_count: int = 0,
) -> dict:
    return {
        "experiment_id": exp_id,
        "scenario_id": f"scen_{pair_id}",
        "pair_id": pair_id,
        "treatment_assignment": arm,
        "intervention_type": iv_type,
        "workload_concurrency": 1,
        "replica_delta": 1 if (arm == "treatment" and "replica" in iv_type) else 0,
        "per_replica_cpu_delta": 0.25 if (arm == "treatment" and "cpu" in iv_type) else 0.0,
        "pre_p50_ms": pre_p50,
        "post_p50_ms": post_p50,
        "pre_p90_ms": pre_p50 + 10.0,
        "post_p90_ms": post_p50 + 10.0,
        "pre_rps": 10.0,
        "post_rps": 12.0 if arm == "treatment" else 10.0,
        "pre_error_pct": 0.0,
        "post_error_pct": 0.0,
        "pre_cpu_quota_util_pct": 60.0,
        "post_cpu_quota_util_pct": 40.0 if arm == "treatment" else 60.0,
        "pre_mem_mb": 100.0,
        "post_mem_mb": 110.0,
        "oom_events": oom_events,
        "restart_count": restart_count,
        "experiment_validity": validity,
        "raw_telemetry_path": raw_path,
    }


def _build_synthetic_pilot_dataset(root: Path) -> None:
    raw_dir = root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("pair_rep_01", "replica_scaling", 50.0, 30.0, 50.0, 48.0),   # DiD = -20 - (-2) = -18.0
        ("pair_rep_02", "replica_scaling", 52.0, 34.0, 51.0, 49.0),   # DiD = -18 - (-2) = -16.0
        ("pair_cpu_01", "cpu_limit_adjustment", 60.0, 40.0, 60.0, 58.0),  # DiD = -18.0
        ("pair_cpu_02", "cpu_limit_adjustment", 62.0, 46.0, 61.0, 59.0),  # DiD = -14.0
        ("pair_mem_01", "memory_limit_adjustment", 40.0, 38.0, 40.0, 40.0),  # DiD = -2.0
        ("pair_mem_02", "memory_limit_adjustment", 42.0, 39.0, 41.0, 40.0),  # DiD = -2.0
        ("pair_comb_01", "combined_cpu_replica", 70.0, 35.0, 70.0, 68.0),  # DiD = -33.0
        ("pair_comb_02", "combined_cpu_replica", 72.0, 39.0, 71.0, 69.0),  # DiD = -31.0
    ]
    outcomes = []
    for pair_id, iv, tp0, tp1, cp0, cp1 in specs:
        t_id = f"exp_{pair_id}_t"
        c_id = f"exp_{pair_id}_c"
        t_path = raw_dir / f"{t_id}.csv"
        c_path = raw_dir / f"{c_id}.csv"
        _make_raw_df(t_id, pre_db=12.0, post_db=9.0).to_csv(t_path, index=False)
        _make_raw_df(c_id, pre_db=12.0, post_db=11.0).to_csv(c_path, index=False)
        outcomes.append(_make_outcome(t_id, pair_id, "treatment", iv, pre_p50=tp0, post_p50=tp1, raw_path=str(t_path)))
        outcomes.append(_make_outcome(c_id, pair_id, "control", "no_action_control", pre_p50=cp0, post_p50=cp1, raw_path=str(c_path)))

    build_stage9c_dataset(
        outcomes,
        output_root=root,
        evidence_status="exploratory_pilot",
        training_eligible=False,
        training_restriction=PILOT_TRAINING_RESTRICTION,
    )


def test_01_missing_pilot_data_returns_not_verified(tmp_path: Path) -> None:
    missing_root = tmp_path / "does_not_exist"
    res = run_stage10_validation(missing_root, report_dir=tmp_path / "reports", write_reports=True)
    assert res["dataset_present"] is False
    assert res["raw_validation"]["status"] == "NOT_VERIFIED"
    assert res["paired_did"]["status"] == "NOT_VERIFIED"
    assert res["statistics"]["status"] == "NOT_VERIFIED"
    assert res["intervention_comparison"]["status"] == "NOT_VERIFIED"
    assert res["dataset_quality"]["status"] == "NOT_VERIFIED"
    assert len(res["written_reports"]) == 5


def test_02_invalid_telemetry_nan_inf_and_missing_samples() -> None:
    df = _make_raw_df("exp_1")
    df.loc[1, "latency_p50_ms"] = np.nan
    df.loc[2, "mem_mb"] = np.inf
    df.loc[3, "missing_samples"] = 1
    ok, reasons = validate_raw_telemetry_dataframe(df, expected_experiment_id="exp_1")
    assert ok is False
    assert "nan_or_non_numeric_latency_p50_ms" in reasons
    assert "inf_values_mem_mb" in reasons
    assert "nonzero_missing_samples" in reasons


def test_03_incomplete_matched_pairs_rejected() -> None:
    outcomes_df = pd.DataFrame(
        [
            _make_outcome("exp_1_t", "pair_1", "treatment", "replica_scaling", pre_p50=50.0, post_p50=30.0),
            # Missing control for pair_1
            _make_outcome("exp_2_t", "pair_2", "treatment", "cpu_limit_adjustment", pre_p50=50.0, post_p50=30.0),
            _make_outcome("exp_2_c", "pair_2", "control", "no_action_control", pre_p50=50.0, post_p50=48.0, validity="invalid_oom_event"),
        ]
    )
    did_res = compute_validated_paired_did(outcomes_df)
    assert did_res["paired_df"].empty
    assert len(did_res["rejected_pairs"]) == 2
    assert did_res["status"] == "FAIL"


def test_04_duplicate_and_non_monotonic_timestamps_rejected() -> None:
    df = _make_raw_df("exp_dup")
    df.loc[2, "timestamp"] = df.loc[1, "timestamp"]
    ok, reasons = validate_raw_telemetry_dataframe(df, expected_experiment_id="exp_dup")
    assert ok is False
    assert "duplicate_timestamps" in reasons

    df_mono = _make_raw_df("exp_mono")
    df_mono.loc[2, "timestamp"], df_mono.loc[1, "timestamp"] = df_mono.loc[1, "timestamp"], df_mono.loc[2, "timestamp"]
    ok2, reasons2 = validate_raw_telemetry_dataframe(df_mono, expected_experiment_id="exp_mono")
    assert ok2 is False
    assert "non_monotonic_timestamps" in reasons2


def test_05_treatment_control_label_mismatch_rejected(tmp_path: Path) -> None:
    root = tmp_path / "pilot_bad_labels"
    raw_dir = root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    t_path = raw_dir / "exp_t.csv"
    _make_raw_df("exp_t").to_csv(t_path, index=False)

    outcomes_df = pd.DataFrame(
        [
            # Control wrongly labeled as replica_scaling
            _make_outcome("exp_t", "pair_bad", "control", "replica_scaling", pre_p50=50.0, post_p50=48.0, raw_path=str(t_path)),
        ]
    )
    artifacts = {
        "dataset_present": True,
        "manifest": {"units": dict(METRIC_UNITS)},
        "outcomes_df": outcomes_df,
        "metadata_df": outcomes_df,
        "paired_df": pd.DataFrame(),
        "raw_dfs": {"exp_t": _make_raw_df("exp_t")},
    }
    raw_val = validate_stage10_raw_telemetry(artifacts)
    assert raw_val["status"] == "FAIL"
    assert any("control_must_have_no_action_control" in r for r in raw_val["experiment_results"][0]["reasons"])


def test_06_incorrect_units_and_quantile_inversion_rejected() -> None:
    df = _make_raw_df("exp_units")
    df.loc[0, "latency_p90_ms"] = 5.0  # < latency_p50_ms (20.0)
    ok, reasons = validate_raw_telemetry_dataframe(df, expected_experiment_id="exp_units")
    assert ok is False
    assert "unit_or_quantile_inversion_p90_lt_p50" in reasons

    bad_units = dict(METRIC_UNITS)
    bad_units["p50_ms"] = "seconds"
    artifacts = {
        "dataset_present": True,
        "manifest": {"units": bad_units},
        "outcomes_df": pd.DataFrame([_make_outcome("exp_units", "p1", "control", "no_action_control", pre_p50=20.0, post_p50=20.0)]),
        "metadata_df": pd.DataFrame([_make_outcome("exp_units", "p1", "control", "no_action_control", pre_p50=20.0, post_p50=20.0)]),
        "paired_df": pd.DataFrame(),
        "raw_dfs": {"exp_units": _make_raw_df("exp_units")},
    }
    raw_val = validate_stage10_raw_telemetry(artifacts)
    assert raw_val["units_status"] == "FAIL"
    assert raw_val["status"] == "FAIL"


def test_07_paired_did_calculation_exact(tmp_path: Path) -> None:
    root = tmp_path / "pilot_did"
    _build_synthetic_pilot_dataset(root)
    artifacts = load_stage9c_artifacts(root)
    did_res = compute_validated_paired_did(artifacts["outcomes_df"], raw_dfs=artifacts["raw_dfs"])
    pdf = did_res["paired_df"]
    assert len(pdf) == 8
    rep1 = pdf[pdf["pair_id"] == "pair_rep_01"].iloc[0]
    assert math.isclose(rep1["did_p50_ms"], -18.0, abs_tol=1e-6)
    # db_response_ms: treat delta (9-12=-3) - ctrl delta (11-12=-1) = -2.0
    assert math.isclose(rep1["did_db_response_ms"], -2.0, abs_tol=1e-6)


def test_08_combined_effect_strictly_separated(tmp_path: Path) -> None:
    root = tmp_path / "pilot_comb"
    _build_synthetic_pilot_dataset(root)
    res = run_stage10_validation(root, report_dir=tmp_path / "reports", write_reports=False)
    rows = res["intervention_comparison"]["rows"]
    by_iv = {r["intervention_type"]: r for r in rows}
    assert by_iv["replica_scaling"]["effect_scope"] == "single_intervention"
    assert by_iv["cpu_limit_adjustment"]["effect_scope"] == "single_intervention"
    assert by_iv["memory_limit_adjustment"]["effect_scope"] == "single_intervention"
    assert by_iv["combined_cpu_replica"]["effect_scope"] == "combined_intervention"
    assert math.isclose(by_iv["combined_cpu_replica"]["mean_did_p50_ms"], -32.0, abs_tol=1e-6)
    assert math.isclose(by_iv["replica_scaling"]["mean_did_p50_ms"], -17.0, abs_tol=1e-6)


def test_09_confidence_interval_and_exploratory_caveat(tmp_path: Path) -> None:
    root = tmp_path / "pilot_ci"
    _build_synthetic_pilot_dataset(root)
    artifacts = load_stage9c_artifacts(root)
    did_res = compute_validated_paired_did(artifacts["outcomes_df"], raw_dfs=artifacts["raw_dfs"])
    stats_res = evaluate_paired_statistics(did_res["paired_df"])
    rep_p50 = stats_res["categories"]["replica_scaling"]["metrics"]["p50_ms"]
    # values = [-18.0, -16.0] -> mean=-17.0, std=sqrt(2), se=1.0, t_crit(df=1)=12.7062047364
    assert math.isclose(rep_p50["mean"], -17.0, abs_tol=1e-6)
    assert math.isclose(rep_p50["std"], math.sqrt(2.0), abs_tol=1e-4)
    lo, hi = rep_p50["ci_95"]
    assert math.isclose(lo, -17.0 - 12.7062, abs_tol=1e-3)
    assert math.isclose(hi, -17.0 + 12.7062, abs_tol=1e-3)
    assert rep_p50["consistent_direction"] is True
    assert "exploratory" in stats_res["exploratory_caveat"].lower()


def test_10_exploratory_dataset_training_rejection_preserved(tmp_path: Path) -> None:
    root = tmp_path / "pilot_train_reject"
    _build_synthetic_pilot_dataset(root)
    res = run_stage10_validation(root, report_dir=tmp_path / "reports", write_reports=True)
    qual = res["dataset_quality"]
    assert qual["evidence_status"] == "exploratory_pilot"
    assert qual["training_eligible"] is False
    assert qual["training_gate_ok"] is False
    assert "training_rejected" in qual["training_gate_reason"]

    ok, reason = validate_dataset_for_training(root)
    assert ok is False
    assert "training_rejected" in reason


def test_11_unified_sampling_gap_rule_rejects_gt_8s_in_stage9c_and_stage10() -> None:
    """Reproduce the 8.87-10.15s > 8.0s sampling gap discrepancy and verify unified rejection."""
    from validation.stage9c_runner import validate_raw_telemetry

    df = _make_raw_df("exp_gap", n_steps=3)
    # Introduce a 9.5s gap in post_intervention (rows 3..5) while keeping step_idx contiguous
    base_ts = pd.Timestamp("2026-12-04T00:00:00Z")
    ts_list = [
        (base_ts + pd.Timedelta(seconds=0)).isoformat().replace("+00:00", "Z"),
        (base_ts + pd.Timedelta(seconds=3)).isoformat().replace("+00:00", "Z"),
        (base_ts + pd.Timedelta(seconds=6)).isoformat().replace("+00:00", "Z"),
        (base_ts + pd.Timedelta(seconds=10)).isoformat().replace("+00:00", "Z"),
        (base_ts + pd.Timedelta(seconds=19.5)).isoformat().replace("+00:00", "Z"),
        (base_ts + pd.Timedelta(seconds=29.0)).isoformat().replace("+00:00", "Z"),
    ]
    df["timestamp"] = ts_list

    s9c_ok, s9c_reasons = validate_raw_telemetry(df, expected_step_interval_s=3.0)
    s10_ok, s10_reasons = validate_raw_telemetry_dataframe(df, expected_experiment_id="exp_gap", expected_step_interval_s=3.0)
    assert s9c_ok is False
    assert s10_ok is False
    assert "sampling_time_gap_post_intervention" in s9c_reasons
    assert "sampling_time_gap_post_intervention" in s10_reasons


def test_12_paired_did_rejects_pair_with_raw_sampling_gap() -> None:
    """Verify invalid raw telemetry cannot silently enter accepted paired_df even if manifest says valid."""
    t_df = _make_raw_df("exp_t_gap", n_steps=3)
    base_ts = pd.Timestamp("2026-12-04T00:00:00Z")
    t_df["timestamp"] = [
        (base_ts + pd.Timedelta(seconds=s)).isoformat().replace("+00:00", "Z")
        for s in (0, 3, 6, 10, 19.5, 29.0)
    ]
    c_df = _make_raw_df("exp_c_ok", n_steps=3)

    outcomes_df = pd.DataFrame(
        [
            _make_outcome("exp_t_gap", "pair_gap", "treatment", "replica_scaling", pre_p50=50.0, post_p50=35.0),
            _make_outcome("exp_c_ok", "pair_gap", "control", "no_action_control", pre_p50=50.0, post_p50=48.0),
        ]
    )
    did_res = compute_validated_paired_did(outcomes_df, raw_dfs={"exp_t_gap": t_df, "exp_c_ok": c_df})
    assert did_res["paired_df"].empty
    assert len(did_res["rejected_pairs"]) == 1
    assert "raw_telemetry_validation_failed" in did_res["rejected_pairs"][0]["reason"]
