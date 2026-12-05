"""Automated Stage 9C validation tests covering all 14 Part G categories (offline/mocked)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from validation import stage9_runner, stage9c_runner
from validation.stage9c_runner import (
    DEFAULT_STAGE9B_REPORT,
    MODEL_INPUT_FEATURES,
    OUTCOME_TARGETS,
    ExperimentSpec,
    Stage9BReadinessError,
    apply_stage9c_intervention,
    build_randomized_experiment_plan,
    build_stage9c_dataset,
    check_host_memory_safety,
    check_stage9b_readiness_gate,
    compute_paired_effects,
    inspect_oom_and_restarts,
    run_stage9c_campaign,
    split_stage9c_dataset,
    validate_experiment_config,
    validate_raw_telemetry,
)


def _sample_specs() -> list[ExperimentSpec]:
    return [
        ExperimentSpec("scen_rep_1", "pair_01", "replica_scaling", 4, 0.5, 256, {"target_replicas": 2}),
        ExperimentSpec("scen_cpu_1", "pair_02", "cpu_limit_adjustment", 4, 0.25, 256, {"target_cpus": 0.75}),
        ExperimentSpec("scen_mem_1", "pair_03", "memory_limit_adjustment", 4, 0.5, 96, {"target_mem_mb": 256, "alloc_mb": 6}, "?alloc_mb=6"),
        ExperimentSpec("scen_comb_1", "pair_04", "combined_cpu_replica", 4, 0.25, 256, {"target_replicas": 2, "target_cpus": 0.5}),
    ]


# --- 1. Readiness and execution gating ---
def test_stage9c_blocks_historical_continuous_nogo_report(tmp_path: Path) -> None:
    hist_report = stage9c_runner.PROJECT_ROOT / "reports" / "stage9_intervention" / "stage9b_continuous_workload_validation.md"
    ready, reason = check_stage9b_readiness_gate(hist_report)
    assert ready is False
    assert reason == "stage9b_status_is_NO_GO"
    with pytest.raises(Stage9BReadinessError):
        run_stage9c_campaign(_sample_specs(), output_root=tmp_path, stage9b_report=hist_report)


def test_stage9c_accepts_verified_stage9b_final_go_report() -> None:
    assert DEFAULT_STAGE9B_REPORT.name == "stage9b_warmup_validation.md"
    ready, reason = check_stage9b_readiness_gate(DEFAULT_STAGE9B_REPORT)
    assert ready is True
    assert reason == "stage9b_GO_verified"


def test_stage9c_gate_is_cwd_independent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    ready, reason = check_stage9b_readiness_gate()
    assert ready is True
    assert reason == "stage9b_GO_verified"


def test_stage9c_blocks_missing_incomplete_and_ambiguous_decisions(tmp_path: Path) -> None:
    missing = tmp_path / "missing.md"
    ready, reason = check_stage9b_readiness_gate(missing)
    assert ready is False and "missing_stage9b_report" in reason

    incomplete = tmp_path / "incomplete.md"
    incomplete.write_text("# Report\nDecision: GO\n", encoding="utf-8")
    ready2, reason2 = check_stage9b_readiness_gate(incomplete)
    assert ready2 is False and "incomplete_stage9b_report" in reason2

    # Casual "GO" in prose without an explicit Decision line must be rejected
    casual_go = tmp_path / "casual_go.md"
    casual_go.write_text(
        "ContinuousWorkloadGenerator\nPrometheus\nWarm-Up\nAutomated\nDecision summary: we are ready to GO.\n",
        encoding="utf-8",
    )
    ready3, reason3 = check_stage9b_readiness_gate(casual_go)
    assert ready3 is False and reason3 in {"stage9b_missing_explicit_final_decision", "stage9b_malformed_final_decision"}

    # Ambiguous Decision line containing both GO and NO-GO must be rejected
    ambiguous = tmp_path / "ambiguous.md"
    ambiguous.write_text(
        "ContinuousWorkloadGenerator\nPrometheus\nWarm-Up\nAutomated\nFinal Decision: GO or NO-GO\n",
        encoding="utf-8",
    )
    ready4, reason4 = check_stage9b_readiness_gate(ambiguous)
    assert ready4 is False and reason4 == "stage9b_ambiguous_final_decision"

    # Malformed Decision line without GO/NO-GO must be rejected
    malformed = tmp_path / "malformed.md"
    malformed.write_text(
        "ContinuousWorkloadGenerator\nPrometheus\nWarm-Up\nAutomated\nFinal Decision: PENDING\n",
        encoding="utf-8",
    )
    ready5, reason5 = check_stage9b_readiness_gate(malformed)
    assert ready5 is False and reason5 == "stage9b_malformed_final_decision"


def test_stage9c_permits_explicit_verified_go(tmp_path: Path) -> None:
    go_rep = tmp_path / "stage9b_go.md"
    go_rep.write_text(
        "ContinuousWorkloadGenerator\nPrometheus\nWarm-Up\nAutomated Tests\nDecision: GO\n",
        encoding="utf-8",
    )
    ready, reason = check_stage9b_readiness_gate(go_rep)
    assert ready is True and reason == "stage9b_GO_verified"


# --- 2. Experiment configuration ---
@pytest.mark.parametrize(
    ("iv_type", "conc", "icpu", "imem", "params", "expected_ok"),
    [
        ("replica_scaling", 4, 0.5, 256, {"target_replicas": 2}, True),
        ("replica_scaling", 4, 0.5, 256, {"target_replicas": 0}, False),
        ("cpu_limit_adjustment", 4, 0.25, 256, {"target_cpus": 0.75}, True),
        ("cpu_limit_adjustment", 4, 0.25, 256, {"target_cpus": 10.0}, False),
        ("memory_limit_adjustment", 4, 0.5, 96, {"target_mem_mb": 256, "alloc_mb": 6}, True),
        ("memory_limit_adjustment", 4, 0.5, 96, {"target_mem_mb": 16}, False),
        ("combined_cpu_replica", 4, 0.25, 256, {"target_replicas": 0, "target_cpus": 0.5}, False),
        ("replica_scaling", 4, 0.5, 256, {}, False),
        ("traffic_shifting", 4, 0.5, 256, {"weight": 0.5}, False),
        ("cpu_limit_adjustment", 0, 0.5, 256, {"target_cpus": 0.75}, False),
    ],
)
def test_experiment_configuration_validation(iv_type, conc, icpu, imem, params, expected_ok) -> None:
    ok, _ = validate_experiment_config(
        intervention_type=iv_type, concurrency=conc, init_cpus=icpu, init_mem_mb=imem, params=params
    )
    assert ok is expected_ok


# --- 3. Randomization & 13. Reproducibility ---
def test_randomization_and_seed_reproducibility() -> None:
    specs = _sample_specs()
    p1 = build_randomized_experiment_plan(specs, seed=1234)
    p2 = build_randomized_experiment_plan(specs, seed=1234)
    assert p1 == p2

    rows = p1["assignments"]
    exp_ids = [r["experiment_id"] for r in rows]
    assert len(exp_ids) == len(set(exp_ids)) == 8

    # Both treatment and control occur and share identical workload config per pair
    arms_by_pair: dict[str, list[dict]] = {}
    for r in rows:
        arms_by_pair.setdefault(r["pair_id"], []).append(r)
    for pid, pair_rows in arms_by_pair.items():
        assert {r["treatment_assignment"] for r in pair_rows} == {"treatment", "control"}
        assert pair_rows[0]["concurrency"] == pair_rows[1]["concurrency"]
        assert pair_rows[0]["query"] == pair_rows[1]["query"]


# --- 4. Continuous workload & cleanup on exception ---
def test_continuous_workload_cleanup_on_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_urlopen(url: str, timeout: float = 4.0):
        raise RuntimeError("boom")

    monkeypatch.setattr(stage9_runner.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(ValueError):
        with stage9_runner.ContinuousWorkloadGenerator(concurrency=2) as wg:
            assert wg.is_running() is True
            raise ValueError("abort experiment")
    assert wg.is_running() is False


# --- 5. Telemetry validation (duplicate timestamps & missing) ---
def test_raw_telemetry_rejects_duplicates_and_nans() -> None:
    df_dup = pd.DataFrame(
        {
            "timestamp": ["2026-12-03T16:00:00+00:00", "2026-12-03T16:00:00+00:00"],
            "phase": ["pre_intervention", "post_intervention"],
            "cpu_quota_util_pct": [50.0, 55.0],
            "total_cpu_pct": [25.0, 27.5],
            "mem_mb": [20.0, 21.0],
            "latency_p50_ms": [100.0, 95.0],
            "latency_p90_ms": [150.0, 140.0],
            "request_rate_rps": [10.0, 11.0],
        }
    )
    ok, reasons = validate_raw_telemetry(df_dup)
    assert ok is False and "duplicate_timestamps" in reasons

    df_nan = df_dup.copy()
    df_nan["timestamp"] = ["2026-12-03T16:00:00+00:00", "2026-12-03T16:00:01+00:00"]
    df_nan.loc[1, "latency_p50_ms"] = np.nan
    ok2, reasons2 = validate_raw_telemetry(df_nan)
    assert ok2 is False and "invalid_or_missing_latency_p50_ms" in reasons2


# --- 7. Intervention execution & 14. Failure handling ---
def test_intervention_failure_and_mismatch_detection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stage9c_runner, "_get_worker_container_ids", lambda: ["c1", "c2"])
    monkeypatch.setattr(
        stage9c_runner.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=1, stdout="", stderr="daemon error"),
    )
    monkeypatch.setattr(
        stage9c_runner,
        "_collect_docker_stats",
        lambda cids: {"cpu_limit": 0.5, "mem_limit_mb": 256.0, "limit_mismatch": True},
    )
    ok, msg, _ = apply_stage9c_intervention(
        "replica_scaling", {"target_replicas": 2, "target_cpus": 0.25}, init_cpus=0.25, init_mem_mb=128
    )
    assert ok is False and "mismatch=True" in msg


# --- 9. Memory and system safety ---
def test_oom_and_host_memory_safety(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        stage9c_runner.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(stdout="true|2\nfalse|0\n", returncode=0),
    )
    ooms, restarts = inspect_oom_and_restarts(["c1", "c2"])
    assert ooms == 1 and restarts == 2

    ok_host, avail = check_host_memory_safety(min_available_mb=10.0)
    assert ok_host is True and (avail == -1.0 or avail >= 10.0)


# --- 10. Treatment-effect (DiD) calculations ---
def test_paired_did_calculation_and_invalid_exclusion() -> None:
    outcomes = pd.DataFrame(
        [
            {
                "experiment_id": "e1_t", "scenario_id": "s1", "pair_id": "p1",
                "treatment_assignment": "treatment", "intervention_type": "cpu_limit_adjustment",
                "workload_concurrency": 4, "experiment_validity": "valid",
                "pre_p50_ms": 400.0, "post_p50_ms": 200.0,
                "pre_p90_ms": 600.0, "post_p90_ms": 300.0,
                "pre_rps": 10.0, "post_rps": 16.0,
                "pre_error_pct": 2.0, "post_error_pct": 0.0,
                "pre_cpu_quota_util_pct": 95.0, "post_cpu_quota_util_pct": 50.0,
                "pre_mem_mb": 20.0, "post_mem_mb": 20.0,
            },
            {
                "experiment_id": "e1_c", "scenario_id": "s1", "pair_id": "p1",
                "treatment_assignment": "control", "intervention_type": "no_action_control",
                "workload_concurrency": 4, "experiment_validity": "valid",
                "pre_p50_ms": 390.0, "post_p50_ms": 410.0,
                "pre_p90_ms": 590.0, "post_p90_ms": 610.0,
                "pre_rps": 10.0, "post_rps": 9.5,
                "pre_error_pct": 2.0, "post_error_pct": 2.0,
                "pre_cpu_quota_util_pct": 95.0, "post_cpu_quota_util_pct": 96.0,
                "pre_mem_mb": 20.0, "post_mem_mb": 20.0,
            },
            {
                "experiment_id": "e2_t", "scenario_id": "s2", "pair_id": "p2",
                "treatment_assignment": "treatment", "intervention_type": "replica_scaling",
                "workload_concurrency": 4, "experiment_validity": "invalid_warmup_timeout",
                "pre_p50_ms": 100.0, "post_p50_ms": 100.0,
                "pre_p90_ms": 100.0, "post_p90_ms": 100.0,
                "pre_rps": 10.0, "post_rps": 10.0,
                "pre_error_pct": 0.0, "post_error_pct": 0.0,
                "pre_cpu_quota_util_pct": 50.0, "post_cpu_quota_util_pct": 50.0,
                "pre_mem_mb": 20.0, "post_mem_mb": 20.0,
            },
        ]
    )
    did = compute_paired_effects(outcomes)
    assert len(did) == 1
    assert did.iloc[0]["did_p50_ms"] == pytest.approx(-220.0)
    assert did.iloc[0]["did_rps"] == pytest.approx(6.5)
    assert did.iloc[0]["did_error_pct"] == pytest.approx(-2.0)


# --- 11. Dataset integrity & 12. Leakage / split validation ---
def test_dataset_manifest_hashes_and_leakage_free_splits(tmp_path: Path) -> None:
    rows = []
    for i in range(1, 6):
        for arm in ("treatment", "control"):
            rows.append(
                {
                    "experiment_id": f"e{i}_{arm}", "scenario_id": f"scen_{i}", "pair_id": f"pair_{i}",
                    "treatment_assignment": arm,
                    "intervention_type": "cpu_limit_adjustment" if arm == "treatment" else "no_action_control",
                    "workload_concurrency": 4, "experiment_validity": "valid",
                    "pre_p50_ms": 300.0, "post_p50_ms": 200.0 if arm == "treatment" else 305.0,
                    "pre_p90_ms": 400.0, "post_p90_ms": 260.0 if arm == "treatment" else 405.0,
                    "pre_rps": 10.0, "post_rps": 14.0 if arm == "treatment" else 9.8,
                    "pre_error_pct": 0.0, "post_error_pct": 0.0,
                    "pre_cpu_quota_util_pct": 90.0, "post_cpu_quota_util_pct": 55.0 if arm == "treatment" else 91.0,
                    "pre_mem_mb": 20.0, "post_mem_mb": 20.0,
                }
            )
    manifest = build_stage9c_dataset(rows, output_root=tmp_path)
    assert manifest["valid_experiments"] == 10
    assert manifest["paired_effects_count"] == 5
    assert len(manifest["file_hashes_sha256"]) == 4
    assert set(MODEL_INPUT_FEATURES).isdisjoint(set(OUTCOME_TARGETS))

    out_df = pd.read_parquet(tmp_path / "processed" / "intervention_outcomes.parquet")
    split_df = split_stage9c_dataset(out_df, seed=42)
    # Matched pairs must stay in the exact same split
    for _, grp in split_df.groupby("pair_id"):
        assert grp["split"].nunique() == 1


# --- 15. Pre-Pilot Safety Fixes (Offline Regression Tests) ---
def test_reset_testbed_command_failure_and_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess as sp

    monkeypatch.setattr(stage9_runner, "_get_worker_container_ids", lambda **kw: ["c1"])
    monkeypatch.setattr(
        stage9_runner.subprocess, "run",
        lambda *a, **kw: SimpleNamespace(returncode=1, stdout="", stderr="compose err"),
    )
    ok, msg = stage9_runner.reset_testbed(timeout_s=5.0)
    assert ok is False and "reset_compose_failed" in msg

    def raise_to(*a, **kw):
        raise sp.TimeoutExpired(cmd="docker", timeout=5.0)

    monkeypatch.setattr(stage9_runner.subprocess, "run", raise_to)
    ok_to, msg_to = stage9_runner.reset_testbed(timeout_s=5.0)
    assert ok_to is False and msg_to == "reset_timeout"


def test_reset_testbed_post_reset_verification_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stage9_runner, "_get_worker_container_ids", lambda **kw: ["c1"])
    monkeypatch.setattr(
        stage9_runner.subprocess, "run",
        lambda *a, **kw: SimpleNamespace(returncode=0, stdout="", stderr=""),
    )
    monkeypatch.setattr(stage9_runner, "time", SimpleNamespace(sleep=lambda s: None, perf_counter=lambda: 0.0))
    monkeypatch.setattr(
        stage9_runner, "_collect_docker_stats",
        lambda cids: {"cpu_limit": 0.25, "mem_limit_mb": 256.0, "limit_mismatch": False},
    )
    ok, msg = stage9_runner.reset_testbed(timeout_s=5.0)
    assert ok is False and "reset_limit_verification_failed" in msg


def test_check_containers_healthy_detects_unhealthy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        stage9_runner.subprocess, "run",
        lambda *a, **kw: SimpleNamespace(returncode=0, stdout="c1_full|true|unhealthy\n", stderr=""),
    )
    ok, msg = stage9_runner.check_containers_healthy(["c1"])
    assert ok is False and "container_unhealthy" in msg


def test_apply_intervention_docker_timeout_handled(monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess as sp

    def raise_to(*a, **kw):
        raise sp.TimeoutExpired(cmd="docker", timeout=5.0)

    monkeypatch.setattr(stage9c_runner.subprocess, "run", raise_to)
    ok, msg, _ = apply_stage9c_intervention(
        "replica_scaling", {"target_replicas": 2}, init_cpus=0.5, init_mem_mb=256, timeout_s=5.0
    )
    assert ok is False and msg == "intervention_timeout"


def test_host_memory_safety_fails_closed_on_exception_and_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    import psutil

    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=2048 * 1024 * 1024))
    ok, avail = check_host_memory_safety(min_available_mb=1024.0)
    assert ok is True and avail >= 2048.0

    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=512 * 1024 * 1024))
    ok_low, _ = check_host_memory_safety(min_available_mb=1024.0)
    assert ok_low is False

    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=float("nan")))
    ok_nan, avail_nan = check_host_memory_safety(min_available_mb=1024.0)
    assert ok_nan is False and avail_nan == -1.0

    def boom():
        raise RuntimeError("psutil broken")

    monkeypatch.setattr(psutil, "virtual_memory", boom)
    ok_exc, avail_exc = check_host_memory_safety(min_available_mb=1024.0)
    assert ok_exc is False and avail_exc == -1.0


def test_campaign_stops_on_reset_or_rollback_failure_and_inspects_before_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    specs = _sample_specs()[:2]  # 4 planned experiments

    # Case A: pre-experiment reset fails -> campaign stops immediately after 1st item
    monkeypatch.setattr(stage9c_runner, "check_host_memory_safety", lambda: (True, 4096.0))
    monkeypatch.setattr(stage9c_runner, "reset_testbed", lambda **kw: (False, "reset_compose_failed:boom"))
    manifest_a = run_stage9c_campaign(specs, output_root=tmp_path / "case_a")
    assert manifest_a["total_experiments"] == 1
    meta_a = pd.read_parquet(tmp_path / "case_a" / "processed" / "intervention_metadata.parquet")
    assert meta_a.iloc[0]["experiment_validity"] == "invalid_reset_failed"

    # Case B: failed intervention skips post_intervention, inspects OOM before reset, and rollback failure stops campaign
    events: list[str] = []
    reset_calls = 0

    def fake_reset(**kw):
        nonlocal reset_calls
        reset_calls += 1
        events.append(f"reset_{reset_calls}")
        return (True, "reset_verified") if reset_calls == 1 else (False, "rollback_failed")

    def fake_oom(cids, timeout_s=30.0):
        events.append(f"oom:{','.join(cids)}")
        return 0, 0

    class _FakeWG:
        def __init__(self, **kw):
            self.think_time_s = kw.get("think_time_s")
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return None
        def drain_window(self, s, e):
            return {}

    monkeypatch.setattr(stage9c_runner, "reset_testbed", fake_reset)
    monkeypatch.setattr(stage9c_runner, "_get_worker_container_ids", lambda: ["c1", "c2"])
    monkeypatch.setattr(stage9c_runner.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0, stdout="", stderr=""))
    monkeypatch.setattr(stage9c_runner, "check_containers_healthy", lambda cids, timeout_s=30.0: (True, "all_healthy"))
    monkeypatch.setattr(stage9c_runner, "_collect_docker_stats", lambda cids: {"cpu_limit": 0.5, "mem_limit_mb": 256.0, "limit_mismatch": False})
    monkeypatch.setattr(stage9c_runner, "inspect_oom_and_restarts", fake_oom)
    monkeypatch.setattr(stage9c_runner, "ContinuousWorkloadGenerator", _FakeWG)

    pre_stub = pd.DataFrame({
        "latency_p50_ms": [35.0], "latency_p90_ms": [42.0], "request_rate_rps": [11.5],
        "error_rate_pct": [0.0], "cpu_quota_util_interval_pct": [46.0], "total_cpu_pct": [23.0], "mem_mb": [20.0],
    })
    monkeypatch.setattr(stage9c_runner, "run_warmup_stability_gate", lambda **kw: (True, pre_stub, {}))
    monkeypatch.setattr(stage9c_runner, "apply_stage9c_intervention", lambda *a, **kw: (False, "scale_failed", {}))
    post_called = False
    def fail_if_post(**kw):
        nonlocal post_called
        post_called = True
        return pre_stub
    monkeypatch.setattr(stage9c_runner, "collect_telemetry_window", fail_if_post)

    manifest_b = run_stage9c_campaign(specs, output_root=tmp_path / "case_b")
    assert post_called is False
    assert manifest_b["total_experiments"] == 1
    assert events.index("oom:c1,c2") < events.index("reset_2")
    meta_b = pd.read_parquet(tmp_path / "case_b" / "processed" / "intervention_metadata.parquet")
    assert meta_b.iloc[0]["experiment_validity"] == "invalid_rollback_failed"


def test_campaign_forwards_stage9b_pacing_and_interval_cpu_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    specs = [_sample_specs()[1]]
    captured: dict[str, object] = {}

    class _CapWG:
        def __init__(self, **kw):
            captured["think_time_s"] = kw.get("think_time_s")
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return None
        def drain_window(self, s, e):
            return {}

    pre_df = pd.DataFrame({
        "timestamp": ["2026-12-03T18:00:00.000000+00:00"], "phase": ["pre_intervention"],
        "cpu_quota_util_pct": [45.0], "cpu_quota_util_interval_pct": [46.0],
        "total_cpu_pct": [23.0], "mem_mb": [20.0],
        "latency_p50_ms": [35.0], "latency_p90_ms": [42.0], "request_rate_rps": [11.5], "error_rate_pct": [0.0],
    })
    post_df = pre_df.assign(timestamp="2026-12-03T18:00:05+00:00", phase="post_intervention")

    def fake_warmup(**kw):
        captured["wu_step_interval_s"] = kw.get("step_interval_s")
        captured["wu_cpu_col"] = kw.get("cpu_col")
        captured["wu_think_time_s"] = kw.get("think_time_s")
        return True, pre_df, {}

    def fake_collect(**kw):
        captured["post_step_interval_s"] = kw.get("step_interval_s")
        return post_df

    monkeypatch.setattr(stage9c_runner, "check_host_memory_safety", lambda: (True, 4096.0))
    monkeypatch.setattr(stage9c_runner, "reset_testbed", lambda **kw: (True, "reset_verified"))
    monkeypatch.setattr(stage9c_runner, "_get_worker_container_ids", lambda: ["c1"])
    monkeypatch.setattr(stage9c_runner.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0, stdout="", stderr=""))
    monkeypatch.setattr(stage9c_runner, "check_containers_healthy", lambda cids, timeout_s=30.0: (True, "all_healthy"))
    monkeypatch.setattr(stage9c_runner, "_collect_docker_stats", lambda cids: {"cpu_limit": 0.5, "mem_limit_mb": 256.0, "limit_mismatch": False})
    monkeypatch.setattr(stage9c_runner, "inspect_oom_and_restarts", lambda cids, timeout_s=30.0: (0, 0))
    monkeypatch.setattr(stage9c_runner, "ContinuousWorkloadGenerator", _CapWG)
    monkeypatch.setattr(stage9c_runner, "run_warmup_stability_gate", fake_warmup)
    monkeypatch.setattr(stage9c_runner, "apply_stage9c_intervention", lambda *a, **kw: (True, "ok", {}))
    monkeypatch.setattr(stage9c_runner, "collect_telemetry_window", fake_collect)

    manifest = run_stage9c_campaign(specs, output_root=tmp_path / "fwd")
    assert manifest["valid_experiments"] == 2
    assert captured["think_time_s"] == stage9c_runner.VALIDATED_STAGE9B_THINK_TIME_S == 0.04
    assert captured["wu_think_time_s"] == 0.04
    assert captured["wu_step_interval_s"] == 3.0
    assert captured["wu_cpu_col"] == "cpu_quota_util_interval_pct"
    assert captured["post_step_interval_s"] == 3.0


def test_collect_docker_stats_handles_stats_and_inspect_timeouts(monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess as sp

    def timeout_on_stats(cmd, **kw):
        if cmd[1] == "stats":
            raise sp.TimeoutExpired(cmd=cmd, timeout=5.0)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(stage9_runner.subprocess, "run", timeout_on_stats)
    res1 = stage9_runner._collect_docker_stats(["c1"], timeout_s=5.0)
    assert res1["stats_error"] == "docker_stats_timeout"
    assert np.isnan(res1["cpu_pct"]) and np.isnan(res1["mem_mb"])

    def timeout_on_inspect(cmd, **kw):
        if cmd[1] == "stats":
            return SimpleNamespace(returncode=0, stdout="10.0%|20MiB / 256MiB\n", stderr="")
        raise sp.TimeoutExpired(cmd=cmd, timeout=5.0)

    monkeypatch.setattr(stage9_runner.subprocess, "run", timeout_on_inspect)
    res2 = stage9_runner._collect_docker_stats(["c1"], timeout_s=5.0)
    assert res2["stats_error"] == "docker_inspect_timeout"
    assert np.isnan(res2["cpu_limit"]) and np.isnan(res2["cpu_quota_util_pct"])


def test_telemetry_timeout_invalidates_campaign_and_triggers_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess as sp

    specs = [_sample_specs()[1]]
    reset_calls = 0

    def fake_reset(**kw):
        nonlocal reset_calls
        reset_calls += 1
        return (True, "reset_verified")

    class _FakeWG:
        def __init__(self, **kw):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return None
        def drain_window(self, s, e):
            return {
                "p50_ms": 35.0, "p90_ms": 42.0, "rps": 11.5, "burst_elapsed_s": 3.0,
                "successful_requests": 34.0, "total_requests": 34.0, "error_rate_pct": 0.0,
                "db_ms": 10.0, "worker_proc_ms": 35.0,
            }

    # Pre-window succeeds, post-window hits docker stats timeout -> NaN telemetry + docker_stats_timeout
    pre_df = pd.DataFrame({
        "timestamp": ["2026-12-03T18:00:00.000000+00:00"], "phase": ["pre_intervention"],
        "cpu_quota_util_pct": [45.0], "cpu_quota_util_interval_pct": [46.0],
        "total_cpu_pct": [23.0], "mem_mb": [20.0],
        "latency_p50_ms": [35.0], "latency_p90_ms": [42.0], "request_rate_rps": [11.5], "error_rate_pct": [0.0],
    })
    monkeypatch.setattr(stage9c_runner, "check_host_memory_safety", lambda: (True, 4096.0))
    monkeypatch.setattr(stage9c_runner, "reset_testbed", fake_reset)
    monkeypatch.setattr(stage9c_runner, "_get_worker_container_ids", lambda: ["c1"])
    monkeypatch.setattr(stage9c_runner.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0, stdout="", stderr=""))
    monkeypatch.setattr(stage9c_runner, "check_containers_healthy", lambda cids, timeout_s=30.0: (True, "all_healthy"))
    monkeypatch.setattr(stage9c_runner, "inspect_oom_and_restarts", lambda cids, timeout_s=30.0: (0, 0))
    monkeypatch.setattr(stage9c_runner, "ContinuousWorkloadGenerator", _FakeWG)
    monkeypatch.setattr(stage9c_runner, "run_warmup_stability_gate", lambda **kw: (True, pre_df, {}))
    monkeypatch.setattr(stage9c_runner, "apply_stage9c_intervention", lambda *a, **kw: (True, "ok", {}))

    # During post-intervention collect_telemetry_window, _collect_docker_stats times out
    monkeypatch.setattr(
        stage9_runner, "_collect_docker_stats",
        lambda cids, timeout_s=30.0: {
            "cpu_pct": float("nan"), "total_cpu_pct": float("nan"), "cpu_quota_util_pct": float("nan"),
            "mem_mb": float("nan"), "restarts": -1, "cpu_limit": float("nan"), "mem_limit_mb": float("nan"),
            "limit_mismatch": True, "per_replica_limits_json": "[]", "stats_error": "docker_stats_timeout",
        },
    )
    monkeypatch.setattr(stage9_runner, "_get_worker_container_ids", lambda **kw: ["c1"])
    monkeypatch.setattr(stage9_runner, "_read_container_cpu_counters", lambda cid: None)
    monkeypatch.setattr(stage9_runner, "_prom_instant", lambda q: 11.5)
    monkeypatch.setattr(stage9_runner, "time", SimpleNamespace(sleep=lambda s: None, perf_counter=lambda: 1.0))

    manifest = run_stage9c_campaign(specs, output_root=tmp_path / "to_post")
    assert manifest["valid_experiments"] == 0
    assert reset_calls >= 2
    meta = pd.read_parquet(tmp_path / "to_post" / "processed" / "intervention_metadata.parquet")
    assert (meta["experiment_validity"] == "invalid_telemetry").all()
    assert any("docker_stats_timeout" in r for r in meta["invalidation_reason"])


# --- 16. Exploratory Pilot Profile, Combined Scope, Training Eligibility & Overwrite Protection ---
def test_pilot_config_rejects_concurrency_gt_1(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="concurrency=1"):
        stage9c_runner.build_stage9c_pilot_specs(concurrency=2)
    with pytest.raises(ValueError, match="concurrency=1"):
        stage9c_runner.build_stage9c_pilot_plan(concurrency=4)

    bad_specs = [ExperimentSpec("s1", "p1", "replica_scaling", 2, 0.5, 256, {"target_replicas": 2})]
    with pytest.raises(ValueError, match="concurrency=1"):
        run_stage9c_campaign(bad_specs, output_root=tmp_path / "p_bad", pilot_mode=True)


def test_pilot_plan_has_17_runs_all_4_categories_and_matched_controls() -> None:
    plan = stage9c_runner.build_stage9c_pilot_plan(concurrency=1, seed=9001)
    rows = plan["assignments"]
    assert len(rows) == 17
    assert plan["concurrency"] == 1
    assert plan["think_time_s"] == 0.04
    assert plan["step_interval_s"] == 3.0
    assert plan["cpu_col"] == "cpu_quota_util_interval_pct"

    baselines = [r for r in rows if r["treatment_assignment"] == "baseline"]
    assert len(baselines) == 1
    assert baselines[0]["intervention_type"] == "baseline_observation"

    paired = [r for r in rows if r["treatment_assignment"] != "baseline"]
    assert len(paired) == 16
    treats = [r for r in paired if r["treatment_assignment"] == "treatment"]
    ctrls = [r for r in paired if r["treatment_assignment"] == "control"]
    assert len(treats) == 8 and len(ctrls) == 8
    assert {r["intervention_type"] for r in treats} == {
        "replica_scaling",
        "cpu_limit_adjustment",
        "memory_limit_adjustment",
        "combined_cpu_replica",
    }

    by_pair: dict[str, list[dict]] = {}
    for r in paired:
        assert r["concurrency"] == 1
        by_pair.setdefault(r["pair_id"], []).append(r)
    assert len(by_pair) == 8
    for pid, grp in by_pair.items():
        assert {x["treatment_assignment"] for x in grp} == {"treatment", "control"}
        assert grp[0]["concurrency"] == grp[1]["concurrency"] == 1
        assert grp[0]["query"] == grp[1]["query"]
        assert grp[0]["init_cpus"] == grp[1]["init_cpus"]
        assert grp[0]["init_mem_mb"] == grp[1]["init_mem_mb"]


def test_combined_intervention_labeled_separately_and_never_mixed() -> None:
    outcomes = pd.DataFrame(
        [
            {
                "experiment_id": "e_c_t", "scenario_id": "s_c", "pair_id": "p_comb",
                "treatment_assignment": "treatment", "intervention_type": "combined_cpu_replica",
                "workload_concurrency": 1, "experiment_validity": "valid",
                "initial_per_replica_cpus": 0.25, "initial_aggregate_cpus": 0.25,
                "final_per_replica_cpus": 0.50, "final_aggregate_cpus": 1.00,
                "replica_delta": 1, "per_replica_cpu_delta": 0.25, "aggregate_cpu_delta": 0.75,
                "pre_p50_ms": 80.0, "post_p50_ms": 30.0, "pre_p90_ms": 110.0, "post_p90_ms": 42.0,
                "pre_rps": 8.0, "post_rps": 12.0, "pre_error_pct": 0.0, "post_error_pct": 0.0,
                "pre_cpu_quota_util_pct": 85.0, "post_cpu_quota_util_pct": 40.0, "pre_mem_mb": 20.0, "post_mem_mb": 40.0,
            },
            {
                "experiment_id": "e_c_c", "scenario_id": "s_c", "pair_id": "p_comb",
                "treatment_assignment": "control", "intervention_type": "no_action_control",
                "workload_concurrency": 1, "experiment_validity": "valid",
                "initial_per_replica_cpus": 0.25, "initial_aggregate_cpus": 0.25,
                "final_per_replica_cpus": 0.25, "final_aggregate_cpus": 0.25,
                "replica_delta": 0, "per_replica_cpu_delta": 0.0, "aggregate_cpu_delta": 0.0,
                "pre_p50_ms": 80.0, "post_p50_ms": 82.0, "pre_p90_ms": 110.0, "post_p90_ms": 112.0,
                "pre_rps": 8.0, "post_rps": 7.9, "pre_error_pct": 0.0, "post_error_pct": 0.0,
                "pre_cpu_quota_util_pct": 85.0, "post_cpu_quota_util_pct": 86.0, "pre_mem_mb": 20.0, "post_mem_mb": 20.0,
            },
            {
                "experiment_id": "e_r_t", "scenario_id": "s_r", "pair_id": "p_rep",
                "treatment_assignment": "treatment", "intervention_type": "replica_scaling",
                "workload_concurrency": 1, "experiment_validity": "valid",
                "initial_per_replica_cpus": 0.50, "initial_aggregate_cpus": 0.50,
                "final_per_replica_cpus": 0.50, "final_aggregate_cpus": 1.00,
                "replica_delta": 1, "per_replica_cpu_delta": 0.0, "aggregate_cpu_delta": 0.50,
                "pre_p50_ms": 40.0, "post_p50_ms": 35.0, "pre_p90_ms": 50.0, "post_p90_ms": 44.0,
                "pre_rps": 11.0, "post_rps": 12.0, "pre_error_pct": 0.0, "post_error_pct": 0.0,
                "pre_cpu_quota_util_pct": 50.0, "post_cpu_quota_util_pct": 30.0, "pre_mem_mb": 20.0, "post_mem_mb": 40.0,
            },
            {
                "experiment_id": "e_r_c", "scenario_id": "s_r", "pair_id": "p_rep",
                "treatment_assignment": "control", "intervention_type": "no_action_control",
                "workload_concurrency": 1, "experiment_validity": "valid",
                "initial_per_replica_cpus": 0.50, "initial_aggregate_cpus": 0.50,
                "final_per_replica_cpus": 0.50, "final_aggregate_cpus": 0.50,
                "replica_delta": 0, "per_replica_cpu_delta": 0.0, "aggregate_cpu_delta": 0.0,
                "pre_p50_ms": 40.0, "post_p50_ms": 40.0, "pre_p90_ms": 50.0, "post_p90_ms": 50.0,
                "pre_rps": 11.0, "post_rps": 11.0, "pre_error_pct": 0.0, "post_error_pct": 0.0,
                "pre_cpu_quota_util_pct": 50.0, "post_cpu_quota_util_pct": 50.0, "pre_mem_mb": 20.0, "post_mem_mb": 20.0,
            },
        ]
    )
    did = compute_paired_effects(outcomes)
    comb = did[did["intervention_type"] == "combined_cpu_replica"]
    rep = did[did["intervention_type"] == "replica_scaling"]
    assert len(comb) == 1 and len(rep) == 1
    assert comb.iloc[0]["effect_scope"] == "combined_intervention"
    assert comb.iloc[0]["final_aggregate_cpus"] == 1.00
    assert comb.iloc[0]["final_per_replica_cpus"] == 0.50
    assert rep.iloc[0]["effect_scope"] == "single_intervention"


def test_pilot_dataset_marked_training_ineligible_and_rejected_for_training(tmp_path: Path) -> None:
    rows = [
        {
            "experiment_id": "e1_t", "scenario_id": "s1", "pair_id": "p1",
            "treatment_assignment": "treatment", "intervention_type": "replica_scaling",
            "workload_concurrency": 1, "experiment_validity": "valid",
            "pre_p50_ms": 35.0, "post_p50_ms": 30.0, "pre_p90_ms": 42.0, "post_p90_ms": 38.0,
            "pre_rps": 11.5, "post_rps": 12.0, "pre_error_pct": 0.0, "post_error_pct": 0.0,
            "pre_cpu_quota_util_pct": 46.0, "post_cpu_quota_util_pct": 30.0, "pre_mem_mb": 20.0, "post_mem_mb": 38.0,
        },
        {
            "experiment_id": "e1_c", "scenario_id": "s1", "pair_id": "p1",
            "treatment_assignment": "control", "intervention_type": "no_action_control",
            "workload_concurrency": 1, "experiment_validity": "valid",
            "pre_p50_ms": 35.0, "post_p50_ms": 35.0, "pre_p90_ms": 42.0, "post_p90_ms": 42.0,
            "pre_rps": 11.5, "post_rps": 11.5, "pre_error_pct": 0.0, "post_error_pct": 0.0,
            "pre_cpu_quota_util_pct": 46.0, "post_cpu_quota_util_pct": 46.0, "pre_mem_mb": 20.0, "post_mem_mb": 20.0,
        },
    ]
    pilot_root = tmp_path / "stage9c_pilot_v1"
    manifest = build_stage9c_dataset(
        rows,
        output_root=pilot_root,
        evidence_status="exploratory_pilot",
        training_eligible=False,
        training_restriction=stage9c_runner.PILOT_TRAINING_RESTRICTION,
    )
    assert manifest["evidence_status"] == "exploratory_pilot"
    assert manifest["training_eligible"] is False
    ok_train, reason_train = stage9c_runner.validate_dataset_for_training(pilot_root)
    assert ok_train is False and "Insufficient independent intervention evidence" in reason_train


def test_historical_and_existing_outputs_protected_from_overwrite(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="protected historical"):
        stage9c_runner.assert_output_root_safe(Path("data/interventions/stage9"))
    with pytest.raises(ValueError, match="protected historical"):
        stage9c_runner.assert_output_root_safe(Path("data/interventions/stage9b_exploratory_interval_r2"))

    existing_dir = tmp_path / "existing_pilot"
    (existing_dir / "processed").mkdir(parents=True)
    (existing_dir / "processed" / "experiment_manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError, match="protected from overwrite"):
        stage9c_runner.assert_output_root_safe(existing_dir, allow_overwrite=False)
