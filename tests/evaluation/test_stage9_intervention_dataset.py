"""Automated validation tests for Stage 9 baseline and controlled intervention datasets."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from validation.stage9_runner import ALLOWLISTED_INTERVENTIONS

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_BASELINE_DIR = PROJECT_ROOT / "data" / "interventions" / "stage9" / "raw" / "baseline"
RAW_EXP_DIR = PROJECT_ROOT / "data" / "interventions" / "stage9" / "raw" / "experiments"
PROC_DIR = PROJECT_ROOT / "data" / "interventions" / "stage9" / "processed"
OUTCOMES_PARQUET = PROC_DIR / "intervention_outcomes.parquet"
OUTCOMES_CSV = PROC_DIR / "intervention_outcomes.csv"
BASELINE_SUMMARY_CSV = PROC_DIR / "baseline_summary.csv"


@pytest.fixture(scope="module")
def outcomes_df() -> pd.DataFrame:
    if not OUTCOMES_PARQUET.exists():
        pytest.skip(f"Stage 9 outcomes parquet not found yet: {OUTCOMES_PARQUET}")
    return pd.read_parquet(OUTCOMES_PARQUET)


def test_baseline_runs_present_and_valid() -> None:
    if not BASELINE_SUMMARY_CSV.exists():
        pytest.skip(f"Stage 9 baseline summary not found yet: {BASELINE_SUMMARY_CSV}")
    base_df = pd.read_csv(BASELINE_SUMMARY_CSV)
    assert len(base_df) >= 3, "Expected at least 3 independent baseline runs."
    raw_files = sorted(RAW_BASELINE_DIR.glob("baseline_run_*.csv"))
    assert len(raw_files) >= 3
    for f in raw_files:
        df = pd.read_csv(f)
        assert not df.empty
        ts = pd.to_datetime(df["timestamp"], utc=True)
        assert ts.is_monotonic_increasing, f"Timestamps not sorted in {f}"
        for col in ("cpu_pct", "mem_mb", "latency_p50_ms", "latency_p90_ms", "request_rate_rps", "error_rate_pct"):
            assert df[col].notna().all(), f"NaN found in {col} of {f}"
            assert (df[col] >= 0).all(), f"Negative value in {col} of {f}"


def test_experiment_id_uniqueness_and_schema(outcomes_df: pd.DataFrame) -> None:
    assert not outcomes_df.empty
    assert outcomes_df["experiment_id"].is_unique, "Duplicate experiment_id detected."
    assert OUTCOMES_CSV.exists()
    csv_df = pd.read_csv(OUTCOMES_CSV)
    assert len(csv_df) == len(outcomes_df)


def test_allowlisted_interventions_and_arm_separation(outcomes_df: pd.DataFrame) -> None:
    assert set(outcomes_df["intervention_type"]).issubset(ALLOWLISTED_INTERVENTIONS)
    assert set(outcomes_df["control_or_treatment"]).issubset({"control", "treatment"})

    ctrl = outcomes_df[outcomes_df["control_or_treatment"] == "control"]
    treat = outcomes_df[outcomes_df["control_or_treatment"] == "treatment"]
    assert not ctrl.empty, "Expected matched control experiments."
    assert not treat.empty, "Expected treatment experiments."
    assert (ctrl["intervention_type"] == "no_action_control").all()
    assert (treat["intervention_type"] != "no_action_control").all()
    for p_str in ctrl["intervention_parameters"]:
        assert json.loads(p_str) == {}


def test_action_verification_and_timestamps(outcomes_df: pd.DataFrame) -> None:
    valid_df = outcomes_df[outcomes_df["experiment_validity"] == "valid"]
    assert not valid_df.empty
    assert valid_df["action_verified"].all()

    start_ts = pd.to_datetime(outcomes_df["intervention_start_time"], utc=True)
    end_ts = pd.to_datetime(outcomes_df["intervention_end_time"], utc=True)
    assert (start_ts <= end_ts).all(), "intervention_start_time exceeds intervention_end_time."


def test_core_metrics_no_nans_and_unit_consistency(outcomes_df: pd.DataFrame) -> None:
    core_cols = [
        "pre_p50_ms", "post_p50_ms", "delta_p50_ms",
        "pre_p90_ms", "post_p90_ms", "delta_p90_ms",
        "pre_cpu_pct", "post_cpu_pct", "delta_cpu_pct",
        "pre_mem_mb", "post_mem_mb", "delta_mem_mb",
        "pre_error_pct", "post_error_pct", "delta_error_pct",
        "pre_rps", "post_rps", "delta_rps",
        "recovery_time_s", "resource_cost",
    ]
    for col in core_cols:
        assert outcomes_df[col].notna().all(), f"NaN in {col}"

    for metric in ("p50_ms", "p90_ms", "cpu_pct", "mem_mb", "error_pct", "rps"):
        assert (outcomes_df[f"pre_{metric}"] >= 0).all()
        assert (outcomes_df[f"post_{metric}"] >= 0).all()
        diff = (outcomes_df[f"post_{metric}"] - outcomes_df[f"pre_{metric}"]) - outcomes_df[f"delta_{metric}"]
        assert (diff.abs() < 1e-2).all(), f"Delta mismatch for {metric}"


def test_raw_telemetry_separation_and_no_leakage(outcomes_df: pd.DataFrame) -> None:
    for _, row in outcomes_df.iterrows():
        raw_path = PROJECT_ROOT / row["raw_telemetry_path"]
        assert raw_path.exists(), f"Missing raw telemetry file: {raw_path}"
        assert raw_path.resolve().is_relative_to(RAW_EXP_DIR.resolve())
        raw_df = pd.read_csv(raw_path)
        ts = pd.to_datetime(raw_df["timestamp"], utc=True)
        assert ts.is_monotonic_increasing, f"Unsorted timestamps in {raw_path}"

        phases = raw_df["phase"].tolist()
        assert "pre_intervention" in phases and "post_intervention" in phases
        first_post = phases.index("post_intervention")
        assert all(p == "pre_intervention" for p in phases[:first_post])
        assert all(p == "post_intervention" for p in phases[first_post:])

        # Leakage check: pre_intervention telemetry must precede intervention_start_time
        iv_start = pd.to_datetime(row["intervention_start_time"], utc=True)
        pre_max_ts = ts.iloc[:first_post].max()
        assert pre_max_ts <= iv_start, f"Pre-intervention leakage in {row['experiment_id']}"


def test_burst_requests_uses_actual_elapsed_and_successful_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    import threading
    import time
    from validation import stage9_runner

    calls = 0
    lock = threading.Lock()

    class _Resp:
        status = 200
        def read(self) -> bytes:
            return b'{"db_ms": 5.0}'
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False

    def fake_urlopen(url: str, timeout: float = 4.0):
        nonlocal calls
        with lock:
            calls += 1
            idx = calls
        time.sleep(0.3)
        if idx == 1:
            raise RuntimeError("simulated error")
        return _Resp()

    monkeypatch.setattr(stage9_runner.urllib.request, "urlopen", fake_urlopen)
    res = stage9_runner._burst_requests(concurrency=2, duration_s=0.1)
    assert res["successful_requests"] == 1.0
    assert res["burst_elapsed_s"] >= 0.25
    assert res["rps"] == pytest.approx(1.0 / res["burst_elapsed_s"], abs=0.05)


def test_collect_docker_stats_normalizes_quota_and_separates_total_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace
    from validation import stage9_runner

    def fake_run(cmd, capture_output=True, text=True, check=False, **kw):
        if cmd[1] == "stats":
            return SimpleNamespace(stdout="25.0%|20MiB / 256MiB\n15.0%|20MiB / 256MiB\n", returncode=0)
        # 0.25 CPU = 250_000_000 NanoCpus, 256 MiB for both replicas
        return SimpleNamespace(
            stdout="c1_container|0|250000000|268435456\nc2_container|0|250000000|268435456\n",
            returncode=0,
        )

    monkeypatch.setattr(stage9_runner.subprocess, "run", fake_run)
    stats = stage9_runner._collect_docker_stats(["c1", "c2"])
    assert stats["cpu_pct"] == pytest.approx(20.0, abs=1e-3)
    assert stats["total_cpu_pct"] == pytest.approx(40.0, abs=1e-3)
    assert stats["cpu_limit"] == pytest.approx(0.25, abs=1e-3)
    assert stats["cpu_quota_util_pct"] == pytest.approx(80.0, abs=1e-2)
    assert stats["limit_mismatch"] is False
    per_rep = json.loads(stats["per_replica_limits_json"])
    assert len(per_rep) == 2
    assert all(r["cpu_limit"] == 0.25 and r["mem_limit_mb"] == 256.0 for r in per_rep)


def _make_window(p50_vals, p90_vals, cpu_vals, rps_vals):
    return pd.DataFrame(
        {
            "latency_p50_ms": p50_vals,
            "latency_p90_ms": p90_vals,
            "cpu_quota_util_pct": cpu_vals,
            "request_rate_rps": rps_vals,
        }
    )


def test_warmup_stability_gate_stable_scenario() -> None:
    from validation.stage9_runner import check_window_stability

    win1 = _make_window([200.0, 205.0, 202.0, 204.0], [260.0, 265.0, 262.0, 264.0], [40.0, 41.0, 40.5, 41.0], [10.0, 10.2, 10.1, 10.0])
    win2 = _make_window([203.0, 204.0, 202.0, 203.0], [263.0, 264.0, 262.0, 263.0], [40.5, 41.0, 40.8, 40.9], [10.1, 10.0, 10.2, 10.1])
    stable, reasons, _ = check_window_stability(win1, win2)
    assert stable is True
    assert reasons == []


def test_warmup_stability_gate_unstable_scenario() -> None:
    from validation.stage9_runner import check_window_stability

    win1 = _make_window([400.0, 350.0, 300.0, 250.0], [500.0, 460.0, 420.0, 380.0], [20.0, 28.0, 36.0, 44.0], [6.0, 8.0, 10.0, 12.0])
    win2 = _make_window([240.0, 190.0, 140.0, 90.0], [360.0, 310.0, 260.0, 210.0], [45.0, 53.0, 61.0, 69.0], [12.0, 14.0, 16.0, 18.0])
    stable, reasons, _ = check_window_stability(win1, win2)
    assert stable is False
    assert any("p50_slope" in r for r in reasons)
    assert any("cpu_quota_slope" in r for r in reasons)
    assert any("rps_slope" in r for r in reasons)


def test_warmup_stability_gate_timeout_scenario(monkeypatch: pytest.MonkeyPatch) -> None:
    from validation import stage9_runner

    unstable_win = _make_window([400.0, 320.0, 240.0, 160.0], [500.0, 420.0, 340.0, 260.0], [20.0, 30.0, 40.0, 50.0], [6.0, 9.0, 12.0, 15.0])
    monkeypatch.setattr(stage9_runner, "_burst_requests", lambda **kwargs: {})
    monkeypatch.setattr(stage9_runner, "collect_telemetry_window", lambda **kwargs: unstable_win.copy())

    ok, _, meta = stage9_runner.run_warmup_stability_gate(
        concurrency=8,
        initial_warmup_s=0,
        window_steps=4,
        max_warmup_s=0,
    )
    assert ok is False
    assert meta["status"] == "invalid_warmup_timeout"
    assert len(meta["reasons"]) > 0


def test_continuous_workload_during_telemetry_collection_and_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    import time
    from validation import stage9_runner

    class _Resp:
        status = 200
        def read(self) -> bytes:
            return b'{"db_ms": 2.0}'
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False

    def fake_urlopen(url: str, timeout: float = 4.0):
        time.sleep(0.05)
        return _Resp()

    def slow_prom(query: str):
        time.sleep(0.25)
        return 38.0

    monkeypatch.setattr(stage9_runner.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(stage9_runner, "_get_worker_container_ids", lambda: ["c1"])
    tick_counter = {"n": 0}
    def fake_counters(cid: str):
        tick_counter["n"] += 1
        return {"total_usage": tick_counter["n"] * 100_000_000, "system_cpu_usage": tick_counter["n"] * 10_000_000_000, "online_cpus": 12}
    monkeypatch.setattr(stage9_runner, "_read_container_cpu_counters", fake_counters)
    monkeypatch.setattr(
        stage9_runner,
        "_collect_docker_stats",
        lambda cids: {
            "cpu_pct": 10.0, "total_cpu_pct": 10.0, "cpu_quota_util_pct": 20.0,
            "mem_mb": 20.0, "restarts": 0, "cpu_limit": 0.5, "mem_limit_mb": 256.0,
            "limit_mismatch": False, "per_replica_limits_json": "[]",
        },
    )
    monkeypatch.setattr(stage9_runner, "_prom_instant", slow_prom)

    with stage9_runner.ContinuousWorkloadGenerator(concurrency=2) as wg:
        assert wg.is_running() is True
        df = stage9_runner.collect_telemetry_window(
            duration_seconds=3,
            concurrency=2,
            phase="continuous_test",
            workload_gen=wg,
            step_interval_s=0.1,
        )
        assert len(df) == 3
        assert (df["successful_requests"] >= 4).all()
        assert (df["request_rate_rps"] > 0).all()
        assert (df["missing_samples"] == 0).all()
    assert wg.is_running() is False


def test_missing_telemetry_samples_recorded_explicitly(monkeypatch: pytest.MonkeyPatch) -> None:
    from validation import stage9_runner

    monkeypatch.setattr(stage9_runner, "_get_worker_container_ids", lambda: [])
    monkeypatch.setattr(stage9_runner, "_prom_instant", lambda query: None)
    monkeypatch.setattr(
        stage9_runner,
        "_burst_requests",
        lambda **kwargs: {
            "p50_ms": 0.0, "p90_ms": 0.0, "rps": 0.0, "burst_elapsed_s": 1.0,
            "successful_requests": 0.0, "error_rate_pct": 100.0, "db_ms": 0.0, "worker_proc_ms": 0.0,
        },
    )
    df = stage9_runner.collect_telemetry_window(duration_seconds=2, concurrency=2, phase="missing_test")
    assert (df["missing_samples"] == 2).all()
    assert df["prom_worker_rps"].isna().all()
    assert all("missing_worker_containers" in err and "missing_prometheus_sample" in err for err in df["collection_errors"])


def test_continuous_workload_pacing_think_time(monkeypatch: pytest.MonkeyPatch) -> None:
    import time
    from validation import stage9_runner

    class _Resp:
        status = 200
        def read(self) -> bytes:
            return b'{"db_ms": 1.0}'
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False

    monkeypatch.setattr(stage9_runner.urllib.request, "urlopen", lambda *a, **kw: _Resp())
    t0 = time.perf_counter()
    with stage9_runner.ContinuousWorkloadGenerator(concurrency=1, think_time_s=0.05) as wg:
        time.sleep(0.28)
        res = wg.drain_window(t0, time.perf_counter())
    assert wg.is_running() is False
    # At 50ms think time over ~0.28s, at most ~6 requests should complete (vs >100 unpaced)
    assert 2.0 <= res["successful_requests"] <= 8.0
    assert res["rps"] == pytest.approx(res["successful_requests"] / res["burst_elapsed_s"], abs=0.05)


@pytest.mark.parametrize(
    ("prev_c", "curr_c", "expected"),
    [
        # Normal: 250M container ns over 10B system ns on 12 online CPUs -> 30.0% of 1 host core
        ({"total_usage": 1_000_000_000, "system_cpu_usage": 50_000_000_000, "online_cpus": 12},
         {"total_usage": 1_250_000_000, "system_cpu_usage": 60_000_000_000, "online_cpus": 12}, 30.0),
        # Zero container CPU delta over positive system delta -> 0.0%
        ({"total_usage": 1_000_000_000, "system_cpu_usage": 50_000_000_000, "online_cpus": 12},
         {"total_usage": 1_000_000_000, "system_cpu_usage": 60_000_000_000, "online_cpus": 12}, 0.0),
        # Zero system delta -> None (invalid division)
        ({"total_usage": 1_000_000_000, "system_cpu_usage": 50_000_000_000, "online_cpus": 12},
         {"total_usage": 1_100_000_000, "system_cpu_usage": 50_000_000_000, "online_cpus": 12}, None),
        # Missing sample -> None
        (None, {"total_usage": 1_100_000_000, "system_cpu_usage": 50_000_000_000, "online_cpus": 12}, None),
        # Negative counter reset / invalid -> None
        ({"total_usage": 2_000_000_000, "system_cpu_usage": 50_000_000_000, "online_cpus": 12},
         {"total_usage": 1_000_000_000, "system_cpu_usage": 60_000_000_000, "online_cpus": 12}, None),
    ],
)
def test_compute_interval_cpu_pct_edge_cases(prev_c, curr_c, expected) -> None:
    from validation.stage9_runner import compute_interval_cpu_pct

    res = compute_interval_cpu_pct(prev_c, curr_c)
    if expected is None:
        assert res is None
    else:
        assert res == pytest.approx(expected, abs=1e-3)


def test_interval_cpu_smooths_noisy_instantaneous_samples(monkeypatch: pytest.MonkeyPatch) -> None:
    from validation import stage9_runner

    # Simulate noisy docker stats --no-stream (spikes 38 -> 66%) while cumulative counters are steady (~24% of 1 core = 48% of 0.5 quota)
    noisy_instant = iter([19.0, 20.0, 33.0, 19.5])
    counter_seq = iter([
        {"total_usage": 0, "system_cpu_usage": 0, "online_cpus": 12},
        {"total_usage": 200_000_000, "system_cpu_usage": 10_000_000_000, "online_cpus": 12},
        {"total_usage": 400_000_000, "system_cpu_usage": 20_000_000_000, "online_cpus": 12},
        {"total_usage": 600_000_000, "system_cpu_usage": 30_000_000_000, "online_cpus": 12},
        {"total_usage": 800_000_000, "system_cpu_usage": 40_000_000_000, "online_cpus": 12},
    ])
    monkeypatch.setattr(stage9_runner, "_get_worker_container_ids", lambda: ["c1"])
    tick_counter = {"n": 0}
    def fake_counters(cid: str):
        tick_counter["n"] += 1
        return {"total_usage": tick_counter["n"] * 100_000_000, "system_cpu_usage": tick_counter["n"] * 10_000_000_000, "online_cpus": 12}
    monkeypatch.setattr(stage9_runner, "_read_container_cpu_counters", fake_counters)
    monkeypatch.setattr(stage9_runner, "_read_container_cpu_counters", lambda cid: next(counter_seq))
    monkeypatch.setattr(stage9_runner, "_prom_instant", lambda q: 11.5)
    monkeypatch.setattr(
        stage9_runner,
        "_burst_requests",
        lambda **kw: {
            "p50_ms": 35.0, "p90_ms": 42.0, "rps": 11.5, "burst_elapsed_s": 1.0,
            "successful_requests": 11.0, "error_rate_pct": 0.0, "db_ms": 5.0, "worker_proc_ms": 35.0,
        },
    )
    monkeypatch.setattr(
        stage9_runner,
        "_collect_docker_stats",
        lambda cids: (
            lambda c: {
                "cpu_pct": c, "total_cpu_pct": c, "cpu_quota_util_pct": c / 0.5,
                "mem_mb": 20.0, "restarts": 0, "cpu_limit": 0.5, "mem_limit_mb": 256.0,
                "limit_mismatch": False, "per_replica_limits_json": "[]",
            }
        )(next(noisy_instant)),
    )
    df = stage9_runner.collect_telemetry_window(duration_seconds=4, concurrency=1, phase="noise_test")
    assert df["cpu_quota_util_interval_pct"].tolist() == pytest.approx([48.0, 48.0, 48.0, 48.0], abs=1e-2)
    assert df["cpu_quota_util_pct"].max() > 60.0


def test_collect_telemetry_window_uniform_step0_duration(monkeypatch: pytest.MonkeyPatch) -> None:
    import time
    from validation import stage9_runner

    def slow_init_counter(cid: str):
        time.sleep(0.15)
        return {"total_usage": 100_000_000, "system_cpu_usage": 10_000_000_000, "online_cpus": 12}

    monkeypatch.setattr(stage9_runner, "_get_worker_container_ids", lambda: ["c1"])
    monkeypatch.setattr(stage9_runner, "_read_container_cpu_counters", slow_init_counter)
    monkeypatch.setattr(stage9_runner, "_prom_instant", lambda q: 10.0)
    monkeypatch.setattr(
        stage9_runner,
        "_collect_docker_stats",
        lambda cids: {
            "cpu_pct": 20.0, "total_cpu_pct": 20.0, "cpu_quota_util_pct": 40.0,
            "mem_mb": 20.0, "restarts": 0, "cpu_limit": 0.5, "mem_limit_mb": 256.0,
            "limit_mismatch": False, "per_replica_limits_json": "[]",
        },
    )

    class _DummyWG:
        def drain_window(self, s: float, e: float) -> dict[str, float]:
            return {
                "p50_ms": 35.0, "p90_ms": 42.0, "rps": 10.0,
                "burst_elapsed_s": round(e - s, 3), "successful_requests": 5.0,
                "total_requests": 5.0, "error_rate_pct": 0.0, "db_ms": 10.0, "worker_proc_ms": 35.0,
            }

    df = stage9_runner.collect_telemetry_window(
        duration_seconds=2, concurrency=1, phase="step0_test", workload_gen=_DummyWG(), step_interval_s=0.05
    )
    # step 0 must not be ~0.15s longer than step 1 due to pre-loop counter initialization
    assert abs(float(df["burst_elapsed_s"].iloc[0]) - float(df["burst_elapsed_s"].iloc[1])) < 0.08
