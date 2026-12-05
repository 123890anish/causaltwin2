"""Offline regression tests for Stage 9C targeted follow-up corrections (Tasks 1-6)."""

from __future__ import annotations

import inspect
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from validation import stage9_runner, stage9c_runner
from validation.stage9c_runner import (
    ExperimentSpec,
    FOLLOWUP_V1_OUTPUT_ROOT,
    build_memory_calibration_plan,
    build_stage9c_followup_plan,
    run_stage9c_campaign,
)


class _StubGen:
    def __init__(self, *, concurrency: int = 1, query: str = "", think_time_s: float = 0.04) -> None:
        self.concurrency = concurrency
        self.query = query
        self.think_time_s = think_time_s

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def start(self):
        return self

    def stop(self, timeout_s: float = 6.0):
        return None

    def drain_window(self, since_t: float, until_t: float) -> dict[str, float]:
        return {
            "p50_ms": 35.0,
            "p90_ms": 50.0,
            "rps": 11.5,
            "error_rate_pct": 0.0,
            "burst_elapsed_s": 3.0,
            "successful_requests": 34.0,
            "total_requests": 34.0,
            "worker_proc_ms": 10.0,
            "db_ms": 12.0,
        }

    def get_overhead(self) -> dict[str, float]:
        return {"gen_cpu_pct": 1.5, "gen_rss_mb": 100.0}


def _make_win_df(phase: str, p50_vals: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": [f"2026-12-04T10:00:0{i}Z" for i in range(len(p50_vals))],
            "step_idx": list(range(len(p50_vals))),
            "phase": [phase] * len(p50_vals),
            "latency_p50_ms": p50_vals,
            "latency_p90_ms": [v + 10.0 for v in p50_vals],
            "cpu_quota_util_interval_pct": [45.0] * len(p50_vals),
            "request_rate_rps": [11.5] * len(p50_vals),
        }
    )


def test_01_warmup_retries_reachable_with_150s_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = {"t": 0.0}
    monkeypatch.setattr(stage9_runner.time, "perf_counter", lambda: clock["t"])
    monkeypatch.setattr(stage9_runner.time, "sleep", lambda s: clock.__setitem__("t", clock["t"] + s))

    # win1 (unstable high) -> win2 (stable) -> win3 (stable) => passes on attempt 2!
    wins = iter(
        [
            _make_win_df("warmup_check_1", [70.0, 70.0, 70.0, 70.0]),
            _make_win_df("pre_intervention", [35.0, 35.0, 35.0, 35.0]),
            _make_win_df("pre_intervention", [35.0, 35.0, 35.0, 35.0]),
        ]
    )

    def fake_collect(**kwargs):
        clock["t"] += 26.0
        return next(wins)

    monkeypatch.setattr(stage9_runner, "collect_telemetry_window", fake_collect)
    ok, _, meta = stage9_runner.run_warmup_stability_gate(
        concurrency=1,
        workload_gen=_StubGen(),
        step_interval_s=3.0,
        cpu_col="cpu_quota_util_interval_pct",
    )
    assert ok is True
    assert meta["attempts"] == 2
    assert meta["initial_warmup_s"] == 15
    assert meta["max_warmup_s"] == 150
    assert len(meta["attempt_history"]) == 2
    assert meta["attempt_history"][0]["stable"] is False
    assert meta["attempt_history"][1]["stable"] is True


def test_02_initial_warmup_configuration_defaults() -> None:
    sig = inspect.signature(stage9_runner.run_warmup_stability_gate)
    assert sig.parameters["initial_warmup_s"].default == 15
    assert sig.parameters["max_warmup_s"].default == 150


def test_03_cumulative_timeout_accounting_never_falsely_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = {"t": 0.0}
    monkeypatch.setattr(stage9_runner.time, "perf_counter", lambda: clock["t"])
    monkeypatch.setattr(stage9_runner.time, "sleep", lambda s: clock.__setitem__("t", clock["t"] + s))

    toggle = {"i": 0}

    def fake_collect(**kwargs):
        clock["t"] += 35.0
        toggle["i"] += 1
        val = 30.0 if toggle["i"] % 2 == 1 else 60.0
        return _make_win_df(kwargs["phase"], [val, val, val, val])

    monkeypatch.setattr(stage9_runner, "collect_telemetry_window", fake_collect)
    ok, _, meta = stage9_runner.run_warmup_stability_gate(
        concurrency=1,
        workload_gen=_StubGen(),
        step_interval_s=3.0,
        cpu_col="cpu_quota_util_interval_pct",
    )
    assert ok is False
    assert meta["status"] == "invalid_warmup_timeout"
    assert meta["warmup_elapsed_s"] >= 150.0
    assert meta["attempts"] >= 2
    assert len(meta["reasons"]) > 0


def test_04_and_05_concurrent_two_replicas_and_no_duplicate_polling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stage9_runner.time, "sleep", lambda s: None)
    # Intentionally include a duplicate cid to verify deduplication
    monkeypatch.setattr(stage9_runner, "_get_worker_container_ids", lambda: ["c1", "c2", "c1"])
    monkeypatch.setattr(stage9_runner, "_prom_instant", lambda q: 11.5)
    monkeypatch.setattr(
        stage9_runner,
        "_collect_docker_stats",
        lambda cids: {
            "cpu_pct": 25.0,
            "total_cpu_pct": 50.0,
            "cpu_quota_util_pct": 50.0,
            "mem_mb": 120.0,
            "restarts": 0,
            "cpu_limit": 0.5,
            "mem_limit_mb": 256.0,
            "limit_mismatch": False,
            "per_replica_limits_json": "[]",
            "stats_error": "",
        },
    )

    calls: Counter[str] = Counter()
    step_idx = {"c1": 0, "c2": 0}

    def fake_counter(cid: str):
        calls[cid] += 1
        k = step_idx[cid]
        step_idx[cid] += 1
        return {
            "total_usage": float(1e9 * k),
            "system_cpu_usage": float(1e10 * k),
            "online_cpus": 2.0,
        }

    monkeypatch.setattr(stage9_runner, "_read_container_cpu_counters", fake_counter)
    df = stage9_runner.collect_telemetry_window(
        duration_seconds=2,
        concurrency=1,
        phase="post_intervention",
        workload_gen=_StubGen(),
        step_interval_s=3.0,
    )
    assert len(df) == 2
    assert (df["replica_count"] == 2).all()
    # 1 init call + 2 step calls = 3 calls per unique container (NOT 6 for duplicate)
    assert calls["c1"] == 3
    assert calls["c2"] == 3


def test_06_and_07_timestamps_preserved_and_interval_cpu_two_replicas(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stage9_runner.time, "sleep", lambda s: None)
    monkeypatch.setattr(stage9_runner, "_get_worker_container_ids", lambda: ["c1", "c2"])
    monkeypatch.setattr(stage9_runner, "_prom_instant", lambda q: 11.5)
    monkeypatch.setattr(
        stage9_runner,
        "_collect_docker_stats",
        lambda cids: {
            "cpu_pct": 25.0,
            "total_cpu_pct": 50.0,
            "cpu_quota_util_pct": 50.0,
            "mem_mb": 120.0,
            "restarts": 0,
            "cpu_limit": 0.5,
            "mem_limit_mb": 256.0,
            "limit_mismatch": False,
            "per_replica_limits_json": "[]",
            "stats_error": "",
        },
    )
    ts_iter = iter(["2026-12-04T10:00:00Z", "2026-12-04T10:00:05Z"])
    monkeypatch.setattr(stage9_runner, "_utc_now", lambda: next(ts_iter))
    seq = {
        "c1": iter(
            [
                {"total_usage": 0.0, "system_cpu_usage": 0.0, "online_cpus": 2.0},
                {"total_usage": 1.0e9, "system_cpu_usage": 1.0e10, "online_cpus": 2.0},  # 20%
                {"total_usage": 2.5e9, "system_cpu_usage": 2.0e10, "online_cpus": 2.0},  # 30%
            ]
        ),
        "c2": iter(
            [
                {"total_usage": 0.0, "system_cpu_usage": 0.0, "online_cpus": 2.0},
                {"total_usage": 1.0e9, "system_cpu_usage": 1.0e10, "online_cpus": 2.0},  # 20%
                {"total_usage": 1.5e9, "system_cpu_usage": 2.0e10, "online_cpus": 2.0},  # 10%
            ]
        ),
    }
    monkeypatch.setattr(stage9_runner, "_read_container_cpu_counters", lambda cid: next(seq[cid]))
    df = stage9_runner.collect_telemetry_window(
        duration_seconds=2,
        concurrency=1,
        phase="post_intervention",
        workload_gen=_StubGen(),
        step_interval_s=3.0,
    )
    assert list(df["timestamp"]) == ["2026-12-04T10:00:00Z", "2026-12-04T10:00:05Z"]
    assert np.isclose(df.iloc[0]["cpu_pct_interval"], 20.0)
    assert np.isclose(df.iloc[0]["total_cpu_pct_interval"], 40.0)
    assert np.isclose(df.iloc[1]["cpu_pct_interval"], 20.0)  # mean(30, 10)
    assert np.isclose(df.iloc[1]["cpu_quota_util_interval_pct"], 40.0)  # 20 / 0.5


def test_08_and_09_docker_timeout_and_missing_container_telemetry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stage9_runner.time, "sleep", lambda s: None)
    monkeypatch.setattr(stage9_runner, "_get_worker_container_ids", lambda: [])
    monkeypatch.setattr(stage9_runner, "_prom_instant", lambda q: None)

    def raise_timeout(cids):
        raise TimeoutError("docker_stats_timeout")

    monkeypatch.setattr(stage9_runner, "_collect_docker_stats", raise_timeout)
    df = stage9_runner.collect_telemetry_window(
        duration_seconds=1,
        concurrency=1,
        phase="pre_intervention",
        workload_gen=_StubGen(),
        step_interval_s=3.0,
    )
    assert np.isnan(df.iloc[0]["cpu_pct"])
    assert df.iloc[0]["missing_samples"] >= 3
    assert "missing_worker_containers" in df.iloc[0]["collection_errors"]
    assert "docker_collection_timeout" in df.iloc[0]["collection_errors"]


def test_10_campaign_terminates_on_unrecoverable_reset_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(stage9c_runner, "check_stage9b_readiness_gate", lambda p: (True, "stage9b_GO_verified"))
    monkeypatch.setattr(stage9c_runner, "check_host_memory_safety", lambda: (True, 8192.0))
    monkeypatch.setattr(stage9c_runner, "reset_testbed", lambda **kw: (False, "reset_failed_unrecoverable"))

    out_root = tmp_path / "followup_abort"
    manifest = run_stage9c_campaign(
        [ExperimentSpec("fu_cpu_01", "pair_fu_cpu_01", "cpu_limit_adjustment", 1, 0.25, 256, {"target_cpus": 0.75})],
        output_root=out_root,
        pilot_mode=False,
    )
    assert manifest["total_experiments"] == 1
    assert manifest["valid_experiments"] == 0
    assert manifest["invalid_experiments"] == 1


def test_followup_plan_and_memory_calibration_safeguards() -> None:
    plan = build_stage9c_followup_plan()
    assert plan["output_root"] == FOLLOWUP_V1_OUTPUT_ROOT.as_posix()
    assert len(plan["assignments"]) == 11
    assert plan["initial_warmup_s"] == 15
    assert plan["max_warmup_s"] == 150
    assert plan["concurrency"] == 1
    assert plan["think_time_s"] == 0.04
    assert plan["step_interval_s"] == 3.0
    assert len({a["experiment_id"] for a in plan["assignments"]}) == 11

    cal = build_memory_calibration_plan()
    assert cal["sequence_mb"] == [12, 18, 24, 28]
    assert cal["worker_max_alloc_mb"] == 32
    assert cal["stop_thresholds"]["max_mem_mb"] == 86.0


def test_11_genuine_blocked_child_process_terminated_within_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _read_container_cpu_counters terminates a hung child process within timeout_s."""
    import subprocess
    import time

    real_run = subprocess.run

    def slow_child_run(cmd, **kwargs):
        # Replace the Windows pipe script with a genuine blocking sleep in a real child process
        return real_run(
            [cmd[0], "-c", "import time; time.sleep(10)"],
            capture_output=True,
            text=True,
            timeout=kwargs.get("timeout", 0.3),
            check=False,
        )

    monkeypatch.setattr(stage9_runner.os, "name", "nt")
    monkeypatch.setattr(stage9_runner.subprocess, "run", slow_child_run)

    t0 = time.monotonic()
    res = stage9_runner._read_container_cpu_counters("c1", timeout_s=0.3)
    elapsed = time.monotonic() - t0
    assert res is None
    assert elapsed < 1.5


def test_12_shared_deadline_bounded_and_no_fabricated_zeros(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify shared deadline bounds total step collection and produces NaN + stats_error on timeout."""
    import time

    real_sleep = time.sleep
    monkeypatch.setattr(stage9_runner.time, "sleep", lambda s: None)
    monkeypatch.setattr(stage9_runner, "_get_worker_container_ids", lambda **kw: ["c1", "c2"])

    def slow_stats(cids, timeout_s=30.0):
        real_sleep(0.15)
        return {
            "cpu_pct": 10.0,
            "total_cpu_pct": 20.0,
            "cpu_quota_util_pct": 20.0,
            "mem_mb": 100.0,
            "restarts": 0,
            "cpu_limit": 0.5,
            "mem_limit_mb": 256.0,
            "limit_mismatch": False,
            "per_replica_limits_json": "[]",
            "stats_error": "",
        }

    def hanging_prom(q, timeout_s=3.0):
        real_sleep(2.0)
        return 11.5

    def slow_counter(cid, timeout_s=30.0):
        real_sleep(0.15)
        return {"total_usage": 1e9, "system_cpu_usage": 1e10, "online_cpus": 2.0}

    monkeypatch.setattr(stage9_runner, "_collect_docker_stats", slow_stats)
    monkeypatch.setattr(stage9_runner, "_prom_instant", hanging_prom)
    monkeypatch.setattr(stage9_runner, "_read_container_cpu_counters", slow_counter)

    t0 = time.monotonic()
    df = stage9_runner.collect_telemetry_window(
        duration_seconds=1,
        concurrency=1,
        phase="post_intervention",
        workload_gen=_StubGen(),
        step_interval_s=0.05,
        docker_timeout_s=0.35,
    )
    elapsed = time.monotonic() - t0
    # Must return promptly near 0.35s shared deadline (init_counters ~0.25s + step ~0.35s < 1.2s), never 2.0s!
    assert elapsed < 1.2
    assert df.iloc[0]["missing_samples"] >= 1
    assert np.isnan(df.iloc[0]["prom_worker_rps"])


def test_13_followup_mode_executes_11_runs_and_enforces_exploratory_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace
    from validation.stage9c_runner import (
        PILOT_V1_OUTPUT_ROOT,
        build_stage9c_followup_specs,
        validate_dataset_for_training,
    )

    # Mutual exclusivity check
    with pytest.raises(ValueError, match="mutually exclusive"):
        run_stage9c_campaign(build_stage9c_followup_specs(), pilot_mode=True, followup_mode=True)

    # Cannot overwrite pilot root
    with pytest.raises(ValueError, match="pilot directory"):
        run_stage9c_campaign(build_stage9c_followup_specs(), output_root=PILOT_V1_OUTPUT_ROOT, followup_mode=True)

    monkeypatch.setattr(stage9c_runner, "check_stage9b_readiness_gate", lambda p: (True, "stage9b_GO_verified"))
    monkeypatch.setattr(stage9c_runner, "check_host_memory_safety", lambda: (True, 8192.0))
    monkeypatch.setattr(stage9c_runner, "reset_testbed", lambda **kw: (True, "reset_ok"))
    monkeypatch.setattr(stage9c_runner, "check_containers_healthy", lambda *a, **kw: (True, "all_healthy"))
    monkeypatch.setattr(stage9c_runner, "_get_worker_container_ids", lambda: ["c1"])
    monkeypatch.setattr(stage9c_runner.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0, stdout="", stderr=""))
    monkeypatch.setattr(
        stage9c_runner,
        "_collect_docker_stats",
        lambda cids: {"cpu_limit": 0.5, "mem_limit_mb": 256.0, "limit_mismatch": False},
    )
    monkeypatch.setattr(stage9c_runner, "inspect_oom_and_restarts", lambda *a, **kw: (0, 0))
    monkeypatch.setattr(stage9c_runner, "ContinuousWorkloadGenerator", _StubGen)
    monkeypatch.setattr(
        stage9c_runner,
        "apply_stage9c_intervention",
        lambda *a, **kw: (True, "ok", {"cpu_limit": 0.5, "mem_limit_mb": 256.0}),
    )

    def _valid_df(phase: str, n: int, minute: int = 0) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "timestamp": [f"2026-12-04T10:{minute:02d}:{i:02d}Z" for i in range(n)],
                "step_idx": list(range(n)),
                "phase": [phase] * n,
                "replica_count": [1] * n,
                "cpu_quota_util_pct": [45.0] * n,
                "cpu_quota_util_interval_pct": [45.0] * n,
                "total_cpu_pct": [22.5] * n,
                "mem_mb": [50.0] * n,
                "latency_p50_ms": [35.0] * n,
                "latency_p90_ms": [50.0] * n,
                "request_rate_rps": [11.5] * n,
                "error_rate_pct": [0.0] * n,
                "db_response_ms": [12.0] * n,
                "cpu_limit": [0.5] * n,
                "mem_limit_mb": [256.0] * n,
                "restart_count": [0] * n,
                "missing_samples": [0] * n,
                "collection_errors": [""] * n,
            }
        )

    monkeypatch.setattr(stage9c_runner, "run_warmup_stability_gate", lambda **kw: (True, _valid_df("pre_intervention", 4, 0), {}))
    monkeypatch.setattr(stage9c_runner, "collect_telemetry_window", lambda **kw: _valid_df("post_intervention", 8, 1))

    out_root = tmp_path / "stage9c_followup_v1"
    manifest = run_stage9c_campaign(
        build_stage9c_followup_specs(),
        output_root=out_root,
        followup_mode=True,
    )
    assert manifest["total_experiments"] == 11
    assert manifest["valid_experiments"] == 11
    assert manifest["campaign_profile"] == "stage9c_followup_v1"
    assert manifest["evidence_status"] == "exploratory_pilot"
    assert manifest["training_eligible"] is False

    # Training gate must reject follow-up exploratory dataset
    ok, reason = validate_dataset_for_training(out_root)
    assert ok is False
    assert "training_rejected" in reason
