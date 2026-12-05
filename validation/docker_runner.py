"""Docker fault injection runner (with safe dry-run / sandboxed mode)."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_MIN_WASHOUT_SECONDS = 600.0


@dataclass(frozen=True)
class DockerFaultSpec:
    service: str
    fault_type: str  # latency_spike | packet_loss | cpu_pressure | mem_pressure | container_restart
    duration_seconds: int = 30
    intensity: float = 0.5
    container_name: str | None = None


_PREFLIGHT_CACHE: dict[tuple[str, ...], tuple[float, dict[str, Any]]] = {}


def clear_docker_preflight_cache_for_tests() -> None:
    """Clear the cached healthy Docker container preflight status for unit tests."""
    _PREFLIGHT_CACHE.clear()


def preflight_docker_testbed(
    expected_containers: tuple[str, ...] = (),
    *,
    cache_ttl_seconds: float = 30.0,
    timeout_seconds: float = 10.0,
) -> dict[str, Any]:
    """Read-only check that Docker daemon is reachable and intended testbed containers are up, reusing healthy state within TTL."""
    cache_key = tuple(sorted(expected_containers))
    now_mono = time.monotonic()
    if cache_ttl_seconds > 0 and cache_key in _PREFLIGHT_CACHE:
        cached_ts, cached_res = _PREFLIGHT_CACHE[cache_key]
        if (now_mono - cached_ts) <= cache_ttl_seconds and cached_res.get("reachable") and cached_res.get("all_expected_running"):
            reused = dict(cached_res)
            reused["reused_healthy_cache"] = True
            return reused

    docker_bin = shutil.which("docker")
    if docker_bin is None:
        return {
            "reachable": False,
            "reason": "docker binary not found",
            "containers": [],
            "reused_healthy_cache": False,
        }

    eff_timeout = max(1, int(timeout_seconds))
    info_proc = subprocess.run(
        ["docker", "info", "--format", "{{.ServerVersion}}"],
        capture_output=True,
        text=True,
        timeout=eff_timeout,
        check=False,
    )
    if info_proc.returncode != 0:
        return {
            "reachable": False,
            "reason": info_proc.stderr.strip()[:300] or "docker info failed",
            "containers": [],
            "reused_healthy_cache": False,
        }

    ps_proc = subprocess.run(
        ["docker", "ps", "--format", "{{.Names}}\t{{.Status}}"],
        capture_output=True,
        text=True,
        timeout=eff_timeout,
        check=False,
    )
    containers: list[dict[str, str]] = []
    if ps_proc.returncode == 0:
        for line in ps_proc.stdout.splitlines():
            if "\t" in line:
                name, status_str = line.split("\t", 1)
                containers.append({"name": name.strip(), "status": status_str.strip()})

    running_names = {c["name"] for c in containers}
    missing = [name for name in expected_containers if name not in running_names]
    res = {
        "reachable": True,
        "server_version": info_proc.stdout.strip(),
        "containers": containers,
        "missing_expected": missing,
        "all_expected_running": len(missing) == 0,
        "reused_healthy_cache": False,
    }
    if res["all_expected_running"] and cache_ttl_seconds > 0:
        _PREFLIGHT_CACHE[cache_key] = (now_mono, dict(res))
    return res


def run_docker_fault_experiment(
    spec: DockerFaultSpec,
    *,
    execute_live: bool = False,
) -> dict[str, Any]:
    """Run or dry-run a Docker fault injection experiment with guaranteed teardown.

    Defaults to execute_live=False so no production/local containers are
    mutated without explicit operator approval.
    """
    docker_bin = shutil.which("docker")
    target = spec.container_name or spec.service

    command_map = {
        "container_restart": ["docker", "restart", target],
        "cpu_pressure": ["docker", "exec", target, "stress-ng", "--cpu", "2", "--timeout", f"{spec.duration_seconds}s"],
        "mem_pressure": ["docker", "exec", target, "stress-ng", "--vm", "1", "--timeout", f"{spec.duration_seconds}s"],
        "latency_spike": ["docker", "exec", target, "tc", "qdisc", "add", "dev", "eth0", "root", "netem", "delay", f"{int(spec.intensity * 200)}ms"],
        "packet_loss": ["docker", "exec", target, "tc", "qdisc", "add", "dev", "eth0", "root", "netem", "loss", f"{int(spec.intensity * 10)}%"],
    }
    teardown_map = {
        "cpu_pressure": ["docker", "exec", target, "pkill", "-f", "stress-ng"],
        "mem_pressure": ["docker", "exec", target, "pkill", "-f", "stress-ng"],
        "latency_spike": ["docker", "exec", target, "tc", "qdisc", "del", "dev", "eth0", "root"],
        "packet_loss": ["docker", "exec", target, "tc", "qdisc", "del", "dev", "eth0", "root"],
    }
    cmd = command_map.get(spec.fault_type, ["docker", "ps"])
    teardown_cmd = teardown_map.get(spec.fault_type)

    if not execute_live or docker_bin is None:
        return {
            "executed": False,
            "mode": "dry_run" if not execute_live else "docker_unavailable",
            "service": spec.service,
            "fault_type": spec.fault_type,
            "planned_command": cmd,
            "planned_teardown_command": teardown_cmd,
            "teardown_executed": False,
        }

    proc_returncode = -1
    proc_stdout = ""
    proc_stderr = ""
    teardown_executed = False
    teardown_returncode: int | None = None
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
        proc_returncode = proc.returncode
        proc_stdout = proc.stdout[:500]
        proc_stderr = proc.stderr[:500]
    finally:
        if teardown_cmd is not None:
            td = subprocess.run(teardown_cmd, capture_output=True, text=True, timeout=30, check=False)
            teardown_executed = True
            teardown_returncode = td.returncode

    return {
        "executed": proc_returncode == 0,
        "mode": "live_docker",
        "service": spec.service,
        "fault_type": spec.fault_type,
        "returncode": proc_returncode,
        "stdout": proc_stdout,
        "stderr": proc_stderr,
        "planned_teardown_command": teardown_cmd,
        "teardown_executed": teardown_executed,
        "teardown_returncode": teardown_returncode,
    }


def _sanitize_json_value(val: Any) -> Any:
    """Convert non-finite floats (NaN/inf) to None for strict RFC-8259 JSON (allow_nan=False)."""
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, dict):
        return {k: _sanitize_json_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_sanitize_json_value(v) for v in val]
    return val


def load_isolated_episode_store(
    episode_store_path: str | Path,
    *,
    required_metrics: tuple[str, ...] = ("cpu", "mem", "latency_p99", "error_rate", "queue_depth"),
) -> list[dict[str, Any]]:
    """Load JSONL isolated episode records, restoring None masked metrics to float('nan')."""
    records: list[dict[str, Any]] = []
    path = Path(episode_store_path)
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            for m in required_metrics:
                if m in rec and rec[m] is None:
                    rec[m] = float("nan")
            records.append(rec)
    return records


def validate_episode_isolation_from_forecasting(
    episode_records: list[dict[str, Any]],
    observational_episode_ids: set[str] | list[str],
    *,
    observational_windows: list[dict[str, Any]] | None = None,
    washout_padding_s: float = DEFAULT_MIN_WASHOUT_SECONDS,
) -> dict[str, Any]:
    """Ensure dynamic intervention fault episodes never leak into observational forecasting splits by ID or time interval."""
    obs_set = set(observational_episode_ids)
    untagged = [
        rec.get("episode_id", "<unknown>")
        for rec in episode_records
        if rec.get("is_intervention_episode") is not True
    ]
    leaked = [
        rec.get("episode_id", "<unknown>")
        for rec in episode_records
        if rec.get("episode_id") in obs_set
    ]
    interval_overlaps: list[dict[str, Any]] = []
    for rec in episode_records:
        rec_start = rec.get("window_start_s")
        rec_end = rec.get("window_end_s")
        rec_service = rec.get("service")
        if rec_start is None or rec_end is None:
            continue
        for obs in observational_windows or []:
            if obs.get("service") and rec_service and obs.get("service") != rec_service:
                continue
            obs_start = obs.get("window_start_s")
            obs_end = obs.get("window_end_s")
            if obs_start is None or obs_end is None:
                continue
            if (float(rec_start) - washout_padding_s) < float(obs_end) and float(obs_start) < (
                float(rec_end) + washout_padding_s
            ):
                interval_overlaps.append(
                    {
                        "episode_id": rec.get("episode_id"),
                        "service": rec_service,
                        "obs_window": obs,
                    }
                )

    return {
        "isolated": len(untagged) == 0 and len(leaked) == 0 and len(interval_overlaps) == 0,
        "untagged_episode_ids": untagged,
        "leaked_episode_ids": leaked,
        "interval_overlaps": interval_overlaps,
    }


def _normalize_scrape_window(
    raw: dict[str, Any] | None,
    *,
    episode_id: str,
    phase: str,
    spec: DockerFaultSpec,
    window_start_s: float,
    action_time_s: float,
    window_end_s: float,
    required_metrics: tuple[str, ...] = ("cpu", "mem", "latency_p99", "error_rate", "queue_depth"),
) -> dict[str, Any]:
    """Preserve missingness (NaN + obs_mask=0) on dropped scrapes and tag intervention metadata."""
    if raw is None:
        out: dict[str, Any] = {
            m: float("nan") for m in required_metrics
        }
        out["obs_mask"] = {m: 0 for m in required_metrics}
        out["scrape_ok"] = False
    else:
        out = dict(raw)
        obs_mask = dict(out.get("obs_mask") or {})
        for m in required_metrics:
            val = out.get(m)
            if val is None or (isinstance(val, float) and not math.isfinite(val)):
                out[m] = float("nan")
                obs_mask[m] = 0
            else:
                obs_mask.setdefault(m, 1)
        out["obs_mask"] = obs_mask
        out.setdefault("scrape_ok", any(v == 1 for v in obs_mask.values()))

    out.update(
        {
            "episode_id": episode_id,
            "is_intervention_episode": True,
            "phase": phase,
            "service": spec.service,
            "fault_type": spec.fault_type,
            "window_start_s": window_start_s,
            "action_time_s": action_time_s,
            "window_end_s": window_end_s,
        }
    )
    return out


def run_controlled_fault_batch(
    specs: list[DockerFaultSpec],
    *,
    execute_live: bool = False,
    eval_verified: bool = False,
    capture_telemetry_fn: Any = None,
    min_washout_seconds: float = DEFAULT_MIN_WASHOUT_SECONDS,
    sleep_fn: Any = time.sleep,
    steady_state_check_fn: Any = None,
    episode_store_path: str | Path | None = None,
    now_fn: Any = time.time,
) -> dict[str, Any]:
    """Run a bounded batch of isolated fault cases with washout cooldown and missingness preservation.

    Fail-closed: live execution is enabled ONLY when both execute_live and eval_verified are True.
    """
    live_allowed = bool(execute_live and eval_verified)
    cases: list[dict[str, Any]] = []
    isolated_records: list[dict[str, Any]] = []

    for idx, spec in enumerate(specs):
        washout_enforced = 0.0
        if idx > 0 and min_washout_seconds > 0:
            if live_allowed:
                sleep_fn(min_washout_seconds)
                washout_enforced = float(min_washout_seconds)
            if steady_state_check_fn is not None and not bool(steady_state_check_fn(spec)):
                cases.append(
                    {
                        "episode_id": f"{spec.service}:{spec.fault_type}:{idx}",
                        "service": spec.service,
                        "fault_type": spec.fault_type,
                        "skipped_unsteady": True,
                        "washout_seconds_enforced": washout_enforced,
                    }
                )
                continue

        episode_id = f"{spec.service}:{spec.fault_type}:{idx}"
        window_start_s = float(now_fn())
        raw_pre = capture_telemetry_fn(spec, "pre_fault") if capture_telemetry_fn is not None else {}
        action_time_s = float(now_fn())
        exec_res = run_docker_fault_experiment(spec, execute_live=live_allowed)
        raw_fault = capture_telemetry_fn(spec, "fault_window") if capture_telemetry_fn is not None else {}
        raw_post = capture_telemetry_fn(spec, "post_intervention") if capture_telemetry_fn is not None else {}
        window_end_s = float(now_fn())

        pre_fault = _normalize_scrape_window(
            raw_pre,
            episode_id=episode_id,
            phase="pre_fault",
            spec=spec,
            window_start_s=window_start_s,
            action_time_s=action_time_s,
            window_end_s=window_end_s,
        )
        fault_window = _normalize_scrape_window(
            raw_fault,
            episode_id=episode_id,
            phase="fault_window",
            spec=spec,
            window_start_s=window_start_s,
            action_time_s=action_time_s,
            window_end_s=window_end_s,
        )
        post_intervention = _normalize_scrape_window(
            raw_post,
            episode_id=episode_id,
            phase="post_intervention",
            spec=spec,
            window_start_s=window_start_s,
            action_time_s=action_time_s,
            window_end_s=window_end_s,
        )
        isolated_records.extend([pre_fault, fault_window, post_intervention])

        cases.append(
            {
                "episode_id": episode_id,
                "is_intervention_episode": True,
                "service": spec.service,
                "fault_type": spec.fault_type,
                "container_name": spec.container_name,
                "washout_seconds_enforced": washout_enforced,
                "washout_seconds_planned": float(min_washout_seconds) if idx > 0 else 0.0,
                "pre_fault": pre_fault,
                "fault_window": fault_window,
                "post_intervention": post_intervention,
                "execution": exec_res,
            }
        )

    if episode_store_path is not None:
        store_path = Path(episode_store_path)
        store_path.parent.mkdir(parents=True, exist_ok=True)
        with store_path.open("a", encoding="utf-8") as fh:
            for rec in isolated_records:
                fh.write(json.dumps(_sanitize_json_value(rec), allow_nan=False) + "\n")

    return {
        "batch_executed_live": live_allowed,
        "case_count": len(cases),
        "cases": cases,
        "isolated_records": isolated_records,
    }


@dataclass(frozen=True)
class KubernetesStagingSpec:
    """Ephemeral Kubernetes staging harness spec (Kind/Minikube chaos & Helm probes)."""

    service: str
    namespace: str = "staging"
    fault_type: str = "pod_crash_loop"  # pod_crash_loop | image_pull_backoff | network_policy_block | helm_rollback | probe_patch
    cluster_provider: str = "kind"  # kind | minikube
    helm_release: str | None = None


def run_k8s_staging_experiment(
    spec: KubernetesStagingSpec,
    *,
    execute_live: bool = False,
) -> dict[str, Any]:
    """Run or dry-run a Kubernetes staging validation experiment.

    Defaults to execute_live=False so no cluster resources are mutated without
    explicit operator approval.
    """
    kubectl_bin = shutil.which("kubectl")
    release = spec.helm_release or spec.service
    command_map = {
        "pod_crash_loop": [
            "kubectl", "set", "env", f"deployment/{spec.service}",
            "-n", spec.namespace, "CAUSALTWIN_CHAOS_EXIT=1",
        ],
        "image_pull_backoff": [
            "kubectl", "set", "image", f"deployment/{spec.service}",
            f"{spec.service}=invalid-registry.local/broken:nonexistent", "-n", spec.namespace,
        ],
        "network_policy_block": [
            "kubectl", "apply", "-n", spec.namespace, "-f", "-",
        ],
        "helm_rollback": [
            "helm", "rollback", release, "-n", spec.namespace,
        ],
        "probe_patch": [
            "kubectl", "patch", f"deployment/{spec.service}", "-n", spec.namespace,
            "--type=strategic", "-p", '{"spec":{"template":{"spec":{"containers":[{"name":"' + spec.service + '","startupProbe":{"httpGet":{"path":"/healthz","port":8080}}}]}}}}',
        ],
    }
    cmd = command_map.get(spec.fault_type, ["kubectl", "get", "pods", "-n", spec.namespace])

    if not execute_live or kubectl_bin is None:
        return {
            "executed": False,
            "mode": "dry_run" if not execute_live else "kubectl_unavailable",
            "cluster_provider": spec.cluster_provider,
            "namespace": spec.namespace,
            "service": spec.service,
            "fault_type": spec.fault_type,
            "planned_command": cmd,
        }

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
    return {
        "executed": proc.returncode == 0,
        "mode": f"live_{spec.cluster_provider}",
        "namespace": spec.namespace,
        "service": spec.service,
        "fault_type": spec.fault_type,
        "returncode": proc.returncode,
        "stdout": proc.stdout[:500],
        "stderr": proc.stderr[:500],
    }


# ---------------------------------------------------------------------------
# Phase 5 — Candidate Intervention Experimental Verification on Docker Testbed
# ---------------------------------------------------------------------------

REQUIRED_EXPERIMENT_METRICS: tuple[str, ...] = (
    "latency_p99_ms",
    "cpu_pct",
    "memory_pct",
    "error_rate_ratio",
    "throughput_rps",
)


def _validate_metric_snapshot(
    snapshot: dict[str, Any] | None,
    required_metrics: tuple[str, ...] = REQUIRED_EXPERIMENT_METRICS,
) -> tuple[bool, list[str], dict[str, float]]:
    if not isinstance(snapshot, dict) or not snapshot:
        return False, list(required_metrics), {}
    missing: list[str] = []
    cleaned: dict[str, float] = {}
    for m in required_metrics:
        val = snapshot.get(m)
        if val is None or isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            missing.append(m)
        else:
            cleaned[m] = float(val)
    return len(missing) == 0, missing, cleaned


def run_candidate_intervention_experiment(
    validation_outcome: Any,
    *,
    test_case_id: str,
    service: str,
    execute_live: bool = False,
    num_trials: int = 1,
    baseline_probe_fn: Any = None,
    apply_intervention_fn: Any = None,
    post_probe_fn: Any = None,
    restore_environment_fn: Any = None,
    reproducibility_store_path: str | Path | None = None,
    consistency_max_rel_std: float = 0.35,
) -> dict[str, Any]:
    """Execute or evaluate a validated candidate intervention in an isolated testbed environment.

    Guarantees:
    - Never executes candidates that failed safety/feasibility validation.
    - Never claims ``MEASURED`` unless actual baseline and post-intervention measurements
      are collected, complete, finite, and associated with the matching ``candidate_id`` and ``test_case_id``.
    - Always runs environment restoration (rollback) after each trial in a ``finally`` block.
    - Supports repeated independent trials and verifies cross-trial directional/magnitude consistency.
    - Persists experiment records to JSONL when ``reproducibility_store_path`` is provided.
    """
    from datetime import datetime, timezone
    import uuid
    from config.logging import traced_span
    from transformer.schemas import CandidateLifecycleStatus

    cand = validation_outcome.candidate
    cid = cand.candidate_id
    started_iso = datetime.now(timezone.utc).isoformat()

    with traced_span(
        "validation.candidate_experiment",
        test_case_id=test_case_id,
        candidate_id=cid,
        service=service,
        execute_live=execute_live,
        num_trials=num_trials,
    ) as span:
        if not validation_outcome.valid or not validation_outcome.safe_to_test:
            return {
                "candidate_id": cid,
                "test_case_id": test_case_id,
                "service": service,
                "status": CandidateLifecycleStatus.VALIDATION_FAILED.value,
                "failed": True,
                "failure_reason": "CANDIDATE_NOT_SAFE_TO_TEST",
                "experiment_ids": [],
                "trials": [],
                "baseline_metrics": None,
                "post_metrics": None,
                "measured_deltas": None,
                "rollback_restored": True,
                "started_at": started_iso,
                "completed_at": datetime.now(timezone.utc).isoformat(),
            }

        if int(num_trials) < 1:
            raise ValueError("num_trials must be >= 1")

        # Determine if testbed probes are available
        has_custom_probes = (
            baseline_probe_fn is not None
            and apply_intervention_fn is not None
            and post_probe_fn is not None
        )
        if not has_custom_probes:
            if not execute_live:
                return {
                    "candidate_id": cid,
                    "test_case_id": test_case_id,
                    "service": service,
                    "status": CandidateLifecycleStatus.UNVERIFIED.value,
                    "failed": False,
                    "failure_reason": "TESTBED_DRY_RUN_ONLY",
                    "experiment_ids": [],
                    "trials": [],
                    "baseline_metrics": None,
                    "post_metrics": None,
                    "measured_deltas": None,
                    "rollback_restored": True,
                    "started_at": started_iso,
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                }
            preflight = preflight_docker_testbed(expected_containers=(service,))
            if not preflight.get("reachable") or not preflight.get("all_expected_running"):
                return {
                    "candidate_id": cid,
                    "test_case_id": test_case_id,
                    "service": service,
                    "status": CandidateLifecycleStatus.UNVERIFIED.value,
                    "failed": False,
                    "failure_reason": "TESTBED_UNAVAILABLE:" + str(preflight.get("reason") or "missing_container"),
                    "experiment_ids": [],
                    "trials": [],
                    "baseline_metrics": None,
                    "post_metrics": None,
                    "measured_deltas": None,
                    "rollback_restored": True,
                    "started_at": started_iso,
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                }

        required_metrics = tuple(
            cand.validation_plan.get("required_metrics") or REQUIRED_EXPERIMENT_METRICS
        )

        trial_records: list[dict[str, Any]] = []
        experiment_ids: list[str] = []
        all_rollback_ok = True
        failure_reason: str | None = None

        for trial_idx in range(int(num_trials)):
            exp_id = f"exp_{test_case_id}_{cid}_t{trial_idx + 1}_{uuid.uuid4().hex[:6]}"
            experiment_ids.append(exp_id)
            trial_start = datetime.now(timezone.utc).isoformat()
            rollback_ok = False
            trial_failed = False
            trial_reason: str | None = None
            base_clean: dict[str, float] = {}
            post_clean: dict[str, float] = {}
            trial_deltas: dict[str, float] = {}

            try:
                # 1. Record baseline measurements
                raw_base = baseline_probe_fn(cand, trial_idx) if baseline_probe_fn is not None else None
                if not isinstance(raw_base, dict) or not raw_base:
                    trial_failed = True
                    trial_reason = "BASELINE_UNAVAILABLE"
                else:
                    # Check association metadata if present
                    if raw_base.get("candidate_id") and raw_base["candidate_id"] != cid:
                        trial_failed = True
                        trial_reason = f"MISMATCHED_EXPERIMENT_ASSOCIATION:baseline candidate_id={raw_base['candidate_id']} != {cid}"
                    elif raw_base.get("test_case_id") and raw_base["test_case_id"] != test_case_id:
                        trial_failed = True
                        trial_reason = f"MISMATCHED_EXPERIMENT_ASSOCIATION:baseline test_case_id={raw_base['test_case_id']} != {test_case_id}"
                    else:
                        ok_b, miss_b, base_clean = _validate_metric_snapshot(raw_base, required_metrics)
                        if not ok_b:
                            trial_failed = True
                            trial_reason = "INCOMPLETE_MEASUREMENTS:baseline_missing_" + ",".join(miss_b)

                # 2. Apply intervention in isolated test environment
                if not trial_failed:
                    try:
                        apply_res = (
                            apply_intervention_fn(cand, trial_idx)
                            if apply_intervention_fn is not None
                            else {"applied": False}
                        )
                    except Exception as exc:
                        apply_res = {"applied": False, "error": str(exc)}

                    if not isinstance(apply_res, dict) or apply_res.get("applied") is not True:
                        trial_failed = True
                        trial_reason = "INTERVENTION_EXECUTION_FAILED:" + str(
                            (apply_res or {}).get("error") or "apply_returned_false"
                        )
                    elif apply_res.get("candidate_id") and apply_res["candidate_id"] != cid:
                        trial_failed = True
                        trial_reason = f"MISMATCHED_EXPERIMENT_ASSOCIATION:apply candidate_id={apply_res['candidate_id']} != {cid}"

                # 3. Collect post-intervention measurements
                if not trial_failed:
                    raw_post = post_probe_fn(cand, trial_idx) if post_probe_fn is not None else None
                    if not isinstance(raw_post, dict) or not raw_post:
                        trial_failed = True
                        trial_reason = "POST_MEASUREMENTS_UNAVAILABLE"
                    elif raw_post.get("candidate_id") and raw_post["candidate_id"] != cid:
                        trial_failed = True
                        trial_reason = f"MISMATCHED_EXPERIMENT_ASSOCIATION:post candidate_id={raw_post['candidate_id']} != {cid}"
                    elif raw_post.get("test_case_id") and raw_post["test_case_id"] != test_case_id:
                        trial_failed = True
                        trial_reason = f"MISMATCHED_EXPERIMENT_ASSOCIATION:post test_case_id={raw_post['test_case_id']} != {test_case_id}"
                    else:
                        ok_p, miss_p, post_clean = _validate_metric_snapshot(raw_post, required_metrics)
                        if not ok_p:
                            trial_failed = True
                            trial_reason = "INCOMPLETE_MEASUREMENTS:post_missing_" + ",".join(miss_p)
                        else:
                            trial_deltas = {
                                m: round(post_clean[m] - base_clean[m], 6)
                                for m in required_metrics
                            }
            finally:
                # 4. Always restore original environment after testing
                if restore_environment_fn is not None:
                    try:
                        rb_res = restore_environment_fn(cand, trial_idx)
                        rollback_ok = bool(
                            rb_res is True
                            or (isinstance(rb_res, dict) and rb_res.get("restored") is True)
                        )
                    except Exception:
                        rollback_ok = False
                else:
                    rollback_ok = True

                if not rollback_ok:
                    all_rollback_ok = False
                    trial_failed = True
                    trial_reason = trial_reason or "ROLLBACK_RESTORATION_FAILED"

            if trial_failed and failure_reason is None:
                failure_reason = trial_reason

            trial_records.append(
                {
                    "experiment_id": exp_id,
                    "trial_index": trial_idx + 1,
                    "candidate_id": cid,
                    "test_case_id": test_case_id,
                    "service": service,
                    "configuration": dict(cand.intervention_parameters),
                    "baseline_metrics": base_clean or None,
                    "post_metrics": post_clean or None,
                    "measured_deltas": trial_deltas or None,
                    "rollback_restored": rollback_ok,
                    "failed": trial_failed,
                    "failure_reason": trial_reason,
                    "started_at": trial_start,
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                }
            )

        # 5. Check repeated-trial consistency if multiple trials ran and succeeded
        if failure_reason is None and len(trial_records) > 1:
            for m in required_metrics:
                vals = [float(t["measured_deltas"][m]) for t in trial_records if t["measured_deltas"]]
                # Check if sign flips between strong effects or variance is excessive
                mean_val = sum(vals) / len(vals)
                variance = sum((v - mean_val) ** 2 for v in vals) / len(vals)
                std_val = math.sqrt(variance)
                # Also check sign reversal on primary latency metric
                if m == "latency_p99_ms" and any(v < -1.0 for v in vals) and any(v > 1.0 for v in vals):
                    failure_reason = "INCONSISTENT_REPEATED_TRIALS:latency_p99_ms direction reversed across trials"
                    break
                if abs(mean_val) > 1e-3 and (std_val / abs(mean_val)) > float(consistency_max_rel_std):
                    failure_reason = (
                        f"INCONSISTENT_REPEATED_TRIALS:{m} relative_std={std_val / abs(mean_val):.3f}>{consistency_max_rel_std}"
                    )
                    break

        if failure_reason is not None or not all_rollback_ok:
            final_status = CandidateLifecycleStatus.EXPERIMENT_FAILED.value
            agg_base = None
            agg_post = None
            agg_deltas = None
            failed_flag = True
        else:
            final_status = CandidateLifecycleStatus.MEASURED.value
            failed_flag = False
            n_t = len(trial_records)
            agg_base = {
                m: round(sum(float(t["baseline_metrics"][m]) for t in trial_records) / n_t, 6)
                for m in required_metrics
            }
            agg_post = {
                m: round(sum(float(t["post_metrics"][m]) for t in trial_records) / n_t, 6)
                for m in required_metrics
            }
            agg_deltas = {
                m: round(agg_post[m] - agg_base[m], 6)
                for m in required_metrics
            }

        record = {
            "candidate_id": cid,
            "test_case_id": test_case_id,
            "service": service,
            "intervention_name": cand.intervention_name,
            "configuration": dict(cand.intervention_parameters),
            "status": final_status,
            "failed": failed_flag,
            "failure_reason": failure_reason,
            "experiment_ids": experiment_ids,
            "num_trials": len(trial_records),
            "trials": trial_records,
            "baseline_metrics": agg_base,
            "post_metrics": agg_post,
            "measured_deltas": agg_deltas,
            "rollback_restored": all_rollback_ok,
            "started_at": started_iso,
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }

        if reproducibility_store_path is not None:
            store_path = Path(reproducibility_store_path)
            store_path.parent.mkdir(parents=True, exist_ok=True)
            with store_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(_sanitize_json_value(record), allow_nan=False) + "\n")

        setter = getattr(span, "set_attribute", None)
        if callable(setter):
            setter("experiment_status", final_status)
            setter("experiment_ids", experiment_ids)
            setter("rollback_restored", all_rollback_ok)
            if failure_reason:
                setter("failure_reason", failure_reason)

        return record


def verify_candidates_on_docker_testbed(
    validation_outcomes: list[Any],
    *,
    test_case_id: str,
    service: str,
    execute_live: bool = False,
    num_trials: int = 1,
    baseline_probe_fn: Any = None,
    apply_intervention_fn: Any = None,
    post_probe_fn: Any = None,
    restore_environment_fn: Any = None,
    reproducibility_store_path: str | Path | None = None,
    shortlisted_candidate_ids: set[str] | list[str] | tuple[str, ...] | None = None,
) -> dict[str, dict[str, Any]]:
    """Run experimental verification across shortlisted, safe-to-test candidates and return records keyed by candidate_id."""
    from datetime import datetime, timezone
    from transformer.schemas import CandidateLifecycleStatus

    shortlist_set = (
        set(shortlisted_candidate_ids)
        if shortlisted_candidate_ids is not None
        else None
    )
    results: dict[str, dict[str, Any]] = {}
    for outcome in validation_outcomes:
        if not outcome.valid or not outcome.safe_to_test:
            continue
        cid = outcome.candidate_id
        if shortlist_set is not None and cid not in shortlist_set:
            now_iso = datetime.now(timezone.utc).isoformat()
            results[cid] = {
                "candidate_id": cid,
                "test_case_id": test_case_id,
                "service": service,
                "intervention_name": outcome.candidate.intervention_name,
                "configuration": dict(outcome.candidate.intervention_parameters),
                "status": CandidateLifecycleStatus.UNVERIFIED.value,
                "failed": False,
                "skipped_by_shortlist": True,
                "failure_reason": "NOT_SHORTLISTED_BY_PRELIMINARY_MCDA",
                "experiment_ids": [],
                "num_trials": 0,
                "trials": [],
                "baseline_metrics": None,
                "post_metrics": None,
                "measured_deltas": None,
                "rollback_restored": True,
                "started_at": now_iso,
                "completed_at": now_iso,
            }
            continue
        results[cid] = run_candidate_intervention_experiment(
            outcome,
            test_case_id=test_case_id,
            service=service,
            execute_live=execute_live,
            num_trials=num_trials,
            baseline_probe_fn=baseline_probe_fn,
            apply_intervention_fn=apply_intervention_fn,
            post_probe_fn=post_probe_fn,
            restore_environment_fn=restore_environment_fn,
            reproducibility_store_path=reproducibility_store_path,
        )
    return results

