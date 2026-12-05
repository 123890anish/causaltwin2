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


def preflight_docker_testbed(
    expected_containers: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Read-only check that Docker daemon is reachable and intended testbed containers are up."""
    docker_bin = shutil.which("docker")
    if docker_bin is None:
        return {"reachable": False, "reason": "docker binary not found", "containers": []}

    info_proc = subprocess.run(
        ["docker", "info", "--format", "{{.ServerVersion}}"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if info_proc.returncode != 0:
        return {
            "reachable": False,
            "reason": info_proc.stderr.strip()[:300] or "docker info failed",
            "containers": [],
        }

    ps_proc = subprocess.run(
        ["docker", "ps", "--format", "{{.Names}}\t{{.Status}}"],
        capture_output=True,
        text=True,
        timeout=15,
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
    return {
        "reachable": True,
        "server_version": info_proc.stdout.strip(),
        "containers": containers,
        "missing_expected": missing,
        "all_expected_running": len(missing) == 0,
    }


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
