"""Stage 9C: Controlled Intervention Dataset Generation, DiD Analysis & Readiness Gate."""

from __future__ import annotations

import hashlib
import json
import random
import re
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from validation.stage9_runner import (
    COMPOSE_FILE,
    DEFAULT_DOCKER_TIMEOUT_S,
    ContinuousWorkloadGenerator,
    _collect_docker_stats,
    _get_worker_container_ids,
    check_containers_healthy,
    collect_telemetry_window,
    reset_testbed,
    run_warmup_stability_gate,
)

VALIDATED_STAGE9B_THINK_TIME_S = 0.04
VALIDATED_STAGE9B_STEP_INTERVAL_S = 3.0
VALIDATED_STAGE9B_CPU_COL = "cpu_quota_util_interval_pct"

STAGE9C_INTERVENTIONS = frozenset(
    {
        "replica_scaling",
        "cpu_limit_adjustment",
        "memory_limit_adjustment",
        "combined_cpu_replica",
        "no_action_control",
        "baseline_observation",
    }
)

PILOT_V1_CONCURRENCY = 1
PILOT_V1_OUTPUT_ROOT = Path("data/interventions/stage9c_pilot_v1")
FOLLOWUP_V1_OUTPUT_ROOT = Path("data/interventions/stage9c_followup_v1")
CALIBRATION_ALLOC_SEQUENCE_MB: tuple[int, ...] = (12, 18, 24, 28)
MEMORY_CALIBRATION_STOP_THRESHOLDS: dict[str, float] = {
    "max_mem_mb": 86.0,
    "max_error_pct": 0.0,
    "max_ooms": 0,
    "max_restarts": 0,
}
PILOT_TRAINING_RESTRICTION = "Insufficient independent intervention evidence for model training"
PROTECTED_HISTORICAL_PREFIXES = (
    "data/interventions/stage9",
    "data/interventions/stage9b_exploratory",
    "data/interventions/stage9b_exploratory_interval",
    "data/interventions/stage9b_exploratory_interval_r2",
)

SIGN_CONVENTIONS: dict[str, str] = {
    "p50_ms": "negative_is_improvement (post - pre < 0 means latency decreased)",
    "p90_ms": "negative_is_improvement (post - pre < 0 means tail latency decreased)",
    "error_pct": "negative_is_improvement (post - pre < 0 means error rate decreased)",
    "rps": "positive_is_improvement (post - pre > 0 means throughput increased)",
    "cpu_quota_util_pct": "negative_is_relief (post - pre < 0 means quota pressure decreased)",
    "mem_mb": "positive_is_higher_footprint",
}

MODEL_INPUT_FEATURES = (
    "workload_concurrency",
    "initial_cpus",
    "initial_mem_mb",
    "initial_replicas",
    "pre_p50_ms",
    "pre_p90_ms",
    "pre_cpu_quota_util_pct",
    "pre_total_cpu_pct",
    "pre_mem_mb",
    "pre_error_pct",
    "pre_rps",
)

OUTCOME_TARGETS = (
    "post_p50_ms",
    "post_p90_ms",
    "delta_p50_ms",
    "delta_p90_ms",
    "delta_rps",
    "delta_error_pct",
    "delta_cpu_quota_util_pct",
    "recovery_time_s",
)

METRIC_UNITS: dict[str, str] = {
    "p50_ms": "milliseconds",
    "p90_ms": "milliseconds",
    "rps": "requests_per_second",
    "error_pct": "percent",
    "cpu_quota_util_pct": "percent_of_quota",
    "total_cpu_pct": "percent_of_one_host_core",
    "mem_mb": "megabytes",
    "recovery_time_s": "seconds",
}

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STAGE9B_REPORT = PROJECT_ROOT / "reports" / "stage9_intervention" / "stage9b_warmup_validation.md"


class Stage9BReadinessError(RuntimeError):
    """Raised when Stage 9C execution is blocked by the Stage 9B readiness gate."""


@dataclass(frozen=True)
class ExperimentSpec:
    scenario_id: str
    pair_id: str
    intervention_type: str
    concurrency: int
    init_cpus: float
    init_mem_mb: int
    params: dict[str, Any]
    query: str = ""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def check_stage9b_readiness_gate(report_path: Path = DEFAULT_STAGE9B_REPORT) -> tuple[bool, str]:
    """Verify Stage 9B report exists, is complete, and ends with an unambiguous GO decision."""
    if not report_path.exists():
        return False, f"missing_stage9b_report:{report_path.as_posix()}"

    text = report_path.read_text(encoding="utf-8", errors="replace")
    required_markers = (
        "ContinuousWorkloadGenerator",
        "Prometheus",
        "Warm-Up",
        "Automated",
        "Decision",
    )
    missing = [m for m in required_markers if m.lower() not in text.lower()]
    if missing:
        return False, f"incomplete_stage9b_report:missing={','.join(missing)}"

    # Extract explicit Decision / Final Decision / Recommendation lines (not casual "go" in prose)
    decision_lines = [
        line.strip()
        for line in text.splitlines()
        if re.search(r"(?:^|\b)(?:Final\s+Decision|Decision|Recommendation)(?:\*\*|`)?\s*:", line, flags=re.IGNORECASE)
    ]
    if not decision_lines:
        return False, "stage9b_missing_explicit_final_decision"

    final_line = decision_lines[-1]
    after_colon = final_line.split(":", 1)[1]
    m_ambig = re.search(r"\bGO\b.*\bNO-GO\b|\bNO-GO\b.*\bGO\b", after_colon, flags=re.IGNORECASE)
    if m_ambig:
        return False, "stage9b_ambiguous_final_decision"

    cleaned_val = re.sub(r"^[\s*`]+", "", after_colon)
    m_tok = re.match(
        r"^(?:STAGE\s*9B\s*:\s*)?(NO-GO|GO)(?:[\s*`]|$|\()",
        cleaned_val,
        flags=re.IGNORECASE,
    )
    if not m_tok:
        return False, "stage9b_malformed_final_decision"
    token = m_tok.group(1).upper()
    if token == "NO-GO":
        return False, "stage9b_status_is_NO_GO"
    return True, "stage9b_GO_verified"


def validate_experiment_config(
    *,
    intervention_type: str,
    concurrency: int,
    init_cpus: float,
    init_mem_mb: int,
    params: dict[str, Any],
) -> tuple[bool, str]:
    """Validate experiment configuration and reject unsafe or unsupported parameters."""
    if intervention_type not in STAGE9C_INTERVENTIONS:
        return False, f"unsupported_intervention:{intervention_type}"
    if not (1 <= int(concurrency) <= 64):
        return False, f"invalid_concurrency:{concurrency}"
    if not (0.1 <= float(init_cpus) <= 4.0):
        return False, f"invalid_init_cpus:{init_cpus}"
    if not (64 <= int(init_mem_mb) <= 2048):
        return False, f"invalid_init_mem_mb:{init_mem_mb}"

    if intervention_type in {"no_action_control", "baseline_observation"}:
        return True, "valid"

    if intervention_type == "replica_scaling":
        if "target_replicas" not in params:
            return False, "missing_param:target_replicas"
        tr = int(params["target_replicas"])
        if not (1 <= tr <= 8):
            return False, f"invalid_target_replicas:{tr}"
        return True, "valid"

    if intervention_type == "cpu_limit_adjustment":
        if "target_cpus" not in params:
            return False, "missing_param:target_cpus"
        tc = float(params["target_cpus"])
        if not (0.1 <= tc <= 4.0):
            return False, f"invalid_target_cpus:{tc}"
        return True, "valid"

    if intervention_type == "memory_limit_adjustment":
        if "target_mem_mb" not in params:
            return False, "missing_param:target_mem_mb"
        tm = int(params["target_mem_mb"])
        if not (64 <= tm <= 2048):
            return False, f"invalid_target_mem_mb:{tm}"
        alloc_mb = int(params.get("alloc_mb", 6))
        if not (1 <= alloc_mb <= 32):
            return False, f"unsafe_alloc_mb:{alloc_mb}"
        return True, "valid"

    if intervention_type == "combined_cpu_replica":
        if "target_replicas" not in params or "target_cpus" not in params:
            return False, "missing_param:target_replicas_or_target_cpus"
        tr = int(params["target_replicas"])
        tc = float(params["target_cpus"])
        if not (1 <= tr <= 8) or not (0.1 <= tc <= 4.0):
            return False, f"invalid_combined_params:replicas={tr},cpus={tc}"
        return True, "valid"

    return False, "unhandled_intervention"


def build_randomized_experiment_plan(
    specs: list[ExperimentSpec],
    *,
    seed: int = 9001,
) -> dict[str, Any]:
    """Randomize scenario execution order and treatment/control assignment within pairs."""
    rng = random.Random(seed)
    shuffled_specs = list(specs)
    rng.shuffle(shuffled_specs)

    plan: list[dict[str, Any]] = []
    seen_exp_ids: set[str] = set()
    seen_pair_ids: set[str] = set()
    exp_counter = 0

    for spec in shuffled_specs:
        if spec.pair_id in seen_pair_ids:
            raise ValueError(f"Duplicate pair_id in plan: {spec.pair_id}")
        seen_pair_ids.add(spec.pair_id)

        ok, reason = validate_experiment_config(
            intervention_type=spec.intervention_type,
            concurrency=spec.concurrency,
            init_cpus=spec.init_cpus,
            init_mem_mb=spec.init_mem_mb,
            params=spec.params,
        )
        if not ok:
            raise ValueError(f"Invalid spec {spec.scenario_id}: {reason}")

        arms = ["treatment", "control"]
        rng.shuffle(arms)
        for arm in arms:
            exp_counter += 1
            exp_id = f"exp9c_{exp_counter:03d}_{spec.pair_id}_{arm}"
            if exp_id in seen_exp_ids:
                raise ValueError(f"Duplicate experiment_id: {exp_id}")
            seen_exp_ids.add(exp_id)
            plan.append(
                {
                    "experiment_id": exp_id,
                    "scenario_id": spec.scenario_id,
                    "pair_id": spec.pair_id,
                    "treatment_assignment": arm,
                    "intervention_type": spec.intervention_type if arm == "treatment" else "no_action_control",
                    "intervention_parameters": dict(spec.params) if arm == "treatment" else {},
                    "concurrency": spec.concurrency,
                    "init_cpus": spec.init_cpus,
                    "init_mem_mb": spec.init_mem_mb,
                    "query": spec.query,
                    "seed": seed,
                }
            )
    return {"seed": seed, "assignments": plan}


def build_stage9c_pilot_specs(concurrency: int = PILOT_V1_CONCURRENCY) -> list[ExperimentSpec]:
    """Return the 8 matched-pair specs (4 categories x 2 pairs) for the Stage 9C v1 pilot."""
    if int(concurrency) != PILOT_V1_CONCURRENCY:
        raise ValueError(f"Exploratory pilot requires concurrency=1, got {concurrency}")
    return [
        ExperimentSpec("pilot_rep_01", "pair_rep_01", "replica_scaling", 1, 0.5, 256, {"target_replicas": 2}),
        ExperimentSpec("pilot_rep_02", "pair_rep_02", "replica_scaling", 1, 0.5, 256, {"target_replicas": 2}),
        ExperimentSpec("pilot_cpu_01", "pair_cpu_01", "cpu_limit_adjustment", 1, 0.25, 256, {"target_cpus": 0.75}),
        ExperimentSpec("pilot_cpu_02", "pair_cpu_02", "cpu_limit_adjustment", 1, 0.25, 256, {"target_cpus": 0.75}),
        ExperimentSpec("pilot_mem_01", "pair_mem_01", "memory_limit_adjustment", 1, 0.5, 96, {"target_mem_mb": 256, "alloc_mb": 6}, "?alloc_mb=6"),
        ExperimentSpec("pilot_mem_02", "pair_mem_02", "memory_limit_adjustment", 1, 0.5, 96, {"target_mem_mb": 256, "alloc_mb": 6}, "?alloc_mb=6"),
        ExperimentSpec("pilot_comb_01", "pair_comb_01", "combined_cpu_replica", 1, 0.25, 256, {"target_replicas": 2, "target_cpus": 0.5}),
        ExperimentSpec("pilot_comb_02", "pair_comb_02", "combined_cpu_replica", 1, 0.25, 256, {"target_replicas": 2, "target_cpus": 0.5}),
    ]


def build_stage9c_pilot_plan(
    *,
    concurrency: int = PILOT_V1_CONCURRENCY,
    seed: int = 9001,
) -> dict[str, Any]:
    """Build the 17-run exploratory pilot plan: 1 baseline + 8 matched pairs (16 paired runs)."""
    specs = build_stage9c_pilot_specs(concurrency=concurrency)
    paired_plan = build_randomized_experiment_plan(specs, seed=seed)
    baseline_entry = {
        "experiment_id": "exp9c_000_baseline_01",
        "scenario_id": "pilot_baseline_01",
        "pair_id": "baseline_01",
        "treatment_assignment": "baseline",
        "intervention_type": "baseline_observation",
        "intervention_parameters": {},
        "concurrency": 1,
        "init_cpus": 0.5,
        "init_mem_mb": 256,
        "query": "",
        "seed": seed,
    }
    return {
        "seed": seed,
        "profile": "stage9c_pilot_v1",
        "concurrency": 1,
        "think_time_s": VALIDATED_STAGE9B_THINK_TIME_S,
        "step_interval_s": VALIDATED_STAGE9B_STEP_INTERVAL_S,
        "cpu_col": VALIDATED_STAGE9B_CPU_COL,
        "assignments": [baseline_entry, *paired_plan["assignments"]],
    }


def build_stage9c_followup_specs(concurrency: int = PILOT_V1_CONCURRENCY) -> list[ExperimentSpec]:
    """Return the 5 missing matched-pair specs (2 CPU, 2 combined, 1 replica) for follow-up v1."""
    if int(concurrency) != PILOT_V1_CONCURRENCY:
        raise ValueError(f"Exploratory follow-up requires concurrency=1, got {concurrency}")
    return [
        ExperimentSpec("fu_cpu_01", "pair_fu_cpu_01", "cpu_limit_adjustment", 1, 0.25, 256, {"target_cpus": 0.75}),
        ExperimentSpec("fu_cpu_02", "pair_fu_cpu_02", "cpu_limit_adjustment", 1, 0.25, 256, {"target_cpus": 0.75}),
        ExperimentSpec("fu_comb_01", "pair_fu_comb_01", "combined_cpu_replica", 1, 0.25, 256, {"target_replicas": 2, "target_cpus": 0.5}),
        ExperimentSpec("fu_comb_02", "pair_fu_comb_02", "combined_cpu_replica", 1, 0.25, 256, {"target_replicas": 2, "target_cpus": 0.5}),
        ExperimentSpec("fu_rep_01", "pair_fu_rep_01", "replica_scaling", 1, 0.5, 256, {"target_replicas": 2}),
    ]


def build_stage9c_followup_plan(
    *,
    concurrency: int = PILOT_V1_CONCURRENCY,
    seed: int = 9002,
) -> dict[str, Any]:
    """Build the 11-run core follow-up plan: 1 baseline + 5 missing matched pairs (10 paired runs)."""
    specs = build_stage9c_followup_specs(concurrency=concurrency)
    paired_plan = build_randomized_experiment_plan(specs, seed=seed)
    for item in paired_plan["assignments"]:
        item["experiment_id"] = item["experiment_id"].replace("exp9c_", "exp9c_fu_", 1)
    baseline_entry = {
        "experiment_id": "exp9c_fu_000_baseline_01",
        "scenario_id": "fu_baseline_01",
        "pair_id": "baseline_followup_01",
        "treatment_assignment": "baseline",
        "intervention_type": "baseline_observation",
        "intervention_parameters": {},
        "concurrency": 1,
        "init_cpus": 0.5,
        "init_mem_mb": 256,
        "query": "",
        "seed": seed,
    }
    assignments = [baseline_entry, *paired_plan["assignments"]]
    return {
        "seed": seed,
        "profile": "stage9c_followup_v1",
        "output_root": str(FOLLOWUP_V1_OUTPUT_ROOT.as_posix()),
        "concurrency": 1,
        "think_time_s": VALIDATED_STAGE9B_THINK_TIME_S,
        "step_interval_s": VALIDATED_STAGE9B_STEP_INTERVAL_S,
        "cpu_col": VALIDATED_STAGE9B_CPU_COL,
        "initial_warmup_s": 15,
        "max_warmup_s": 150,
        "estimated_duration_min": {"expected": 22.5, "worst_case": 29.0},
        "assignments": assignments,
    }


def build_memory_calibration_plan() -> dict[str, Any]:
    """Return the bounded 12 -> 18 -> 24 -> 28 MB memory-calibration plan (read-only)."""
    return {
        "sequence_mb": list(CALIBRATION_ALLOC_SEQUENCE_MB),
        "container_mem_limit_mb": 96.0,
        "worker_max_alloc_mb": 32,
        "allocation_scope": "transient_request_local_bytearray",
        "concurrency": PILOT_V1_CONCURRENCY,
        "stop_thresholds": dict(MEMORY_CALIBRATION_STOP_THRESHOLDS),
    }


def build_stage9c_expansion_specs(concurrency: int = PILOT_V1_CONCURRENCY) -> list[ExperimentSpec]:
    """Return independent matched-pair specs addressing all 5 Step 3 category shortfalls.

    Covers:
    - Replica scaling 1 -> 2 (+2 pairs to reach >=3)
    - Replica scaling 2 -> 4 (+3 pairs to reach >=3)
    - CPU adjustment (+2 pairs to reach >=3)
    - Memory adjustment (+2 pairs to reach >=3)
    - Combined CPU + replica (+2 pairs to reach >=3)
    """
    return [
        # Replica scaling 1 -> 2
        ExperimentSpec("exp_rep12_01", "pair_exp_rep12_01", "replica_scaling", concurrency, 0.5, 256, {"target_replicas": 2}),
        ExperimentSpec("exp_rep12_02", "pair_exp_rep12_02", "replica_scaling", concurrency, 0.5, 256, {"target_replicas": 2}),
        # Replica scaling 2 -> 4
        ExperimentSpec("exp_rep24_01", "pair_exp_rep24_01", "replica_scaling", concurrency, 0.5, 256, {"target_replicas": 4}),
        ExperimentSpec("exp_rep24_02", "pair_exp_rep24_02", "replica_scaling", concurrency, 0.5, 256, {"target_replicas": 4}),
        ExperimentSpec("exp_rep24_03", "pair_exp_rep24_03", "replica_scaling", concurrency, 0.5, 256, {"target_replicas": 4}),
        # CPU limit adjustment
        ExperimentSpec("exp_cpu_01", "pair_exp_cpu_01", "cpu_limit_adjustment", concurrency, 0.25, 256, {"target_cpus": 0.75}),
        ExperimentSpec("exp_cpu_02", "pair_exp_cpu_02", "cpu_limit_adjustment", concurrency, 0.25, 256, {"target_cpus": 0.75}),
        # Memory limit adjustment
        ExperimentSpec("exp_mem_01", "pair_exp_mem_01", "memory_limit_adjustment", concurrency, 0.5, 96, {"target_mem_mb": 256, "alloc_mb": 6}, "?alloc_mb=6"),
        ExperimentSpec("exp_mem_02", "pair_exp_mem_02", "memory_limit_adjustment", concurrency, 0.5, 96, {"target_mem_mb": 256, "alloc_mb": 6}, "?alloc_mb=6"),
        # Combined CPU + replica
        ExperimentSpec("exp_comb_01", "pair_exp_comb_01", "combined_cpu_replica", concurrency, 0.25, 256, {"target_replicas": 2, "target_cpus": 0.5}),
        ExperimentSpec("exp_comb_02", "pair_exp_comb_02", "combined_cpu_replica", concurrency, 0.25, 256, {"target_replicas": 2, "target_cpus": 0.5}),
    ]


def build_stage9c_expansion_plan(
    *,
    concurrency: int = PILOT_V1_CONCURRENCY,
    seed: int = 9003,
) -> dict[str, Any]:
    """Build randomized treatment/control experiment plan for collecting Step 3 independent pairs."""
    specs = build_stage9c_expansion_specs(concurrency=concurrency)
    paired_plan = build_randomized_experiment_plan(specs, seed=seed)
    return {
        "seed": seed,
        "profile": "stage9c_expansion_v1",
        "concurrency": int(concurrency),
        "think_time_s": VALIDATED_STAGE9B_THINK_TIME_S,
        "step_interval_s": VALIDATED_STAGE9B_STEP_INTERVAL_S,
        "cpu_col": VALIDATED_STAGE9B_CPU_COL,
        "assignments": paired_plan["assignments"],
    }


def export_stage9c_intervention_pairs(
    dataset_roots: list[str | Path],
    *,
    step_interval_s: float = VALIDATED_STAGE9B_STEP_INTERVAL_S,
) -> list[dict[str, Any]]:
    """Export independent treatment/control pairs in the canonical Step 2 dataset schema."""
    from chronous.counterfactual_dataset import load_stage9c_intervention_pairs

    pairs = load_stage9c_intervention_pairs(dataset_roots, step_interval_s=step_interval_s)
    return [p.to_dict() for p in pairs]


def check_host_memory_safety(min_available_mb: float = 1024.0) -> tuple[bool, float]:
    """Verify host has sufficient free RAM before launching an experiment (fail closed)."""
    try:
        import psutil

        avail_mb = float(psutil.virtual_memory().available) / (1024.0 * 1024.0)
        if np.isnan(avail_mb) or np.isinf(avail_mb) or avail_mb < 0.0:
            return False, -1.0
        return (avail_mb >= min_available_mb), round(avail_mb, 2)
    except Exception:
        return False, -1.0


def inspect_oom_and_restarts(
    container_ids: list[str],
    timeout_s: float = DEFAULT_DOCKER_TIMEOUT_S,
) -> tuple[int, int]:
    """Return (oom_events, total_restarts) across all given container IDs."""
    if not container_ids:
        return 0, 0
    try:
        proc = subprocess.run(
            ["docker", "inspect", "--format", "{{.State.OOMKilled}}|{{.RestartCount}}", *container_ids],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return -1, -1
    if proc.returncode != 0:
        return -1, -1
    ooms = 0
    restarts = 0
    for line in proc.stdout.splitlines():
        if "|" not in line:
            continue
        oom_s, r_s = line.strip().split("|", 1)
        if oom_s.strip().lower() == "true":
            ooms += 1
        restarts += int(r_s or 0)
    return ooms, restarts


def apply_stage9c_intervention(
    intervention_type: str,
    params: dict[str, Any],
    *,
    init_cpus: float,
    init_mem_mb: int,
    timeout_s: float = DEFAULT_DOCKER_TIMEOUT_S,
) -> tuple[bool, str, dict[str, Any]]:
    """Execute allowlisted Stage 9C intervention and inspect all resulting replicas."""
    if intervention_type not in STAGE9C_INTERVENTIONS:
        return False, f"disallowed_intervention:{intervention_type}", {}
    if intervention_type in {"no_action_control", "baseline_observation"}:
        cids = _get_worker_container_ids()
        dstats = _collect_docker_stats(cids)
        h_ok, h_msg = check_containers_healthy(cids, timeout_s=timeout_s)
        if not h_ok:
            return False, f"control_unhealthy:{h_msg}", dstats
        return True, ("baseline_no_action" if intervention_type == "baseline_observation" else "control_no_action"), dstats

    try:
        if intervention_type in {"replica_scaling", "combined_cpu_replica"}:
            target_r = int(params["target_replicas"])
            target_cpu = float(params.get("target_cpus", init_cpus))
            proc = subprocess.run(
                ["docker", "compose", "-f", COMPOSE_FILE, "up", "-d", "--no-recreate", "--scale", f"worker-service={target_r}"],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            time.sleep(3.0)
            cids = _get_worker_container_ids()
            upd_rc = 0
            if cids:
                upd_proc = subprocess.run(
                    [
                        "docker", "update",
                        f"--cpus={target_cpu}",
                        f"--memory={init_mem_mb}m",
                        f"--memory-swap={init_mem_mb}m",
                        *cids,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
                upd_rc = upd_proc.returncode
            dstats = _collect_docker_stats(cids)
            h_ok, h_msg = check_containers_healthy(cids, timeout_s=timeout_s)
            ok = (
                proc.returncode == 0
                and upd_rc == 0
                and len(cids) == target_r
                and not dstats["limit_mismatch"]
                and abs(dstats["cpu_limit"] - target_cpu) < 0.05
                and h_ok
            )
            return ok, f"replicas={len(cids)}/{target_r};cpu={dstats['cpu_limit']}/{target_cpu};mismatch={dstats['limit_mismatch']};health={h_msg}", dstats

        cids = _get_worker_container_ids()
        if intervention_type == "cpu_limit_adjustment":
            target_cpu = float(params["target_cpus"])
            proc = subprocess.run(
                ["docker", "update", f"--cpus={target_cpu}", *cids],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            dstats = _collect_docker_stats(cids)
            h_ok, h_msg = check_containers_healthy(cids, timeout_s=timeout_s)
            ok = proc.returncode == 0 and not dstats["limit_mismatch"] and abs(dstats["cpu_limit"] - target_cpu) < 0.05 and h_ok
            return ok, f"cpu={dstats['cpu_limit']}/{target_cpu};health={h_msg}", dstats

        if intervention_type == "memory_limit_adjustment":
            target_mem = int(params["target_mem_mb"])
            proc = subprocess.run(
                ["docker", "update", f"--memory={target_mem}m", f"--memory-swap={target_mem}m", *cids],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            dstats = _collect_docker_stats(cids)
            h_ok, h_msg = check_containers_healthy(cids, timeout_s=timeout_s)
            ok = proc.returncode == 0 and not dstats["limit_mismatch"] and abs(dstats["mem_limit_mb"] - target_mem) < 5.0 and h_ok
            return ok, f"mem={dstats['mem_limit_mb']}/{target_mem};health={h_msg}", dstats
    except subprocess.TimeoutExpired:
        return False, "intervention_timeout", {}

    return False, "unhandled_intervention", {}


def validate_raw_telemetry(
    raw_df: pd.DataFrame,
    *,
    expected_step_interval_s: float = VALIDATED_STAGE9B_STEP_INTERVAL_S,
) -> tuple[bool, list[str]]:
    """Check raw telemetry for missing data, duplicate/gapped timestamps, bounds, and ordering."""
    reasons: list[str] = []
    if raw_df.empty:
        return False, ["empty_raw_telemetry"]
    if "phase" not in raw_df.columns:
        return False, ["missing_phase_column"]
    phases = set(raw_df["phase"].astype(str))
    if "pre_intervention" not in phases or "post_intervention" not in phases:
        reasons.append("missing_pre_or_post_phase")
    ts = pd.to_datetime(raw_df["timestamp"], format="ISO8601", utc=True)
    if not ts.is_monotonic_increasing:
        reasons.append("non_monotonic_timestamps")
    if ts.duplicated().any():
        reasons.append("duplicate_timestamps")
    for col in ("cpu_quota_util_pct", "total_cpu_pct", "mem_mb", "latency_p50_ms", "latency_p90_ms", "request_rate_rps"):
        if col not in raw_df.columns or raw_df[col].isna().any() or np.isinf(raw_df[col]).any():
            reasons.append(f"invalid_or_missing_{col}")

    max_gap_s = max(float(expected_step_interval_s) * 2.5, float(expected_step_interval_s) + 5.0)
    for phase_name in ("pre_intervention", "post_intervention"):
        p_df = raw_df[raw_df["phase"].astype(str) == phase_name]
        if len(p_df) <= 1:
            continue
        if "step_idx" in p_df.columns:
            steps = pd.to_numeric(p_df["step_idx"], errors="coerce")
            if not steps.isna().any() and (steps.diff().dropna() != 1).any():
                reasons.append(f"sampling_step_gap_{phase_name}")
        p_ts = pd.to_datetime(p_df["timestamp"], format="ISO8601", utc=True)
        if (p_ts.diff().dt.total_seconds().dropna() > max_gap_s).any():
            reasons.append(f"sampling_time_gap_{phase_name}")

    if "missing_samples" in raw_df.columns:
        if (pd.to_numeric(raw_df["missing_samples"], errors="coerce").fillna(1) > 0).any():
            reasons.append("nonzero_missing_samples")
    if "latency_p50_ms" in raw_df.columns and "latency_p90_ms" in raw_df.columns:
        p50 = pd.to_numeric(raw_df["latency_p50_ms"], errors="coerce")
        p90 = pd.to_numeric(raw_df["latency_p90_ms"], errors="coerce")
        if (p50 < 0).any():
            reasons.append("negative_latency_p50_ms")
        if (p90 < p50).any():
            reasons.append("unit_or_quantile_inversion_p90_lt_p50")
    if "error_rate_pct" in raw_df.columns:
        err_vals = pd.to_numeric(raw_df["error_rate_pct"], errors="coerce")
        if ((err_vals < 0) | (err_vals > 100)).any():
            reasons.append("error_rate_pct_out_of_0_100_bounds")
    if "limit_mismatch" in raw_df.columns:
        if raw_df["limit_mismatch"].astype(str).str.lower().isin({"true", "1"}).any():
            reasons.append("container_limit_mismatch")

    return (len(reasons) == 0), sorted(set(reasons))


def compute_paired_effects(outcomes_df: pd.DataFrame) -> pd.DataFrame:
    """Compute matched-pair Difference-in-Differences (DiD = delta_treat - delta_ctrl)."""
    rows: list[dict[str, Any]] = []
    if outcomes_df.empty:
        return pd.DataFrame(rows)

    for pair_id, grp in outcomes_df.groupby("pair_id", sort=False):
        valid_grp = grp[grp["experiment_validity"] == "valid"]
        treat = valid_grp[valid_grp["treatment_assignment"] == "treatment"]
        ctrl = valid_grp[valid_grp["treatment_assignment"] == "control"]
        if len(treat) != 1 or len(ctrl) != 1:
            continue
        t = treat.iloc[0]
        c = ctrl.iloc[0]
        iv_name = str(t["intervention_type"])
        effect_scope = "combined_intervention" if iv_name == "combined_cpu_replica" else "single_intervention"
        row: dict[str, Any] = {
            "pair_id": pair_id,
            "scenario_id": t["scenario_id"],
            "intervention_type": iv_name,
            "effect_scope": effect_scope,
            "workload_concurrency": int(t["workload_concurrency"]),
            "treatment_experiment_id": t["experiment_id"],
            "control_experiment_id": c["experiment_id"],
        }
        for cap_col in (
            "initial_per_replica_cpus",
            "initial_aggregate_cpus",
            "final_per_replica_cpus",
            "final_aggregate_cpus",
            "replica_delta",
            "per_replica_cpu_delta",
            "aggregate_cpu_delta",
        ):
            if cap_col in t and pd.notna(t[cap_col]):
                row[cap_col] = t[cap_col]
        for metric in ("p50_ms", "p90_ms", "rps", "error_pct", "cpu_quota_util_pct", "mem_mb"):
            t_pre = float(t[f"pre_{metric}"])
            t_post = float(t[f"post_{metric}"])
            c_pre = float(c[f"pre_{metric}"])
            c_post = float(c[f"post_{metric}"])
            t_delta = t_post - t_pre
            c_delta = c_post - c_pre
            row[f"treat_delta_{metric}"] = round(t_delta, 4)
            row[f"ctrl_delta_{metric}"] = round(c_delta, 4)
            row[f"did_{metric}"] = round(t_delta - c_delta, 4)
        rows.append(row)
    return pd.DataFrame(rows)


def split_stage9c_dataset(outcomes_df: pd.DataFrame, *, seed: int = 9001) -> pd.DataFrame:
    """Assign leakage-free train/val/test splits grouped by pair_id and scenario_family."""
    if outcomes_df.empty:
        return outcomes_df.copy()
    df = outcomes_df.copy()
    # Group by scenario_id (scenario family) so matched pairs & same-scenario trials stay together
    families = sorted(df["scenario_id"].unique().tolist())
    rng = random.Random(seed)
    rng.shuffle(families)
    n = len(families)
    n_train = max(1, int(round(0.6 * n)))
    n_val = max(0, int(round(0.2 * n)))
    fam_to_split: dict[str, str] = {}
    for idx, fam in enumerate(families):
        if idx < n_train:
            fam_to_split[fam] = "train"
        elif idx < n_train + n_val:
            fam_to_split[fam] = "val"
        else:
            fam_to_split[fam] = "test"
    df["split"] = df["scenario_id"].map(fam_to_split)
    return df


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_output_root_safe(
    output_root: Path,
    *,
    allow_overwrite: bool = False,
    check_raw: bool = True,
) -> None:
    """Protect historical Stage 9/9B datasets and prevent silent overwrites."""
    norm = output_root.as_posix().rstrip("/")
    for prot in PROTECTED_HISTORICAL_PREFIXES:
        if norm.endswith(prot) or f"/{prot}/" in f"/{norm}/":
            raise ValueError(f"Refusing to write into protected historical dataset directory: {output_root}")
    if not allow_overwrite:
        manifest_path = output_root / "processed" / "experiment_manifest.json"
        if manifest_path.exists():
            raise FileExistsError(f"Existing Stage 9C manifest protected from overwrite: {manifest_path}")
        if check_raw:
            raw_dir = output_root / "raw"
            if raw_dir.exists() and any(raw_dir.rglob("*.csv")):
                raise FileExistsError(f"Existing raw CSV telemetry protected from overwrite in: {raw_dir}")


def validate_dataset_for_training(dataset_root: Path) -> tuple[bool, str]:
    """Reject exploratory pilot or ineligible datasets from model training."""
    manifest_path = dataset_root / "processed" / "experiment_manifest.json"
    if not manifest_path.exists():
        return False, f"missing_manifest:{manifest_path.as_posix()}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("evidence_status") == "exploratory_pilot" or manifest.get("training_eligible") is not True:
        reason = manifest.get("training_restriction") or "training_eligible_is_false"
        return False, f"training_rejected:{reason}"
    outcomes_path = dataset_root / "processed" / "intervention_outcomes.parquet"
    if outcomes_path.exists():
        df = pd.read_parquet(outcomes_path)
        if not df.empty and "training_eligible" in df.columns and not df["training_eligible"].astype(bool).all():
            return False, "training_rejected:row_training_eligible_false"
    return True, "training_eligible_verified"


def build_stage9c_dataset(
    outcomes: list[dict[str, Any]],
    *,
    output_root: Path = Path("data/interventions/stage9c"),
    evidence_status: str = "validated_campaign",
    training_eligible: bool = True,
    training_restriction: str = "",
    campaign_profile: str = "",
    allow_overwrite: bool = False,
) -> dict[str, Any]:
    """Persist immutable processed Stage 9C artifacts and SHA-256 manifest."""
    assert_output_root_safe(output_root, allow_overwrite=allow_overwrite, check_raw=False)
    proc_dir = output_root / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)

    full_df = pd.DataFrame(outcomes)
    if not full_df.empty:
        full_df["evidence_status"] = evidence_status
        full_df["training_eligible"] = bool(training_eligible)
        full_df["training_restriction"] = training_restriction
        if campaign_profile:
            full_df["campaign_profile"] = campaign_profile

    valid_df = full_df[full_df["experiment_validity"] == "valid"].copy() if not full_df.empty else full_df.copy()
    paired_df = compute_paired_effects(valid_df)
    if not paired_df.empty:
        paired_df["evidence_status"] = evidence_status
        paired_df["training_eligible"] = bool(training_eligible)
        paired_df["training_restriction"] = training_restriction
        if campaign_profile:
            paired_df["campaign_profile"] = campaign_profile

    outcomes_parquet = proc_dir / "intervention_outcomes.parquet"
    outcomes_csv = proc_dir / "intervention_outcomes.csv"
    metadata_parquet = proc_dir / "intervention_metadata.parquet"
    paired_parquet = proc_dir / "paired_effects.parquet"
    manifest_path = proc_dir / "experiment_manifest.json"

    valid_df.to_parquet(outcomes_parquet, index=False)
    valid_df.to_csv(outcomes_csv, index=False)
    full_df.to_parquet(metadata_parquet, index=False)
    paired_df.to_parquet(paired_parquet, index=False)

    files_for_hash = [outcomes_parquet, outcomes_csv, metadata_parquet, paired_parquet]
    manifest = {
        "created_at": _utc_now(),
        "campaign_profile": campaign_profile or None,
        "evidence_status": evidence_status,
        "training_eligible": bool(training_eligible),
        "training_restriction": training_restriction,
        "total_experiments": int(len(full_df)),
        "valid_experiments": int(len(valid_df)),
        "invalid_experiments": int(len(full_df) - len(valid_df)),
        "paired_effects_count": int(len(paired_df)),
        "units": METRIC_UNITS,
        "sign_conventions": SIGN_CONVENTIONS,
        "input_features": list(MODEL_INPUT_FEATURES),
        "outcome_targets": list(OUTCOME_TARGETS),
        "file_hashes_sha256": {p.name: _sha256_file(p) for p in files_for_hash},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def run_stage9c_campaign(
    specs: list[ExperimentSpec],
    *,
    output_root: Path = Path("data/interventions/stage9c"),
    stage9b_report: Path = DEFAULT_STAGE9B_REPORT,
    seed: int = 9001,
    think_time_s: float = VALIDATED_STAGE9B_THINK_TIME_S,
    step_interval_s: float = VALIDATED_STAGE9B_STEP_INTERVAL_S,
    cpu_col: str = VALIDATED_STAGE9B_CPU_COL,
    docker_timeout_s: float = DEFAULT_DOCKER_TIMEOUT_S,
    pilot_mode: bool = False,
    followup_mode: bool = False,
    allow_overwrite: bool = False,
) -> dict[str, Any]:
    """Execute Stage 9C campaign ONLY if Stage 9B readiness gate is explicitly GO."""
    if pilot_mode and followup_mode:
        raise ValueError("pilot_mode and followup_mode are mutually exclusive")

    ready, reason = check_stage9b_readiness_gate(stage9b_report)
    if not ready:
        raise Stage9BReadinessError(f"Stage 9C blocked by Stage 9B readiness gate: {reason}")

    if think_time_s < 0.0:
        raise ValueError(f"Invalid think_time_s: {think_time_s}")
    if step_interval_s <= 0.0:
        raise ValueError(f"Invalid step_interval_s: {step_interval_s}")
    if cpu_col not in {"cpu_quota_util_interval_pct", "cpu_quota_util_pct"}:
        raise ValueError(f"Unsupported cpu_col: {cpu_col}")
    if docker_timeout_s <= 0.0:
        raise ValueError(f"Invalid docker_timeout_s: {docker_timeout_s}")

    if followup_mode:
        if output_root == Path("data/interventions/stage9c"):
            output_root = FOLLOWUP_V1_OUTPUT_ROOT
        elif output_root == PILOT_V1_OUTPUT_ROOT:
            raise ValueError(f"Refusing to write follow-up data into pilot directory: {output_root}")

    assert_output_root_safe(output_root, allow_overwrite=allow_overwrite)
    if pilot_mode:
        for s in specs:
            if int(s.concurrency) != PILOT_V1_CONCURRENCY:
                raise ValueError(f"Pilot profile requires concurrency=1, got {s.concurrency} in {s.scenario_id}")
        plan = build_stage9c_pilot_plan(concurrency=PILOT_V1_CONCURRENCY, seed=seed)
    elif followup_mode:
        for s in specs:
            if int(s.concurrency) != PILOT_V1_CONCURRENCY:
                raise ValueError(f"Follow-up profile requires concurrency=1, got {s.concurrency} in {s.scenario_id}")
        plan = build_stage9c_followup_plan(concurrency=PILOT_V1_CONCURRENCY, seed=seed)
    else:
        plan = build_randomized_experiment_plan(specs, seed=seed)

    raw_base_dir = output_root / "raw" / "baseline"
    raw_treat_dir = output_root / "raw" / "treatment"
    raw_ctrl_dir = output_root / "raw" / "control"
    raw_base_dir.mkdir(parents=True, exist_ok=True)
    raw_treat_dir.mkdir(parents=True, exist_ok=True)
    raw_ctrl_dir.mkdir(parents=True, exist_ok=True)

    outcomes: list[dict[str, Any]] = []
    for item in plan["assignments"]:
        exp_id = item["experiment_id"]
        arm = item["treatment_assignment"]
        iv_type = item["intervention_type"]
        params = item["intervention_parameters"]
        conc = item["concurrency"]
        init_cpus = item["init_cpus"]
        init_mem_mb = item["init_mem_mb"]
        query = item["query"]

        host_ok, avail_mb = check_host_memory_safety()
        if not host_ok:
            outcomes.append(
                {
                    "experiment_id": exp_id,
                    "scenario_id": item["scenario_id"],
                    "pair_id": item["pair_id"],
                    "treatment_assignment": arm,
                    "intervention_type": iv_type,
                    "intervention_parameters": json.dumps(params),
                    "workload_concurrency": conc,
                    "experiment_validity": "invalid_host_memory_unsafe",
                    "invalidation_reason": f"host_available_mb={avail_mb}",
                    "raw_telemetry_path": "",
                }
            )
            break

        reset_ok, reset_msg = reset_testbed(timeout_s=docker_timeout_s)
        if not reset_ok:
            outcomes.append(
                {
                    "experiment_id": exp_id,
                    "scenario_id": item["scenario_id"],
                    "pair_id": item["pair_id"],
                    "treatment_assignment": arm,
                    "intervention_type": iv_type,
                    "intervention_parameters": json.dumps(params),
                    "workload_concurrency": conc,
                    "experiment_validity": "invalid_reset_failed",
                    "invalidation_reason": reset_msg,
                    "raw_telemetry_path": "",
                }
            )
            break

        cids = _get_worker_container_ids()
        try:
            if cids:
                upd = subprocess.run(
                    ["docker", "update", f"--cpus={init_cpus}", f"--memory={init_mem_mb}m", f"--memory-swap={init_mem_mb}m", *cids],
                    capture_output=True,
                    text=True,
                    timeout=docker_timeout_s,
                    check=False,
                )
                if upd.returncode != 0:
                    raise RuntimeError(f"init_update_failed:{upd.stderr.strip()}")
        except (subprocess.TimeoutExpired, RuntimeError) as exc:
            outcomes.append(
                {
                    "experiment_id": exp_id,
                    "scenario_id": item["scenario_id"],
                    "pair_id": item["pair_id"],
                    "treatment_assignment": arm,
                    "intervention_type": iv_type,
                    "intervention_parameters": json.dumps(params),
                    "workload_concurrency": conc,
                    "experiment_validity": "invalid_init_failed",
                    "invalidation_reason": str(exc),
                    "raw_telemetry_path": "",
                }
            )
            rb_ok, _ = reset_testbed(timeout_s=docker_timeout_s)
            if not rb_ok:
                break
            continue

        h_ok, h_msg = check_containers_healthy(cids, timeout_s=docker_timeout_s)
        if not h_ok:
            outcomes.append(
                {
                    "experiment_id": exp_id,
                    "scenario_id": item["scenario_id"],
                    "pair_id": item["pair_id"],
                    "treatment_assignment": arm,
                    "intervention_type": iv_type,
                    "intervention_parameters": json.dumps(params),
                    "workload_concurrency": conc,
                    "experiment_validity": "invalid_unhealthy_service",
                    "invalidation_reason": h_msg,
                    "raw_telemetry_path": "",
                }
            )
            rb_ok, _ = reset_testbed(timeout_s=docker_timeout_s)
            if not rb_ok:
                break
            continue

        init_stats = _collect_docker_stats(cids)
        if init_stats.get("stats_error"):
            outcomes.append(
                {
                    "experiment_id": exp_id,
                    "scenario_id": item["scenario_id"],
                    "pair_id": item["pair_id"],
                    "treatment_assignment": arm,
                    "intervention_type": iv_type,
                    "intervention_parameters": json.dumps(params),
                    "workload_concurrency": conc,
                    "experiment_validity": "invalid_init_failed",
                    "invalidation_reason": str(init_stats["stats_error"]),
                    "raw_telemetry_path": "",
                }
            )
            rb_ok, _ = reset_testbed(timeout_s=docker_timeout_s)
            if not rb_ok:
                break
            continue
        _, init_restarts = inspect_oom_and_restarts(cids, timeout_s=docker_timeout_s)
        start_ts = _utc_now()
        raw_path = (
            raw_base_dir if arm == "baseline" else (raw_treat_dir if arm == "treatment" else raw_ctrl_dir)
        ) / f"{exp_id}.csv"
        rollback_ok = True
        rollback_msg = ""
        pre_df = pd.DataFrame()
        post_df = pd.DataFrame()
        iv_ok = False
        iv_msg = ""
        final_stats: dict[str, Any] = {}
        post_cids: list[str] = list(cids)
        ooms, restarts = 0, 0
        post_health_ok, post_health_msg = True, "all_healthy"
        warmup_failed_meta: dict[str, Any] | None = None
        iv_ts = _utc_now()

        try:
            with ContinuousWorkloadGenerator(concurrency=conc, query=query, think_time_s=think_time_s) as wg:
                wu_ok, pre_df, wu_meta = run_warmup_stability_gate(
                    concurrency=conc,
                    initial_warmup_s=15,
                    window_steps=4,
                    max_warmup_s=150,
                    query=query,
                    workload_gen=wg,
                    step_interval_s=step_interval_s,
                    cpu_col=cpu_col,
                    think_time_s=think_time_s,
                )
                if not wu_ok:
                    warmup_failed_meta = wu_meta
                else:
                    iv_ts = _utc_now()
                    iv_ok, iv_msg, final_stats = apply_stage9c_intervention(
                        iv_type,
                        params,
                        init_cpus=init_cpus,
                        init_mem_mb=init_mem_mb,
                        timeout_s=docker_timeout_s,
                    )
                    post_cids = _get_worker_container_ids()
                    if iv_ok:
                        wg.drain_window(0.0, time.perf_counter())
                        post_df = collect_telemetry_window(
                            duration_seconds=8,
                            concurrency=conc,
                            phase="post_intervention",
                            query=query,
                            workload_gen=wg,
                            step_interval_s=step_interval_s,
                            docker_timeout_s=docker_timeout_s,
                        )
                        post_cids = _get_worker_container_ids()
                    # Inspect OOM, restarts, and health BEFORE finally: reset_testbed()
                    ooms, restarts = inspect_oom_and_restarts(post_cids, timeout_s=docker_timeout_s)
                    post_health_ok, post_health_msg = check_containers_healthy(post_cids, timeout_s=docker_timeout_s)
        finally:
            end_ts = _utc_now()
            rollback_ok, rollback_msg = reset_testbed(timeout_s=docker_timeout_s)

        if warmup_failed_meta is not None:
            outcomes.append(
                {
                    "experiment_id": exp_id,
                    "scenario_id": item["scenario_id"],
                    "pair_id": item["pair_id"],
                    "treatment_assignment": arm,
                    "intervention_type": iv_type,
                    "intervention_parameters": json.dumps(params),
                    "workload_concurrency": conc,
                    "start_timestamp": start_ts,
                    "intervention_timestamp": iv_ts,
                    "end_timestamp": end_ts,
                    "experiment_validity": "invalid_rollback_failed" if not rollback_ok else "invalid_warmup_timeout",
                    "invalidation_reason": rollback_msg if not rollback_ok else ",".join(warmup_failed_meta.get("reasons", [])),
                    "raw_telemetry_path": "",
                }
            )
            if not rollback_ok:
                break
            continue

        if not iv_ok:
            inv_val = "invalid_rollback_failed" if not rollback_ok else (
                "invalid_intervention_timeout" if "timeout" in iv_msg else "invalid_intervention_failed"
            )
            outcomes.append(
                {
                    "experiment_id": exp_id,
                    "scenario_id": item["scenario_id"],
                    "pair_id": item["pair_id"],
                    "treatment_assignment": arm,
                    "intervention_type": iv_type,
                    "intervention_parameters": json.dumps(params),
                    "workload_concurrency": conc,
                    "start_timestamp": start_ts,
                    "intervention_timestamp": iv_ts,
                    "end_timestamp": end_ts,
                    "oom_events": ooms,
                    "restart_count": restarts,
                    "experiment_validity": inv_val,
                    "invalidation_reason": f"{iv_msg};rollback={rollback_msg}" if not rollback_ok else iv_msg,
                    "raw_telemetry_path": "",
                }
            )
            if not rollback_ok:
                break
            continue

        raw_df = pd.concat([pre_df, post_df], ignore_index=True)
        raw_df["experiment_id"] = exp_id
        raw_df.to_csv(raw_path, index=False)

        raw_ok, raw_reasons = validate_raw_telemetry(raw_df, expected_step_interval_s=step_interval_s)
        validity = "valid"
        inv_reason = ""
        if not rollback_ok:
            validity = "invalid_rollback_failed"
            inv_reason = rollback_msg
        elif not raw_ok:
            validity = "invalid_telemetry"
            err_notes = [str(e) for e in raw_df.get("collection_errors", pd.Series([], dtype=str)).fillna("").astype(str) if e and e != "nan"]
            inv_reason = ",".join(raw_reasons + err_notes)
        elif ooms != 0:
            validity = "invalid_oom_event" if ooms > 0 else "invalid_oom_inspect_failed"
            inv_reason = f"oom_events={ooms}"
        elif restarts > max(0, init_restarts):
            validity = "invalid_unexpected_restart"
            inv_reason = f"restarts={restarts}_init={init_restarts}"
        elif not post_health_ok:
            validity = "invalid_unhealthy_service"
            inv_reason = post_health_msg

        init_replicas = len(cids)
        init_per_rep_cpu = float(init_stats["cpu_limit"])
        init_agg_cpu = round(init_replicas * init_per_rep_cpu, 4)
        final_replicas = len(post_cids)
        final_per_rep_cpu = float(final_stats.get("cpu_limit", init_per_rep_cpu))
        final_agg_cpu = round(final_replicas * final_per_rep_cpu, 4)
        effect_scope = (
            "combined_intervention"
            if iv_type == "combined_cpu_replica"
            else ("baseline" if arm == "baseline" else ("control" if arm == "control" else "single_intervention"))
        )

        outcomes.append(
            {
                "experiment_id": exp_id,
                "scenario_id": item["scenario_id"],
                "pair_id": item["pair_id"],
                "treatment_assignment": arm,
                "intervention_type": iv_type,
                "effect_scope": effect_scope,
                "intervention_parameters": json.dumps(params),
                "initial_configuration": json.dumps(init_stats),
                "final_configuration": json.dumps(final_stats),
                "workload_configuration": json.dumps(
                    {"concurrency": conc, "query": query, "think_time_s": think_time_s, "step_interval_s": step_interval_s, "cpu_col": cpu_col}
                ),
                "workload_concurrency": conc,
                "initial_cpus": init_per_rep_cpu,
                "initial_per_replica_cpus": init_per_rep_cpu,
                "initial_aggregate_cpus": init_agg_cpu,
                "final_per_replica_cpus": final_per_rep_cpu,
                "final_aggregate_cpus": final_agg_cpu,
                "replica_delta": final_replicas - init_replicas,
                "per_replica_cpu_delta": round(final_per_rep_cpu - init_per_rep_cpu, 4),
                "aggregate_cpu_delta": round(final_agg_cpu - init_agg_cpu, 4),
                "initial_mem_mb": init_stats["mem_limit_mb"],
                "initial_replicas": init_replicas,
                "start_timestamp": start_ts,
                "intervention_timestamp": iv_ts,
                "end_timestamp": end_ts,
                "oom_events": ooms,
                "restart_count": restarts,
                "pre_p50_ms": round(float(pre_df["latency_p50_ms"].mean()), 3),
                "post_p50_ms": round(float(post_df["latency_p50_ms"].mean()), 3),
                "delta_p50_ms": round(float(post_df["latency_p50_ms"].mean() - pre_df["latency_p50_ms"].mean()), 3),
                "pre_p90_ms": round(float(pre_df["latency_p90_ms"].mean()), 3),
                "post_p90_ms": round(float(post_df["latency_p90_ms"].mean()), 3),
                "delta_p90_ms": round(float(post_df["latency_p90_ms"].mean() - pre_df["latency_p90_ms"].mean()), 3),
                "pre_rps": round(float(pre_df["request_rate_rps"].mean()), 3),
                "post_rps": round(float(post_df["request_rate_rps"].mean()), 3),
                "delta_rps": round(float(post_df["request_rate_rps"].mean() - pre_df["request_rate_rps"].mean()), 3),
                "pre_error_pct": round(float(pre_df["error_rate_pct"].mean()), 3),
                "post_error_pct": round(float(post_df["error_rate_pct"].mean()), 3),
                "delta_error_pct": round(float(post_df["error_rate_pct"].mean() - pre_df["error_rate_pct"].mean()), 3),
                "pre_cpu_quota_util_pct": round(float(pre_df[cpu_col].mean()), 3),
                "post_cpu_quota_util_pct": round(float(post_df[cpu_col].mean()), 3),
                "delta_cpu_quota_util_pct": round(float(post_df[cpu_col].mean() - pre_df[cpu_col].mean()), 3),
                "pre_total_cpu_pct": round(float(pre_df["total_cpu_pct"].mean()), 3),
                "post_total_cpu_pct": round(float(post_df["total_cpu_pct"].mean()), 3),
                "pre_mem_mb": round(float(pre_df["mem_mb"].mean()), 3),
                "post_mem_mb": round(float(post_df["mem_mb"].mean()), 3),
                "delta_mem_mb": round(float(post_df["mem_mb"].mean() - pre_df["mem_mb"].mean()), 3),
                "experiment_validity": validity,
                "invalidation_reason": inv_reason,
                "raw_telemetry_path": str(raw_path.as_posix()),
            }
        )
        if not rollback_ok:
            break

    is_exploratory = bool(pilot_mode or followup_mode)
    profile_name = "stage9c_followup_v1" if followup_mode else ("stage9c_pilot_v1" if pilot_mode else "stage9c")
    return build_stage9c_dataset(
        outcomes,
        output_root=output_root,
        evidence_status="exploratory_pilot" if is_exploratory else "validated_campaign",
        training_eligible=False if is_exploratory else True,
        training_restriction=PILOT_TRAINING_RESTRICTION if is_exploratory else "",
        campaign_profile=profile_name,
        allow_overwrite=allow_overwrite,
    )
