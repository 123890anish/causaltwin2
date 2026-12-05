"""Adapter converting NNR ranker outputs into optimization.CandidateAction."""

from __future__ import annotations

import hashlib
import json

import numpy as np

from NNR.schema import Intervention, InterventionType as T, METRICS
from optimization.schemas import CandidateAction

# Canonical names are emitted everywhere. Legacy strings are accepted only
# through NNR.enums.LEGACY_ALIASES at the constraint boundary.
_TYPE = {member: member.value for member in T}
IDX = {m: i for i, m in enumerate(METRICS)}


def _deterministic_id(action_type: str, service: str, params: dict) -> str:
    payload = json.dumps(params, sort_keys=True, default=str)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8]
    return f"{action_type}:{service}:{digest}"


def to_candidate_action(
    iv: Intervention,
    quantiles: np.ndarray,
    levels: list[float],
    score: float,
    current_replicas: int,
    cost_per_replica_hour: float,
    base_cost: float,
    model_version: str,
    dest_q: np.ndarray | None = None,
    *,
    percent_to_fraction: bool = False,
) -> CandidateAction:
    """Convert an NNR Intervention + forecast quantiles into CandidateAction."""

    def q90(m: str, arr: np.ndarray = quantiles) -> list[float]:
        vals = arr[IDX[m], levels.index(0.9)].astype(float)
        if percent_to_fraction and m in {"cpu", "mem"}:
            vals = vals / 100.0
        return vals.tolist()

    new_r = int(iv.params.get("replicas", current_replicas))
    action_type = _TYPE[iv.type]
    return CandidateAction(
        action_id=_deterministic_id(action_type, iv.service, iv.params),
        action_type=action_type,
        utility_score=float(score),
        replicas_after=new_r,
        replica_change=new_r - current_replicas,
        hourly_cost=float(base_cost + (new_r - current_replicas) * cost_per_replica_hour + iv.cost),
        cpu_path=q90("cpu"),
        memory_path=q90("mem"),
        p99_latency_path=q90("latency_p99"),
        error_rate_path=q90("error_rate"),
        dest_cpu_path=q90("cpu", dest_q) if dest_q is not None else None,
        dest_memory_path=q90("mem", dest_q) if dest_q is not None else None,
        forecast_model_version=model_version,
    )
