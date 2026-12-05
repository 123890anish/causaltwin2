"""Candidate generation for the four cloud microservice intervention types."""

from __future__ import annotations

from typing import Any

from NNR.schema import Intervention
from NNR.schema import InterventionType as T


def generate_candidates(
    service: str,
    state: dict[str, Any],
    target_service: str | None = None,
) -> list[Intervention]:
    """Generate action-conditioned candidate interventions from current service state."""
    out: list[Intervention] = []
    r = int(state["replicas"])
    max_r = max(1, int(state["max_replicas"]))

    for new_r in (r + 1, r * 2):
        if new_r <= max_r:
            out.append(
                Intervention(
                    T.REPLICA_SCALING,
                    service,
                    {"replicas": new_r},
                    magnitude=(new_r - r) / max_r,
                    cost=(new_r - r) * float(state.get("cost_per_replica", 1.0)),
                )
            )

    for frac in (0.9, 0.8, 0.6):
        out.append(
            Intervention(
                T.RATE_LIMITING,
                service,
                {"rate_limit_frac": frac},
                magnitude=1.0 - frac,
                cost=(1.0 - frac) * float(state.get("cost_per_dropped_request_frac", 5.0)),
            )
        )

    if target_service:
        for shift in (0.2, 0.4):
            out.append(
                Intervention(
                    T.TRAFFIC_SHIFTING,
                    service,
                    {"traffic_shift_frac": shift},
                    magnitude=shift,
                    cost=shift * float(state.get("cost_per_shift", 2.0)),
                    target_service=target_service,
                )
            )

    p = int(state.get("pool_size", 10))
    max_p = max(1, int(state.get("max_pool", 100)))
    for new_p in (int(p * 1.5), p * 2):
        if new_p <= max_p:
            out.append(
                Intervention(
                    T.PARAMETER_TUNING,
                    service,
                    {"pool_size": new_p},
                    magnitude=(new_p - p) / max_p,
                    cost=float(state.get("cost_per_param_change", 0.5)),
                )
            )

    return out
