"""Cross-layer consistency checks across Tigramite, DoWhy, Chronos-2, and Optimizer."""

from __future__ import annotations

from typing import Any

import numpy as np

from explanation.schemas import EvidenceBundle


def check_consistency(b: EvidenceBundle) -> list[dict[str, Any]]:
    """Return explicit consistency findings; disagreements are surfaced, never hidden."""
    out: list[dict[str, Any]] = []
    o, i, f, c = b.optimization, b.intervention, b.forecast, b.causal

    if o and i:
        out.append(
            {
                "check": "action_matches_optimizer",
                "ok": i.action == o.selected_action or i.action == o.action_type,
                "detail": f"estimate is for '{i.action}', optimizer selected '{o.selected_action}'",
            }
        )

    if i and f and i.estimated_effect is not None and i.outcome_metric in f.baseline:
        base = float(np.mean(f.baseline[i.outcome_metric]["p50"]))
        new = float(np.mean(f.intervention[i.outcome_metric]["p50"]))
        forecast_change = (new - base) / (abs(base) + 1e-9)
        same_sign = np.sign(forecast_change) == np.sign(i.estimated_effect)
        out.append(
            {
                "check": "dowhy_vs_forecast_direction",
                "ok": bool(same_sign),
                "detail": f"DoWhy effect {i.estimated_effect:+.3f} vs forecast change {forecast_change:+.3f}",
            }
        )

    if c and o:
        svc = c.affected_service
        out.append(
            {
                "check": "driver_on_dependency_path",
                "ok": svc in c.causal_path,
                "detail": f"affected service '{svc}' vs path {c.causal_path}",
            }
        )

    if i and i.refutations:
        failed = [k for k, v in i.refutations.items() if not v.get("passed", False)]
        out.append(
            {
                "check": "refutations_passed",
                "ok": not failed,
                "detail": f"failed: {failed}" if failed else "all passed",
            }
        )

    return out
