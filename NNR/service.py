"""Public entry point for scoring candidate interventions (feasibility handled by optimization/)."""

from __future__ import annotations

import time
from typing import Any, Callable, Sequence

import numpy as np
import torch

from NNR.candidates import generate_candidates
from NNR.features import extract_features
from NNR.model import FeatureSchemaError
from NNR.safety import NO_VALID_RECOMMENDATION
from NNR.schema import FEATURE_NAMES, METRICS, TrajectoryBundle


def _emit_nnr_inference_telemetry(**kwargs: Any) -> None:
    try:
        from config.logging import record_model_inference_span

        record_model_inference_span(**kwargs)
    except Exception:  # noqa: BLE001 - observability must not break offline tests
        return


def rank_interventions(
    service: str,
    state: dict[str, Any],
    history: np.ndarray,
    past_actions: dict[str, np.ndarray],
    limits: dict[str, float],
    ctx: dict[str, Any],
    forecast_fn: Callable[[np.ndarray, dict[str, np.ndarray], dict[str, dict[str, float]]], dict[str, np.ndarray]],
    model: torch.nn.Module,
    target_service: str | None = None,
    feasibility_fn: Callable[[list[Any]], Any] | None = None,
    *,
    eval_verified: bool = False,
    checkpoint_hash: str | None = None,
    model_name: str = "nnr_utility_mlp",
    residual_active: bool = False,
) -> dict[str, Any]:
    """Generate candidates, extract forecast features, and score feasible ones.

    Feasibility is a hard pre-filter.  A missing or infeasible candidate set
    produces ``NO_VALID_RECOMMENDATION`` rather than a fabricated score.
    Unverified models (``eval_verified=False`` or ``nnr_test_only=True``) are
    never treated as approved recommendations.
    """

    effective_eval_verified = bool(eval_verified) and not bool(getattr(model, "nnr_test_only", False))

    cands = generate_candidates(service, state, target_service)
    rejected: list[dict[str, Any]] = []
    if feasibility_fn is not None:
        check = feasibility_fn(cands)
        feasible_ids = set(check.feasible_action_ids) if hasattr(check, "feasible_action_ids") else set()
        rejected = [
            {"action_id": item.get("action_id"), "reasons": item.get("reasons", [])}
            for item in getattr(check, "rejected", ())
        ]
        cands = [c for c in cands if c.action_id in feasible_ids]
    if not cands:
        return {
            "status": NO_VALID_RECOMMENDATION,
            "ranked": [],
            "raw_forecasts": {},
            "rejected": rejected,
            "eval_verified": effective_eval_verified,
            "approved_for_recommendation": False,
            "human_approval_required": True,
            "auto_execute": False,
        }

    named = {"baseline": {}} | {f"{c.type.value}:{i}": c.params for i, c in enumerate(cands)}
    raw = forecast_fn(history, past_actions, named)

    levels = ctx["quantile_levels"]
    base = TrajectoryBundle(None, raw["baseline"], levels)
    rows = []
    for i, c in enumerate(cands):
        key = f"{c.type.value}:{i}"
        f = extract_features(base, TrajectoryBundle(c, raw[key], levels), limits)
        if f.shape[0] != len(FEATURE_NAMES):
            raise FeatureSchemaError(
                f"feature dimension mismatch: {f.shape[0]} != {len(FEATURE_NAMES)}"
            )
        rows.append((c, key, f))

    X = torch.tensor(np.stack([r[2] for r in rows]), dtype=torch.float32)
    if X.shape[1] != len(FEATURE_NAMES):
        raise FeatureSchemaError(
            f"feature dimension mismatch: {X.shape[1]} != {len(FEATURE_NAMES)}"
        )
    model.eval()
    try:
        model_device = str(next(model.parameters()).device)
    except StopIteration:
        model_device = "cpu"
    t0 = time.perf_counter()
    with torch.no_grad():
        scores = model(X.to(model_device)).cpu().numpy()
    prediction_latency = time.perf_counter() - t0
    if not np.all(np.isfinite(scores)):
        raise FeatureSchemaError("model produced non-finite utility scores")

    _emit_nnr_inference_telemetry(
        model_name=model_name,
        checkpoint_hash=checkpoint_hash,
        feature_schema=list(FEATURE_NAMES),
        input_shape=list(X.shape),
        device=model_device,
        dtype=str(X.dtype).replace("torch.", ""),
        prediction_latency=prediction_latency,
        eval_verified=effective_eval_verified,
        residual_active=bool(residual_active),
    )

    order = np.argsort(-scores, kind="stable")
    ranked = [
        {
            "intervention": rows[k][0],
            "forecast_key": rows[k][1],
            "score": float(scores[k]),
            "features": dict(zip(FEATURE_NAMES, map(float, rows[k][2]))),
        }
        for k in order
    ]
    return {
        "status": "RANKING_AVAILABLE",
        "ranked": ranked,
        "raw_forecasts": raw,
        "rejected": rejected,
        "eval_verified": effective_eval_verified,
        "approved_for_recommendation": bool(effective_eval_verified),
        "human_approval_required": True,
        "auto_execute": False,
    }


def adapt_chronos_forecasts_to_metrics(
    raw_forecasts: dict[str, np.ndarray],
    *,
    queue_depth_source: Callable[[np.ndarray], np.ndarray] | None = None,
    source_targets: Sequence[str] | None = None,
) -> dict[str, np.ndarray]:
    """Adapt Chronos-2 metric rows to the NNR METRICS order.

    There is no silent fabricated queue-depth multiplier or silent latency
    percentile renaming.  When ``source_targets`` omits ``queue_depth`` (or a
    legacy 5-row forecast is supplied), an explicit ``queue_depth_source``
    callable is required.
    """

    adapted: dict[str, np.ndarray] = {}
    for name, arr in raw_forecasts.items():
        if source_targets is not None:
            target_list = list(source_targets)
            if arr.shape[0] != len(target_list):
                raise FeatureSchemaError(
                    f"candidate '{name}' row count {arr.shape[0]} != source_targets ({len(target_list)})."
                )
            if "queue_depth" not in target_list and queue_depth_source is None:
                raise FeatureSchemaError(
                    f"candidate '{name}' source_targets {target_list} lacks 'queue_depth'; "
                    "an explicit queue_depth_source is required."
                )
            # Build explicit METRICS-aligned stack using available channels without silent percentile fabrication
            if "queue_depth" in target_list and target_list == list(METRICS):
                adapted[name] = arr
            else:
                raise FeatureSchemaError(
                    f"candidate '{name}' source_targets {target_list} does not match NNR METRICS {METRICS}; "
                    "supply an explicit schema adapter."
                )
        elif arr.shape[0] == len(METRICS):
            adapted[name] = arr
        elif arr.shape[0] == 5 and queue_depth_source is not None:
            q_depth = np.maximum(0.0, queue_depth_source(arr))
            adapted[name] = np.concatenate([arr, q_depth], axis=0)
        elif arr.shape[0] == 5:
            raise FeatureSchemaError(
                f"candidate '{name}' has 5 metric rows; an explicit "
                "queue_depth_source is required (no silent multiplier fallback)"
            )
        else:
            raise FeatureSchemaError(
                f"Unexpected metric count {arr.shape[0]} for candidate '{name}'."
            )
    return adapted
