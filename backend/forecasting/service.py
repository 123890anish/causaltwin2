"""Process-cached Chronos-2 inference service and closed-loop feedback persistence."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import numpy as np
from django.conf import settings

from chronous.evaluate import compute_closed_loop_error, rank_interventions_for_decision_layer
from chronous.schemas import ACTIONS, CTX_LEN, PRED_LEN, TARGETS
from chronous.train import load_chronos2_pipeline
from forecasting.models import ForecastRecord

_PIPE: Any = None


def _emit_chronos_inference_telemetry(**kwargs: Any) -> None:
    try:
        from config.logging import record_model_inference_span

        record_model_inference_span(**kwargs)
    except Exception:  # noqa: BLE001 - observability must not break offline tests
        return


def get_pipe() -> Any:
    """Load Chronos2Pipeline once per worker process."""
    global _PIPE
    if _PIPE is None:
        model_path = getattr(settings, "CHRONOS_MODEL_PATH", "amazon/chronos-2")
        _PIPE = load_chronos2_pipeline(model_path)
    return _PIPE


def forecast_interventions(
    history: np.ndarray,
    past_actions: dict[str, np.ndarray],
    candidates: dict[str, dict[str, float]],
    *,
    pred_len: int = PRED_LEN,
    checkpoint_hash: str | None = None,
    eval_verified: bool = False,
) -> dict[str, np.ndarray]:
    """Batch all candidate actions in one Chronos-2 predict call."""
    pipe = get_pipe()
    batch: list[dict[str, Any]] = []
    names: list[str] = []

    for idx, (name, act) in enumerate(candidates.items()):
        future_cov = {
            k: np.full(pred_len, float(act.get(k, past_actions[k][-1] if k in past_actions else 0.0)), dtype="float32")
            for k in ACTIONS
        }
        batch.append(
            {
                "item_id": f"cf_candidate_{idx}_{name}",
                "group_id": f"cf_group_{idx}_{name}",
                "target": history.astype("float32"),
                "past_covariates": {
                    k: np.asarray(past_actions[k], dtype="float32") for k in ACTIONS if k in past_actions
                },
                "future_covariates": future_cov,
            }
        )
        names.append(name)

    t0 = time.perf_counter()
    preds = pipe.predict(batch, prediction_length=pred_len)
    elapsed_s = time.perf_counter() - t0

    raw_model_path = str(getattr(settings, "CHRONOS_MODEL_PATH", "amazon/chronos-2"))
    model_label = Path(raw_model_path).name if ("\\" in raw_model_path or raw_model_path.startswith("/")) else raw_model_path
    pipe_device = str(getattr(getattr(pipe, "model", None), "device", "cpu"))
    _emit_chronos_inference_telemetry(
        model_name=model_label,
        checkpoint_hash=checkpoint_hash,
        feature_schema=list(TARGETS),
        input_shape=list(history.shape),
        device=pipe_device,
        dtype=str(history.dtype),
        prediction_latency=elapsed_s,
        eval_verified=bool(eval_verified),
        residual_active=False,
    )

    return {
        name: (p.float().cpu().numpy() if hasattr(p, "cpu") else np.asarray(p))
        for name, p in zip(names, preds)
    }


def load_recent_metrics_and_actions(service: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Placeholder/adapter for Prometheus/DB metric fetch shaped (n_targets, CTX_LEN)."""
    # Uses deterministic baseline telemetry shape when no live Prometheus stream is attached
    rng = np.random.default_rng(abs(hash(service)) % (2**31))
    history = np.vstack(
        [
            rng.normal(45.0, 5.0, CTX_LEN),   # cpu
            rng.normal(55.0, 4.0, CTX_LEN),   # mem
            rng.normal(24.0, 4.0, CTX_LEN),   # latency_p50
            rng.normal(38.0, 6.0, CTX_LEN),   # latency_p90
            rng.normal(0.5, 0.2, CTX_LEN),    # error_rate
            rng.normal(320.0, 25.0, CTX_LEN), # rps
        ]
    ).astype("float32")
    past_actions = {
        "replicas": np.full(CTX_LEN, 2.0, dtype="float32"),
        "cpu_limit": np.full(CTX_LEN, 1.0, dtype="float32"),
        "mem_limit": np.full(CTX_LEN, 512.0, dtype="float32"),
        "fault_active": np.zeros(CTX_LEN, dtype="float32"),
    }
    return history, past_actions


def run_and_persist_forecast(
    *,
    service: str,
    candidates: dict[str, dict[str, float]],
    pred_len: int = PRED_LEN,
    user: Any = None,
) -> ForecastRecord:
    """Run batched Chronos-2 counterfactual forecasts, rank for decision layer, and persist."""
    history, past_actions = load_recent_metrics_and_actions(service)
    raw_forecasts = forecast_interventions(
        history, past_actions, candidates, pred_len=pred_len
    )
    ranked = rank_interventions_for_decision_layer(raw_forecasts, candidates, targets=TARGETS)

    forecasts_json = {
        name: {
            "median": arr[:, arr.shape[1] // 2, :].tolist(),
            "q10": arr[:, 0, :].tolist(),
            "q90": arr[:, -1, :].tolist(),
        }
        for name, arr in raw_forecasts.items()
    }
    raw_model_path = str(getattr(settings, "CHRONOS_MODEL_PATH", "amazon/chronos-2"))
    model_version = Path(raw_model_path).name if ("\\" in raw_model_path or raw_model_path.startswith("/")) else raw_model_path

    return ForecastRecord.objects.create(
        user=user,
        service=service,
        model_version=model_version,
        candidates_json=candidates,
        forecasts_json=forecasts_json,
        ranked_interventions_json=[r.model_dump(mode="json") for r in ranked],
    )


def record_closed_loop_feedback(
    record: ForecastRecord,
    *,
    selected_action: str,
    actual_metrics: list[list[float]],
) -> ForecastRecord:
    """Log realized metrics next to predicted median and compute forecast error."""
    pred_entry = record.forecasts_json.get(selected_action)
    if pred_entry is None:
        raise ValueError(f"Action '{selected_action}' not found in forecast record.")

    actual_arr = np.asarray(actual_metrics, dtype=float)
    pred_med = np.asarray(pred_entry["median"], dtype=float)
    err = compute_closed_loop_error(actual_arr, pred_med)

    record.selected_action = selected_action
    record.actual_metrics_json = actual_metrics
    record.realized_error_json = err
    record.save(update_fields=["selected_action", "actual_metrics_json", "realized_error_json"])
    return record
