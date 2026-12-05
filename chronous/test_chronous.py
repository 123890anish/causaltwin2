"""Unit tests for Chronos-2 data cleaning, episode splitting, windows, and evaluation."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from chronous.dataset import clean_and_resample, split_by_episode
from chronous.evaluate import (
    action_sensitivity_check,
    compute_closed_loop_error,
    compute_metrics,
    rank_interventions_for_decision_layer,
)
from chronous.schemas import ACTIONS, CTX_LEN, PRED_LEN, QUANTILES, TARGETS
from chronous.windows import build_chronos_inputs


class _DummyChronosPipe:
    """Deterministic lightweight mock predicting lower latency when replicas increase."""

    def predict(self, inputs, prediction_length=PRED_LEN):
        out = []
        for item in inputs:
            reps = float(np.mean(item["future_covariates"]["replicas"]))
            base = np.full((len(TARGETS), len(QUANTILES), prediction_length), 50.0, dtype="float32")
            # latency_p50 and latency_p90 respond inversely to replicas
            lat_val = max(10.0, 120.0 - 15.0 * reps)
            p50_idx = TARGETS.index("latency_p50")
            p90_idx = TARGETS.index("latency_p90")
            base[p50_idx, 0, :] = lat_val * 0.65
            base[p50_idx, 1, :] = lat_val * 0.70
            base[p50_idx, 2, :] = lat_val * 0.75
            base[p90_idx, 0, :] = lat_val - 5.0
            base[p90_idx, 1, :] = lat_val
            base[p90_idx, 2, :] = lat_val + 10.0
            out.append(base)
        return out


def _make_episode_df(n_episodes: int = 4, steps: int = 270) -> pd.DataFrame:
    start = datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc)
    rows = []
    rng = np.random.default_rng(42)
    for ep in range(n_episodes):
        for i in range(steps):
            reps = 4.0 if i >= 180 else 2.0
            rows.append(
                {
                    "episode_id": f"ep_{ep}",
                    "timestamp": (start + timedelta(seconds=5 * i)).isoformat(),
                    "service": "order-service",
                    "cpu": float(40.0 + rng.normal(0, 2)),
                    "mem": float(50.0 + rng.normal(0, 2)),
                    "latency_p50": float(55.0 - 3.5 * reps + rng.normal(0, 1)),
                    "latency_p90": float(80.0 - 5.0 * reps + rng.normal(0, 1)),
                    "error_rate": 0.2,
                    "rps": 250.0,
                    "replicas": reps,
                    "cpu_limit": 1.0,
                    "mem_limit": 512.0,
                    "fault_active": 1.0 if i >= 150 else 0.0,
                }
            )
    return pd.DataFrame(rows)


def test_clean_split_and_window_building() -> None:
    raw = _make_episode_df(n_episodes=5, steps=270)
    cleaned = clean_and_resample(raw)
    assert not cleaned.isna().any().any()
    assert len(cleaned) >= 5 * 256

    train_df, val_df, test_df, _ = split_by_episode(cleaned, test_size=0.4, seed=42)
    train_eps = set(train_df["episode_id"].unique())
    val_eps = set(val_df["episode_id"].unique())
    test_eps = set(test_df["episode_id"].unique())
    assert train_eps.isdisjoint(val_eps)
    assert train_eps.isdisjoint(test_eps)

    items, truths = build_chronos_inputs(
        train_df, windows_per_series=6, stride=4, include_truths=True, seed=42
    )
    assert len(items) > 0
    assert items[0]["target"].shape == (len(TARGETS), CTX_LEN)
    assert items[0]["future_covariates"][ACTIONS[0]].shape == (PRED_LEN,)
    assert truths[0].shape == (len(TARGETS), PRED_LEN)


def test_metrics_sensitivity_ranking_and_closed_loop() -> None:
    raw = _make_episode_df(n_episodes=3, steps=270)
    cleaned = clean_and_resample(raw)
    items, truths = build_chronos_inputs(cleaned, windows_per_series=2, include_truths=True)

    pipe = _DummyChronosPipe()
    sens = action_sensitivity_check(
        pipe,
        items[0],
        {
            "no_action": {"replicas": 2.0, "cpu_limit": 1.0},
            "scale_up": {"replicas": 4.0, "cpu_limit": 1.0},
        },
    )
    assert sens["sensitive_to_actions"] is True
    assert sens["max_mean_forecast_diff"] > 0

    ranked = rank_interventions_for_decision_layer(
        sens["forecasts"],
        {
            "no_action": {"replicas": 2.0, "cpu_limit": 1.0},
            "scale_up": {"replicas": 4.0, "cpu_limit": 1.0},
        },
        slo_latency_ms=80.0,
    )
    assert ranked[0].action_name == "scale_up"
    assert ranked[0].median_latency_p90 < ranked[1].median_latency_p90

    m = compute_metrics(truths[0], sens["forecasts"]["scale_up"])
    assert "mae" in m and "quantile_loss" in m

    err = compute_closed_loop_error(truths[0], sens["forecasts"]["scale_up"][:, 1, :])
    assert err["realized_mae"] >= 0.0
