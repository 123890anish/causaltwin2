"""Layer 3 (Intervention Prediction Layer) pytest suite covering Chronos-2 data/eval & NNR."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest
import torch

from chronous.dataset import clean_and_resample, split_by_episode
from chronous.evaluate import compute_closed_loop_error, compute_metrics
from chronous.schemas import ACTIONS, CTX_LEN, PRED_LEN, TARGETS
from chronous.windows import build_chronos_inputs
from NNR.candidates import generate_candidates
from NNR.features import extract_features
from NNR.model import UtilityMLP
from NNR.schema import FEATURE_NAMES, METRICS, Intervention, InterventionType, TrajectoryBundle
from NNR.train import evaluate_ranking, realized_utility, train_ranker_for_tests


def _make_clean_df(n_episodes: int = 3, steps: int = 270) -> pd.DataFrame:
    start = datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc)
    rows = []
    rng = np.random.default_rng(42)
    for ep in range(n_episodes):
        for i in range(steps):
            rows.append(
                {
                    "episode_id": f"ep_{ep}",
                    "timestamp": (start + timedelta(seconds=5 * i)).isoformat(),
                    "service": "payment-service",
                    "cpu": float(45.0 + rng.normal(0, 2)),
                    "mem": float(55.0 + rng.normal(0, 2)),
                    "latency_p50": float(62.0 + rng.normal(0, 3)),
                    "latency_p90": float(90.0 + rng.normal(0, 4)),
                    "error_rate": float(0.4 + rng.normal(0, 0.05)),
                    "rps": float(210.0 + rng.normal(0, 10)),
                    "replicas": 4.0 if i >= 180 else 2.0,
                    "cpu_limit": 1.0,
                    "mem_limit": 512.0,
                    "fault_active": 1.0 if i >= 150 else 0.0,
                }
            )
    return clean_and_resample(pd.DataFrame(rows))


def test_clean_and_resample_rejects_missing_columns() -> None:
    bad_df = pd.DataFrame([{"timestamp": "2026-12-01T00:00:00Z", "cpu": 50.0}])
    with pytest.raises(ValueError, match="Missing required columns"):
        clean_and_resample(bad_df)


def test_window_builder_prevents_target_leakage_and_is_reproducible() -> None:
    df = _make_clean_df(n_episodes=2, steps=270)
    w1, t1 = build_chronos_inputs(df, windows_per_series=5, include_truths=True, seed=99)
    w2, t2 = build_chronos_inputs(df, windows_per_series=5, include_truths=True, seed=99)

    assert len(w1) == len(w2) > 0
    assert set(w1[0]["future_covariates"].keys()) == set(ACTIONS)
    assert set(w1[0]["future_covariates"].keys()).isdisjoint(set(TARGETS))
    assert w1[0]["target"].shape == (len(TARGETS), CTX_LEN)
    assert t1[0].shape == (len(TARGETS), PRED_LEN)
    np.testing.assert_allclose(w1[0]["target"], w2[0]["target"])
    np.testing.assert_allclose(t1[0], t2[0])


def test_compute_metrics_rejects_shape_mismatch() -> None:
    y_true = np.zeros((5, 24), dtype="float32")
    bad_pred = np.zeros((5, 3, 12), dtype="float32")
    with pytest.raises(AssertionError, match="Shape mismatch"):
        compute_metrics(y_true, bad_pred)


def test_candidate_generation_covers_all_four_intervention_types() -> None:
    state = {
        "replicas": 2,
        "max_replicas": 6,
        "pool_size": 10,
        "max_pool": 30,
        "cost_per_replica": 5.0,
        "cost_per_dropped_request_frac": 10.0,
        "cost_per_shift": 3.0,
        "cost_per_param_change": 1.0,
    }
    cands = generate_candidates("payment-service", state, target_service="payment-service-b")
    types = {c.type for c in cands}
    assert types == {
        InterventionType.REPLICA_SCALING,
        InterventionType.RATE_LIMITING,
        InterventionType.TRAFFIC_SHIFTING,
        InterventionType.PARAMETER_TUNING,
    }


def test_extract_features_captures_mid_horizon_instability() -> None:
    levels = [0.1, 0.5, 0.9]
    base_q = np.full((len(METRICS), 3, 10), 0.5, dtype="float32")
    base_q[2, :, :] = 100.0  # latency_p99

    cand_q = base_q.copy()
    cand_q[2, 2, 5] = 400.0  # mid-horizon q90 latency spike > SLO 250ms
    iv = Intervention(InterventionType.REPLICA_SCALING, "svc", {"replicas": 4}, 0.5, 5.0)
    limits = {"cpu_sat": 0.85, "mem_sat": 0.85, "latency_slo": 250.0, "error_slo": 1.0}

    feats = dict(
        zip(
            FEATURE_NAMES,
            extract_features(
                TrajectoryBundle(None, base_q, levels),
                TrajectoryBundle(iv, cand_q, levels),
                limits,
            ),
        )
    )
    assert feats["saturation_risk"] > 0.0
    assert feats["forecast_uncertainty"] >= 0.0


def test_nnr_handles_equal_labels_and_negative_utility() -> None:
    torch.manual_seed(7)
    X_eq = torch.randn(4, len(FEATURE_NAMES))
    y_eq = torch.ones(4)  # all equal labels -> sign==0 masked safely
    model = UtilityMLP()
    trained = train_ranker_for_tests(model, [(X_eq, y_eq)], epochs=10, lr=1e-3)
    metrics = evaluate_ranking(trained, [(X_eq, y_eq)], k=3)
    assert metrics["ndcg_at_3"] == 1.0

    neg_u = realized_utility(
        {"latency_p99": 100.0, "error_rate": 0.5, "queue_depth": 10.0, "cpu": 0.5, "mem": 0.5},
        {"latency_p99": 180.0, "error_rate": 1.5, "queue_depth": 30.0, "cpu": 0.95, "mem": 0.95},
        iv_cost=10.0,
        w={"lat": 1.0, "err": 1.0, "q": 0.5, "cost": 0.2, "side": 2.0},
    )
    assert neg_u < 0.0
