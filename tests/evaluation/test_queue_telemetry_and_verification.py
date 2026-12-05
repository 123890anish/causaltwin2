"""Tests for queue causal model, real Prometheus/broker telemetry, and eval_verified gating."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from chat.cloud_ontology import classify_cloud_incident
from chat.views import _run_chat_pipeline
from chronous.evaluate import verify_chronos_model_artifact
from data_pipeline.telemetry_connector import resolve_chat_telemetry
from NNR.verification import ServerVerification


def test_queue_incident_models_producer_consumer_throughput_and_lag() -> None:
    cls = classify_cloud_incident("Kafka consumer lag and message queue backlog on orders-events")
    assert cls["infrastructure_domain"] == "queues"
    assert cls["treatment"] == "consumer_count"
    assert cls["outcome"] == "queue_depth"
    assert cls["causal_variables"] == [
        "producer_rate",
        "consumer_count",
        "consumer_throughput",
        "downstream_latency",
        "queue_depth",
    ]
    assert "producer_rate" in cls["common_causes"]
    assert "downstream_latency" in cls["common_causes"]


def test_synthetic_fallback_never_sets_eval_verified_true() -> None:
    text, res = _run_chat_pipeline(
        "Kafka message queue backlog",
        session_id=901,
        allow_unverified_ranker_for_tests=True,
    )
    assert res["layer1_understanding"]
    exp = res["layer3_4_explanation"]
    assert exp["explanation_status"] != "evidence_available"
    assert exp["evidence_sections"]["forecast"] == "partial"
    assert "not verified" in text.lower() or "insufficient" in text.lower()


def test_real_broker_telemetry_with_verified_chronos_enables_verified_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Current legacy checkpoint lacks split manifest & intervention tests -> must fail closed
    legacy_status = verify_chronos_model_artifact()
    assert legacy_status["eval_verified"] is False

    # Construct a complete verified artifact fixture to test real-broker-telemetry integration
    split_manifest = tmp_path / "split_manifest.json"
    split_manifest.write_text(
        json.dumps({"dataset_hash": "verified_hash", "passed": True, "issues": []}),
        encoding="utf-8",
    )
    meta_path = tmp_path / "model_metadata.json"
    meta_path.write_text(
        json.dumps(
            {
                "data_hash": "verified_hash",
                "dataset_provenance_verified": True,
                "training_eligible": True,
                "group_split_audit_passed": True,
                "split_manifest_path": str(split_manifest),
                "metrics": {
                    "episode_count": 5,
                    "row_count": 500,
                    "inverse_scaling_verified": True,
                    "training_only_normalization_verified": True,
                    "action_sensitivity_passed": True,
                    "target_stds": {"cpu": 5.0},
                    "zero_shot_no_covariates": {"overall": {"mae": 10.0}},
                    "lora_with_covariates": {"overall": {"mae": 5.0}, "per_target": {"cpu": {"mae": 5.0}}},
                    "per_metric_normalized_eval": {
                        "model": {"macro_nmae_std": 0.4},
                        "naive_persistence": {"macro_nmae_std": 0.9},
                    },
                    "interventional_tests": {
                        "test_a_replica_scaleup": {"status": "PASS"},
                        "test_b_traffic_shedding": {"status": "PASS"},
                        "test_c_zero_action_baseline": {"status": "PASS"},
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    chronos_status = verify_chronos_model_artifact(str(meta_path))
    assert chronos_status["eval_verified"] is True
    # The chat view now derives verification from the single server-side
    # resolver; patch that authoritative source rather than the raw gate.
    server_verification = ServerVerification(
        forecast_eval_verified=True,
        ranker_verified=True,
        forecast_status="forecast_evaluation_verified",
        ranker_status="checkpoint_verified",
    )
    monkeypatch.setattr(
        "chat.views.resolve_server_verification", lambda **kwargs: server_verification
    )

    rng = np.random.default_rng(123)
    n = 120
    producer_rate = rng.normal(120.0, 14.0, n)
    consumer_count = rng.integers(2, 6, n).astype(float)
    downstream_latency = rng.normal(35.0, 4.0, n)
    consumer_throughput = np.zeros(n)
    queue_depth = np.zeros(n)
    for t in range(1, n):
        consumer_throughput[t] = (
            28.0 * consumer_count[t - 1]
            - 0.8 * downstream_latency[t - 1]
            + rng.normal(0, 1.5)
        )
        queue_depth[t] = max(
            0.0,
            0.60 * queue_depth[t - 1]
            + 0.90 * producer_rate[t - 1]
            - 0.85 * consumer_throughput[t - 1]
            + rng.normal(0, 1.2),
        )

    records = [
        {
            "producer_rate": float(producer_rate[i]),
            "consumer_count": float(consumer_count[i]),
            "consumer_throughput": float(consumer_throughput[i]),
            "downstream_latency": float(downstream_latency[i]),
            "queue_depth": float(queue_depth[i]),
        }
        for i in range(n)
    ]

    tel = resolve_chat_telemetry(
        domain="queues",
        outcome_col="queue_depth",
        required_columns=["producer_rate", "consumer_count", "consumer_throughput", "downstream_latency", "queue_depth"],
        telemetry_records=records,
    )
    assert tel.is_real_telemetry is True
    assert tel.source == "broker_payload"

    _, res = _run_chat_pipeline(
        "Kafka message queue backlog on orders-events",
        session_id=902,
        telemetry=records,
        allow_unverified_ranker_for_tests=True,
    )
    exp = res["layer3_4_explanation"]
    assert exp["evidence_sections"]["forecast"] == "available"
