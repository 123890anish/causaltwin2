"""Layer 1 (Understanding Layer) pytest suite."""

from __future__ import annotations

import pytest

from chat.views import _classify_incident_from_prompt, _infer_scenario_context
from embeddging.bm25 import BM25Retriever, tokenize_technical
from embeddging.chunker import chunk_documents, chunk_text
from embeddging.hybrid_search import reciprocal_rank_fusion
from transformer.qwen_runner import parse_qwen_json_output
from transformer.schemas import QwenJsonResponse


def test_chunking_empty_and_large_input() -> None:
    assert chunk_text("", source="empty") == []
    assert chunk_text("   \n\t  ", source="whitespace") == []

    large_text = " ".join(f"token_{i}" for i in range(1500))
    chunks = chunk_text(large_text, source="large_log", chunk_words=120, overlap_words=24)
    assert len(chunks) >= 14
    assert chunks[0].chunk_id == "large_log::chunk_0"
    assert chunks[0].source == "large_log"


def test_bm25_technical_tokenization_and_exact_matching(sample_runbook_docs) -> None:
    chunks = chunk_documents(sample_runbook_docs, chunk_words=80, overlap_words=10)
    bm25 = BM25Retriever([c.text for c in chunks])

    tokens = tokenize_technical("connection_waiting_time_ms on inventory-service v2.4")
    assert "connection_waiting_time_ms" in tokens
    assert "inventory-service" in tokens

    hits = bm25.search("connection_waiting_time_ms pool_size", top_k=3)
    assert len(hits) > 0
    assert chunks[hits[0][0]].source == "runbook_db_overload"


def test_bm25_no_relevant_results_returns_zero_scores(sample_runbook_docs) -> None:
    chunks = chunk_documents(sample_runbook_docs, chunk_words=80, overlap_words=10)
    bm25 = BM25Retriever([c.text for c in chunks])
    hits = bm25.search("quantum_entanglement_nonexistent_xyz", top_k=3)
    assert all(score == 0.0 for _, score in hits)


def test_rrf_fuses_dense_and_sparse_rankings() -> None:
    dense = [(2, 0.91), (0, 0.72), (1, 0.50)]
    sparse = [(0, 8.4), (2, 4.1), (1, 1.2)]
    fused = reciprocal_rank_fusion(dense, sparse, k=60, top_k=3)
    # Both doc 0 and doc 2 appear in top 2 of both lists; doc 1 is 3rd in both
    top_ids = {item[0] for item in fused[:2]}
    assert top_ids == {0, 2}
    assert fused[2][0] == 1


@pytest.mark.parametrize(
    "prompt,expected_service",
    [
        ("I have a problem in AWS deployment through the Bean pipeline", "aws-deployment-service"),
        ("PostgreSQL database connection pool query timeout", "postgres-db"),
        ("High p99 latency on payment-service", "payment-service"),
        ("Unknown service xyz-foo-bar is acting weird", "payment-service"),
    ],
)
def test_incident_classification_and_unknown_service_routing(prompt: str, expected_service: str) -> None:
    ctx = _infer_scenario_context(prompt)
    assert ctx["service"] == expected_service
    assert "treatment" in ctx and "outcome" in ctx


def test_qwen_json_output_handles_malformed_and_valid_responses() -> None:
    # Valid JSON wrapped in <think> and markdown fence
    valid_raw = (
        "<think>reasoning</think>\n"
        '```json\n{"answer": "Scale replicas.", "confidence": "high", '
        '"key_points": ["CPU > 80%"], "cited_chunk_ids": ["runbook_payment_latency::chunk_0"]}\n```'
    )
    parsed = parse_qwen_json_output(
        valid_raw,
        query="Why is payment-service slow?",
        fallback_chunk_ids=["fallback::0"],
        device="cuda:0",
    )
    assert isinstance(parsed, QwenJsonResponse)
    assert parsed.answer == "Scale replicas."
    assert parsed.confidence == "high"
    assert parsed.cited_chunk_ids == ["runbook_payment_latency::chunk_0"]

    # Malformed non-JSON output falls back safely to low confidence without crashing
    malformed = parse_qwen_json_output(
        "not valid json at all",
        query="Empty or broken response",
        fallback_chunk_ids=["fallback::0"],
    )
    assert malformed.confidence == "low"
    assert malformed.cited_chunk_ids == ["fallback::0"]
    assert malformed.answer == "not valid json at all"


def test_http_5xx_without_deployment_keywords_is_not_deployment_issue() -> None:
    cls = _classify_incident_from_prompt(
        "HTTP 5xx error rate spike on checkout-service",
        deployment_evidence=None,
    )
    assert cls["incident_classification"] == "runtime_request_or_latency_anomaly"
    assert cls["is_deployment_issue"] is False
