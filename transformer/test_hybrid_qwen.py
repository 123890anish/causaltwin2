"""Unit tests for chunking, BM25, RRF fusion, and Qwen3 JSON parsing."""

from embeddging.bm25 import BM25Retriever
from embeddging.chunker import chunk_documents
from embeddging.hybrid_search import reciprocal_rank_fusion
from transformer.schemas import QwenJsonResponse


def test_chunk_bm25_and_rrf_fusion() -> None:
    docs = [
        (
            "doc_a",
            "CausalTwin monitors latency_ms and causal_drift_score on twin-node-a.",
        ),
        ("doc_b", "BGE-small-en-v1.5 and BM25 combine via Reciprocal Rank Fusion."),
        ("doc_c", "Unrelated weather forecast for tomorrow morning."),
    ]
    chunks = chunk_documents(docs, chunk_words=20, overlap_words=5)
    assert len(chunks) == 3

    bm25 = BM25Retriever([c.text for c in chunks])
    bm25_hits = bm25.search("Reciprocal Rank Fusion BM25", top_k=3)
    assert bm25_hits[0][0] == 1  # doc_b

    dense_hits = [(1, 0.91), (0, 0.62), (2, 0.10)]
    fused = reciprocal_rank_fusion(dense_hits, bm25_hits, k=60, top_k=2)
    assert fused[0][0] == 1
    assert fused[0][1] > fused[1][1]


def test_qwen_json_schema_validation() -> None:
    from transformer.qwen_runner import parse_qwen_json_output

    raw = (
        "<think>internal reasoning</think>\n"
        '```json\n{"answer": "Node degraded at 65ms.", "confidence": "high", '
        '"key_points": ["latency_ms >= 65.0"], "cited_chunk_ids": ["doc_a::chunk_0"]}\n```'
    )
    model = parse_qwen_json_output(
        raw,
        query="When is a node degraded?",
        fallback_chunk_ids=["doc_a::chunk_0"],
        device="cuda:0",
    )
    assert isinstance(model, QwenJsonResponse)
    assert model.answer == "Node degraded at 65ms."
    assert model.confidence == "high"
    assert model.cited_chunk_ids == ["doc_a::chunk_0"]
    assert model.device == "cuda:0"
