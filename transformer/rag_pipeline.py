"""End-to-end Hybrid Search (BGE + BM25 + RRF) -> Qwen3-1.7B JSON pipeline."""

from __future__ import annotations

import argparse
import json
from typing import Iterable

from embeddging.chunker import DocumentChunk, chunk_documents
from embeddging.hybrid_search import HybridSearchEngine
from transformer.qwen_runner import Qwen3Generator
from transformer.schemas import QwenJsonResponse
from transformer.timing import timed


class HybridQwenPipeline:
    """Connects embeddging.HybridSearchEngine with transformer.Qwen3Generator."""

    def __init__(
        self,
        chunks: list[DocumentChunk],
        *,
        load_in_4bit: bool = True,
        max_new_tokens: int = 96,
    ) -> None:
        self.search_engine = timed(
            "Index & embed chunks (BGE + BM25)",
            lambda: HybridSearchEngine(chunks),
        )
        self.generator = timed(
            "Load Qwen3-1.7B",
            lambda: Qwen3Generator(
                load_in_4bit=load_in_4bit,
                max_new_tokens=max_new_tokens,
            ),
        )

    def ask(self, query: str, *, top_k: int = 4) -> dict[str, object]:
        """Retrieve top_k RRF chunks and return Qwen3-1.7B output as a JSON dict."""
        ranked = timed(
            "1. Retrieval",
            lambda: self.search_engine.search(query, top_k=top_k),
        )
        result: QwenJsonResponse = self.generator.generate_json(query, ranked)
        return result.model_dump(mode="json")


def _sample_documents() -> Iterable[tuple[str, str]]:
    return [
        (
            "telemetry_guide",
            "CausalTwin monitors twin_load_pct, latency_ms, causal_drift_score, and "
            "throughput_rps across twin-node-a, twin-node-b, twin-node-c, and twin-node-d. "
            "A node is marked degraded when latency_ms >= 65.0 or causal_drift_score >= 0.25.",
        ),
        (
            "pipeline_arch",
            "The data_pipeline uses chunked ingestion, deterministic preprocessing, and an "
            "in-memory TTL cache. Hybrid retrieval combines BAAI/bge-small-en-v1.5 dense "
            "embeddings with BM25 keyword retrieval using Reciprocal Rank Fusion (RRF).",
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Hybrid Search + Qwen3-1.7B JSON query")
    parser.add_argument("--query", required=True, help="Question to answer")
    parser.add_argument("--top-k", type=int, default=4, help="Number of RRF chunks")
    parser.add_argument("--max-new-tokens", type=int, default=96, help="Max tokens to generate")
    parser.add_argument("--no-4bit", dest="use_4bit", action="store_false", default=True, help="Disable 4-bit bitsandbytes quantization")
    args = parser.parse_args()

    chunks = chunk_documents(_sample_documents())
    pipeline = HybridQwenPipeline(
        chunks,
        load_in_4bit=args.use_4bit,
        max_new_tokens=args.max_new_tokens,
    )
    json_output = pipeline.ask(args.query, top_k=args.top_k)
    print(json.dumps(json_output, indent=2))


if __name__ == "__main__":
    main()
