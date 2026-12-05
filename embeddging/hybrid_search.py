"""Hybrid search combining BGE-small-en-v1.5 + BM25 via Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Sequence

from embeddging.bm25 import BM25Retriever
from embeddging.chunker import DocumentChunk
from embeddging.embeddings import BGEEmbedder


@dataclass(frozen=True)
class RankedChunk:
    """Chunk with fused RRF score and component ranks."""

    chunk: DocumentChunk
    rrf_score: float
    dense_rank: int | None
    bm25_rank: int | None


def reciprocal_rank_fusion(
    dense_results: Sequence[tuple[int, float]],
    bm25_results: Sequence[tuple[int, float]],
    *,
    k: int = 60,
    top_k: int = 5,
) -> list[tuple[int, float, int | None, int | None]]:
    """Fuse dense semantic and BM25 keyword rankings using Reciprocal Rank Fusion.

    RRF(d) = sum(1 / (k + rank_i(d))) where rank is 1-based.
    """
    fused_scores: dict[int, float] = defaultdict(float)
    dense_ranks: dict[int, int] = {}
    bm25_ranks: dict[int, int] = {}

    for rank_idx, (doc_idx, _score) in enumerate(dense_results, start=1):
        dense_ranks[doc_idx] = rank_idx
        fused_scores[doc_idx] += 1.0 / (k + rank_idx)

    for rank_idx, (doc_idx, _score) in enumerate(bm25_results, start=1):
        bm25_ranks[doc_idx] = rank_idx
        fused_scores[doc_idx] += 1.0 / (k + rank_idx)

    ordered = sorted(fused_scores.items(), key=lambda item: item[1], reverse=True)
    return [
        (
            doc_idx,
            round(score, 6),
            dense_ranks.get(doc_idx),
            bm25_ranks.get(doc_idx),
        )
        for doc_idx, score in ordered[:top_k]
    ]


class HybridSearchEngine:
    """Indexes DocumentChunks and retrieves top-k via BGE-small-en-v1.5 + BM25 + RRF."""

    def __init__(
        self,
        chunks: Sequence[DocumentChunk],
        *,
        embedder: BGEEmbedder | None = None,
        rrf_k: int = 60,
    ) -> None:
        self.chunks = list(chunks)
        self.rrf_k = rrf_k
        self.embedder = embedder or BGEEmbedder()
        texts = [c.text for c in self.chunks]
        self.bm25 = BM25Retriever(texts)
        self.corpus_embeddings = self.embedder.encode(texts, is_query=False)

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        candidate_k: int = 20,
    ) -> list[RankedChunk]:
        """Run dense + BM25 retrieval and combine rankings with RRF."""
        if not self.chunks:
            return []

        dense_hits = self.embedder.search(
            query, self.corpus_embeddings, top_k=candidate_k
        )
        bm25_hits = self.bm25.search(query, top_k=candidate_k)
        fused = reciprocal_rank_fusion(
            dense_hits,
            bm25_hits,
            k=self.rrf_k,
            top_k=top_k,
        )

        return [
            RankedChunk(
                chunk=self.chunks[doc_idx],
                rrf_score=rrf_score,
                dense_rank=dense_rank,
                bm25_rank=bm25_rank,
            )
            for doc_idx, rrf_score, dense_rank, bm25_rank in fused
        ]
