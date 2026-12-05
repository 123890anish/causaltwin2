"""Text chunking, BGE-small-en-v1.5 embeddings, BM25, and RRF hybrid search."""

from embeddging.bm25 import BM25Retriever
from embeddging.chunker import DocumentChunk, chunk_documents, chunk_text

try:
    from embeddging.embeddings import BGEEmbedder
    from embeddging.hybrid_search import (
        HybridSearchEngine,
        RankedChunk,
        reciprocal_rank_fusion,
    )
except ImportError:  # pragma: no cover
    BGEEmbedder = None  # type: ignore[assignment,misc]
    HybridSearchEngine = None  # type: ignore[assignment,misc]
    RankedChunk = None  # type: ignore[assignment,misc]
    reciprocal_rank_fusion = None  # type: ignore[assignment]

__all__ = [
    "BGEEmbedder",
    "BM25Retriever",
    "DocumentChunk",
    "HybridSearchEngine",
    "RankedChunk",
    "chunk_documents",
    "chunk_text",
    "reciprocal_rank_fusion",
]
