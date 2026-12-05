"""Word-window chunking utilities for embedding and keyword indexing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable


@dataclass(frozen=True)
class DocumentChunk:
    """Single indexed text chunk with metadata."""

    chunk_id: str
    text: str
    source: str = "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)


def chunk_text(
    text: str,
    *,
    source: str = "document",
    chunk_words: int = 120,
    overlap_words: int = 24,
    metadata: dict[str, Any] | None = None,
) -> list[DocumentChunk]:
    """Split text into overlapping word-based chunks."""
    words = text.split()
    if not words:
        return []

    step = max(1, chunk_words - overlap_words)
    chunks: list[DocumentChunk] = []
    for idx, start in enumerate(range(0, len(words), step)):
        window = words[start : start + chunk_words]
        chunks.append(
            DocumentChunk(
                chunk_id=f"{source}::chunk_{idx}",
                text=" ".join(window),
                source=source,
                metadata=dict(metadata or {}),
            )
        )
        if start + chunk_words >= len(words):
            break
    return chunks


def chunk_yaml_or_structured(
    text: str,
    *,
    source: str = "manifest",
    max_words: int = 320,
    metadata: dict[str, Any] | None = None,
) -> list[DocumentChunk]:
    """Syntax-aware chunker keeping YAML documents/sections and coupled fields intact within 512 tokens."""
    stripped = text.strip()
    if not stripped:
        return []

    # Split multi-document YAML on '---' first, keeping each resource manifest intact if <= max_words
    raw_docs = [doc.strip() for doc in stripped.split("\n---") if doc.strip()]
    chunks: list[DocumentChunk] = []
    chunk_idx = 0
    for doc in raw_docs:
        words = doc.split()
        if len(words) <= max_words:
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{source}::chunk_{chunk_idx}",
                    text=doc,
                    source=source,
                    metadata={**dict(metadata or {}), "syntax_aware": True},
                )
            )
            chunk_idx += 1
        else:
            # Split by top-level YAML keys or blank lines so coupled sub-blocks (selector/ports) stay together
            lines = doc.splitlines()
            buf: list[str] = []
            buf_words = 0
            for line in lines:
                line_words = len(line.split())
                is_top_key = bool(line) and not line[0].isspace() and ":" in line
                if buf and is_top_key and (buf_words + line_words > max_words):
                    chunks.append(
                        DocumentChunk(
                            chunk_id=f"{source}::chunk_{chunk_idx}",
                            text="\n".join(buf),
                            source=source,
                            metadata={**dict(metadata or {}), "syntax_aware": True},
                        )
                    )
                    chunk_idx += 1
                    buf = []
                    buf_words = 0
                buf.append(line)
                buf_words += line_words
            if buf:
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{source}::chunk_{chunk_idx}",
                        text="\n".join(buf),
                        source=source,
                        metadata={**dict(metadata or {}), "syntax_aware": True},
                    )
                )
                chunk_idx += 1
    return chunks


def chunk_documents(
    documents: Iterable[tuple[str, str]],
    *,
    chunk_words: int = 120,
    overlap_words: int = 24,
) -> list[DocumentChunk]:
    """Chunk an iterable of (source_name, text) pairs, using syntax-aware chunking for YAML/K8s."""
    all_chunks: list[DocumentChunk] = []
    for source, text in documents:
        is_yaml = "apiVersion:" in text or "kind:" in text or "\n---" in text or "Events:" in text
        if is_yaml:
            all_chunks.extend(chunk_yaml_or_structured(text, source=source))
        else:
            all_chunks.extend(
                chunk_text(
                    text,
                source=source,
                chunk_words=chunk_words,
                overlap_words=overlap_words,
            )
        )
    return all_chunks
