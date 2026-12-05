"""BM25 keyword retrieval for exact technical term matching."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Sequence

_TOKEN_RE = re.compile(r"[A-Za-z0-9_.-]+")


def tokenize_technical(text: str) -> list[str]:
    """Tokenize preserving technical identifiers, hyphens, and underscores."""
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


class BM25Retriever:
    """Okapi BM25 retriever (uses rank_bm25 if installed, else pure-Python fallback)."""

    def __init__(
        self,
        corpus_texts: Sequence[str],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.tokenized_corpus = [tokenize_technical(doc) for doc in corpus_texts]
        self.num_docs = len(self.tokenized_corpus)

        try:
            from rank_bm25 import BM25Okapi  # type: ignore

            self._bm25 = BM25Okapi(self.tokenized_corpus, k1=k1, b=b) if self.num_docs else None
        except ImportError:
            self._bm25 = None
            self._init_fallback()

    def _init_fallback(self) -> None:
        self._doc_freqs: list[Counter[str]] = [Counter(doc) for doc in self.tokenized_corpus]
        df: Counter[str] = Counter()
        for counts in self._doc_freqs:
            for term in counts:
                df[term] += 1
        self._idf = {
            term: math.log(1.0 + (self.num_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }
        lengths = [len(doc) for doc in self.tokenized_corpus]
        self._avgdl = sum(lengths) / self.num_docs if self.num_docs else 0.0

    def _score_fallback(self, query_tokens: list[str]) -> list[float]:
        scores = [0.0] * self.num_docs
        if not self.num_docs or not self._avgdl:
            return scores
        for idx, doc_counts in enumerate(self._doc_freqs):
            dl = sum(doc_counts.values())
            score = 0.0
            for term in query_tokens:
                if term not in doc_counts:
                    continue
                tf = doc_counts[term]
                idf = self._idf.get(term, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
                score += idf * ((tf * (self.k1 + 1.0)) / denom)
            scores[idx] = score
        return scores

    def search(self, query: str, *, top_k: int = 10) -> list[tuple[int, float]]:
        """Return top_k (index, bm25_score) pairs sorted descending."""
        if not self.num_docs:
            return []

        query_tokens = tokenize_technical(query)
        if self._bm25 is not None:
            raw_scores = self._bm25.get_scores(query_tokens)
            scores = [float(s) for s in raw_scores]
        else:
            scores = self._score_fallback(query_tokens)

        ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)
        return ranked[: min(top_k, len(ranked))]
