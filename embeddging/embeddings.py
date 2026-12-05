"""Dense semantic embeddings using BAAI/bge-small-en-v1.5 on GPU/CPU via PyTorch."""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    import torch


class BGEEmbedder:
    """Encodes text chunks and queries with BAAI/bge-small-en-v1.5."""

    MODEL_NAME = "BAAI/bge-small-en-v1.5"
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        device: str | None = None,
    ) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    def encode(
        self,
        texts: Sequence[str],
        *,
        is_query: bool = False,
        batch_size: int = 32,
        max_length: int = 512,
    ) -> torch.Tensor:
        """Return L2-normalized embeddings tensor of shape (N, D)."""
        torch = self._torch
        import torch.nn.functional as F

        if not texts:
            return torch.empty((0, 384), dtype=torch.float32, device=self.device)

        prepared = (
            [f"{self.QUERY_PREFIX}{t}" for t in texts] if is_query else list(texts)
        )
        all_embeddings: list[torch.Tensor] = []

        with torch.inference_mode():
            for start in range(0, len(prepared), batch_size):
                batch = prepared[start : start + batch_size]
                encoded = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                ).to(self.device)

                outputs = self.model(**encoded)
                # BGE uses CLS token pooling followed by L2 normalization
                cls_embeddings = outputs.last_hidden_state[:, 0]
                normalized = F.normalize(cls_embeddings, p=2, dim=1)
                all_embeddings.append(normalized)

        return torch.cat(all_embeddings, dim=0)

    def search(
        self,
        query: str,
        corpus_embeddings: torch.Tensor,
        *,
        top_k: int = 10,
    ) -> list[tuple[int, float]]:
        """Return top_k (index, cosine_similarity) pairs sorted descending."""
        if corpus_embeddings.numel() == 0:
            return []

        torch = self._torch
        with torch.inference_mode():
            query_emb = self.encode([query], is_query=True)
            scores = torch.matmul(corpus_embeddings, query_emb.T).squeeze(1)
            k = min(top_k, scores.shape[0])
            top_scores, top_indices = torch.topk(scores, k=k)
        return [
            (int(idx), float(score))
            for idx, score in zip(top_indices.tolist(), top_scores.tolist())
        ]
