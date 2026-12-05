"""Pydantic schema enforcing JSON object output from Qwen3-1.7B."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class QwenJsonResponse(BaseModel):
    """Structured JSON object returned for every Qwen3-1.7B query."""

    query: str
    answer: str
    confidence: Literal["high", "medium", "low"] = "medium"
    key_points: list[str] = Field(default_factory=list)
    cited_chunk_ids: list[str] = Field(default_factory=list)
    device: str = "cpu"
