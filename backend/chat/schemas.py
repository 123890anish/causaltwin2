"""Pydantic schemas for persistent chat sessions and stubbed causal queries."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ChatSessionCreateInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    title: str = Field(default="New Chat", min_length=1, max_length=120)


class ChatQueryInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    prompt: str = Field(min_length=1, max_length=2000)
    session_id: int | None = Field(default=None, ge=1)
    test_case_id: str | None = Field(default=None, max_length=128)
    service: str | None = Field(default=None, max_length=128)
    horizon_steps: int = Field(default=12, ge=1, le=120)
    telemetry: list[dict[str, Any]] | None = None
    prometheus_url: str | None = None
    use_chronos: bool = False
    run_qwen_mcda: bool = True
    execute_testbed: bool = False
    max_candidates: int = Field(default=4, ge=1, le=12)
    shortlist_top_k: int = Field(default=2, ge=1, le=8)
    mcda_weights: dict[str, float] | None = None


class ChatMessageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    role: Literal["user", "assistant"]
    content: str
    created_at: datetime


class ChatSessionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    created_at: datetime
    updated_at: datetime
