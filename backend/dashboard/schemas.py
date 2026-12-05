"""Pydantic schemas for dashboard query validation."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class MetricsQueryInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    limit: int = Field(default=60, ge=5, le=360)
    status: Literal["all", "healthy", "warning", "degraded"] = "all"


class RefreshPipelineInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    force: bool = True
