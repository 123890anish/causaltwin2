"""Strict Pydantic input/output contracts for the Causal Analysis Layer."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class EvidenceStatus(StrEnum):
    CORRELATION_ONLY = "CORRELATION_ONLY"
    CANDIDATE_CAUSAL_RELATIONSHIP = "CANDIDATE_CAUSAL_RELATIONSHIP"
    EFFECT_IDENTIFIED = "EFFECT_IDENTIFIED"
    EFFECT_ESTIMATED = "EFFECT_ESTIMATED"
    EXPERIMENTALLY_SUPPORTED = "EXPERIMENTALLY_SUPPORTED"
    NOT_IDENTIFIABLE = "NOT_IDENTIFIABLE"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


class ScenarioCategory(StrEnum):
    MICROSERVICE_LATENCY = "MICROSERVICE_LATENCY"
    CASCADING_FAILURES = "CASCADING_FAILURES"
    CPU_MEMORY_BOTTLENECKS = "CPU_MEMORY_BOTTLENECKS"
    DATABASE_OVERLOAD = "DATABASE_OVERLOAD"
    DEPLOYMENT_FAILURES = "DEPLOYMENT_FAILURES"


class TelemetrySubmitInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    incident_id: str = Field(min_length=1, max_length=64)
    scenario_category: ScenarioCategory
    records: list[dict[str, Any]] = Field(min_length=1)
    service_dependencies: list[tuple[str, str]] = Field(default_factory=list)
    is_experimental_data: bool = False
    sampling_interval_seconds: int | None = Field(default=None, ge=1, le=3600)
    cutoff_timestamp: datetime | None = None


class AnalysisRequestInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    incident_id: str = Field(min_length=1, max_length=64)
    dataset_id: int | None = Field(default=None, ge=1)
    scenario_category: ScenarioCategory | None = None
    algorithm: Literal["auto", "pcmci", "pcmci_plus"] = "auto"
    ci_test: Literal["auto", "parcorr", "gpdc", "cmiknn"] = "auto"
    tau_max: int = Field(default=3, ge=1, le=12)
    alpha_level: float = Field(default=0.05, gt=0.0, lt=0.5)
    fdr_method: Literal["fdr_bh", "bonferroni", "none"] = "fdr_bh"
    treatment: str | None = None
    outcome: str | None = None
    common_causes: list[str] = Field(default_factory=list)
    random_seed: int = Field(default=42, ge=0)


class EffectEvaluationInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    incident_id: str = Field(min_length=1, max_length=64)
    analysis_id: int | None = Field(default=None, ge=1)
    treatment: str = Field(min_length=1, max_length=64)
    outcome: str = Field(min_length=1, max_length=64)
    common_causes: list[str] = Field(default_factory=list)
    is_experimental_data: bool = False
    random_seed: int = Field(default=42, ge=0)


class DiscoveredRelationshipOut(BaseModel):
    source_variable: str
    target_variable: str
    time_lag: int
    edge_type: Literal["directed", "unresolved_contemporaneous"]
    test_statistic: float
    p_value: float
    adjusted_p_value: float | None = None
    selected_method: str
    ci_test_used: str
    supporting_observations: int
    discovery_status: str


class RefutationResultOut(BaseModel):
    refuter_name: str
    passed: bool | None = None
    estimated_effect: float | None = None
    refuted_effect: float | None = None
    p_value: float | None = None
    details: str


class CausalAnalysisReport(BaseModel):
    incident_id: str
    analysis_id: str
    scenario_category: ScenarioCategory
    variables_analyzed: list[str]
    preprocessing_summary: dict[str, Any]
    algorithm_used: str
    conditional_independence_test_used: str
    causal_assumptions: list[str]
    discovered_relationships: list[DiscoveredRelationshipOut]
    statistical_evidence: dict[str, Any]
    graph_representation: dict[str, Any]
    proposed_treatment: str | None = None
    proposed_outcome: str | None = None
    identifiability_status: str
    estimated_causal_effect: dict[str, Any] | None = None
    refutation_results: list[RefutationResultOut] = Field(default_factory=list)
    overall_evidence_status: EvidenceStatus
    limitations: list[str]
