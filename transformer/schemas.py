"""Pydantic schemas enforcing structured JSON output from Qwen3-1.7B and candidate validation."""

from __future__ import annotations

from enum import Enum
import json
import math
from typing import Any, Literal, Mapping, Sequence

try:
    from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator
except ImportError:  # pragma: no cover - stdlib fallback when pydantic is not installed in container
    class ValidationError(ValueError):  # type: ignore[no-redef]
        pass

    def ConfigDict(**kwargs: Any) -> dict[str, Any]:  # type: ignore[no-redef]
        return dict(kwargs)

    class _FieldSpec:
        def __init__(
            self,
            default: Any = ...,
            *,
            default_factory: Any = None,
            min_length: int | None = None,
            max_length: int | None = None,
        ) -> None:
            self.default = default
            self.default_factory = default_factory
            self.min_length = min_length
            self.max_length = max_length

    def Field(  # type: ignore[no-redef]
        default: Any = ...,
        *,
        default_factory: Any = None,
        min_length: int | None = None,
        max_length: int | None = None,
        **_: Any,
    ) -> Any:
        return _FieldSpec(
            default,
            default_factory=default_factory,
            min_length=min_length,
            max_length=max_length,
        )

    def field_validator(*field_names: str, **_: Any):  # type: ignore[no-redef]
        def _decorator(fn: Any) -> Any:
            target = fn.__func__ if isinstance(fn, classmethod) else fn
            setattr(target, "_pydantic_field_validators_", field_names)
            return classmethod(target)

        return _decorator

    def model_validator(*, mode: str = "after", **_: Any):  # type: ignore[no-redef]
        def _decorator(fn: Any) -> Any:
            setattr(fn, "_pydantic_model_validator_", mode)
            return fn

        return _decorator

    class BaseModel:  # type: ignore[no-redef]
        model_config: dict[str, Any] = {}

        def __init__(self, **data: Any) -> None:
            cls = self.__class__
            annotations = getattr(cls, "__annotations__", {})
            if cls.model_config.get("extra") == "forbid":
                unknown = set(data.keys()) - set(annotations.keys())
                if unknown:
                    raise ValidationError(f"Extra inputs are not permitted: {sorted(unknown)}")

            for name, ann in annotations.items():
                if name == "model_config":
                    continue
                class_attr = getattr(cls, name, ...)
                if name in data:
                    val = data[name]
                elif isinstance(class_attr, _FieldSpec):
                    if class_attr.default_factory is not None:
                        val = class_attr.default_factory()
                    elif class_attr.default is not ...:
                        val = class_attr.default
                    else:
                        raise ValidationError(f"Field required: {name}")
                elif class_attr is not ...:
                    val = class_attr
                else:
                    raise ValidationError(f"Field required: {name}")

                val = self._coerce_field(name, ann, val, class_attr if isinstance(class_attr, _FieldSpec) else None)
                setattr(self, name, val)

            # Run field validators
            for attr_name in dir(cls):
                attr = getattr(cls, attr_name, None)
                func = getattr(attr, "__func__", attr)
                fields = getattr(func, "_pydantic_field_validators_", None)
                if fields:
                    for f_name in fields:
                        if hasattr(self, f_name):
                            try:
                                setattr(self, f_name, attr(getattr(self, f_name)))
                            except (ValueError, TypeError) as exc:
                                raise ValidationError(str(exc)) from exc

            # Run model validators
            for attr_name in dir(cls):
                attr = getattr(cls, attr_name, None)
                if getattr(attr, "_pydantic_model_validator_", None) == "after":
                    try:
                        attr(self)
                    except (ValueError, TypeError) as exc:
                        raise ValidationError(str(exc)) from exc

        @classmethod
        def _coerce_field(cls, name: str, ann: Any, val: Any, spec: _FieldSpec | None) -> Any:
            ann_str = str(ann)
            if "MetricImpactSpec" in ann_str and isinstance(val, Mapping):
                val = MetricImpactSpec(**dict(val))
            elif "RootCauseHypothesis" in ann_str and isinstance(val, list):
                val = [
                    item if isinstance(item, RootCauseHypothesis) else RootCauseHypothesis(**dict(item))
                    for item in val
                ]
            elif "CandidateSolution" in ann_str and isinstance(val, list):
                val = [
                    item if isinstance(item, CandidateSolution) else CandidateSolution(**dict(item))
                    for item in val
                ]
            elif "CandidateSolution" in ann_str and isinstance(val, Mapping):
                val = CandidateSolution(**dict(val))
            elif "CandidateLifecycleStatus" in ann_str and isinstance(val, str) and not isinstance(val, CandidateLifecycleStatus):
                try:
                    val = CandidateLifecycleStatus(val)
                except ValueError as exc:
                    raise ValidationError(f"Invalid status for {name}: {val}") from exc
            if spec is not None and isinstance(val, str):
                if spec.min_length is not None and len(val) < spec.min_length:
                    raise ValidationError(f"String '{name}' is shorter than min_length={spec.min_length}")
                if spec.max_length is not None and len(val) > spec.max_length:
                    raise ValidationError(f"String '{name}' exceeds max_length={spec.max_length}")
            return val

        @classmethod
        def model_validate(cls, obj: Any) -> Any:
            if isinstance(obj, cls):
                return obj
            if not isinstance(obj, Mapping):
                raise ValidationError(f"Expected mapping for {cls.__name__}, got {type(obj).__name__}")
            return cls(**dict(obj))

        def model_copy(self, *, update: Mapping[str, Any] | None = None) -> Any:
            d = self.model_dump()
            if update:
                d.update(update)
            return self.__class__(**d)

        def model_dump(self, *, mode: str | None = None, **_: Any) -> dict[str, Any]:
            def _dump(v: Any) -> Any:
                if isinstance(v, BaseModel):
                    return v.model_dump(mode=mode)
                if isinstance(v, Enum):
                    return v.value
                if isinstance(v, list):
                    return [_dump(x) for x in v]
                if isinstance(v, dict):
                    return {k: _dump(val) for k, val in v.items()}
                return v

            annotations = getattr(self.__class__, "__annotations__", {})
            return {
                k: _dump(getattr(self, k))
                for k in annotations
                if k != "model_config" and hasattr(self, k)
            }

from NNR.enums import InterventionType, InterventionValidationError, canonicalize_intervention


class QwenJsonResponse(BaseModel):
    """Structured JSON object returned for every Qwen3-1.7B query."""

    query: str
    answer: str
    confidence: Literal["high", "medium", "low"] = "medium"
    key_points: list[str] = Field(default_factory=list)
    cited_chunk_ids: list[str] = Field(default_factory=list)
    device: str = "cpu"


class CandidateLifecycleStatus(str, Enum):
    """Explicit lifecycle and verification status labels for candidate solutions."""

    GENERATED = "GENERATED"
    VALIDATION_FAILED = "VALIDATION_FAILED"
    SAFE_TO_TEST = "SAFE_TO_TEST"
    EXPERIMENT_RUNNING = "EXPERIMENT_RUNNING"
    EXPERIMENT_FAILED = "EXPERIMENT_FAILED"
    MEASURED = "MEASURED"
    UNVERIFIED = "UNVERIFIED"
    SELECTED = "SELECTED"
    REJECTED = "REJECTED"
    NO_VALIDATED_SOLUTION = "NO_VALIDATED_SOLUTION"


ValueBasis = Literal["measured", "model_estimate", "assumption", "missing"]

ALLOWED_METRIC_UNITS: dict[str, frozenset[str]] = {
    "expected_latency_impact": frozenset({"ms"}),
    "expected_cpu_impact": frozenset({"%", "pct"}),
    "expected_memory_impact": frozenset({"%", "pct", "MB"}),
    "expected_error_rate_impact": frozenset({"%", "pct", "ratio"}),
    "expected_throughput_impact": frozenset({"rps"}),
    "resource_cost": frozenset({"USD/hr", "usd/hr"}),
}

UNSAFE_INTERVENTION_TOKENS: frozenset[str] = frozenset(
    {
        "delete_database",
        "drop_table",
        "drop_database",
        "rm_rf",
        "terminate_cluster",
        "delete_namespace",
        "disable_auth",
        "disable_tls",
        "flush_all_production",
        "kill_all_nodes",
    }
)

SUPPORTED_PARAMETER_KEYS: dict[str, frozenset[str]] = {
    InterventionType.REPLICA_SCALING.value: frozenset(
        {"replicas", "replica_delta", "current_replicas", "target_service", "service"}
    ),
    InterventionType.RATE_LIMITING.value: frozenset(
        {"rate_limit_frac", "rps_cap", "burst_limit", "target_service", "service"}
    ),
    InterventionType.TRAFFIC_SHIFTING.value: frozenset(
        {"traffic_shift_frac", "target_service", "destination_service", "service"}
    ),
    InterventionType.PARAMETER_TUNING.value: frozenset(
        {
            "pool_size",
            "cpu_limit",
            "mem_limit",
            "timeout_ms",
            "consumer_count",
            "batch_size",
            "target_service",
            "service",
        }
    ),
}


class MetricImpactSpec(BaseModel):
    """Explicitly typed metric impact with unit and provenance basis.

    Distinguishes:
    - ``measured``: Measured values from telemetry or controlled testbed execution.
    - ``model_estimate``: Model-generated estimates (e.g. Qwen3 or mechanistic formula).
    - ``assumption``: Unverified operational assumption.
    - ``missing``: Unknown or missing value (``value`` MUST be ``None``, never silently 0).
    """

    model_config = ConfigDict(extra="forbid")

    value: float | None = None
    unit: str = Field(min_length=1, max_length=24)
    basis: ValueBasis = "model_estimate"
    direction: Literal["decrease", "increase", "unchanged", "unknown"] = "unknown"

    @field_validator("value")
    @classmethod
    def _check_finite_value(cls, v: float | None) -> float | None:
        if v is not None and (not isinstance(v, (int, float)) or not math.isfinite(float(v))):
            raise ValueError("MetricImpactSpec.value must be finite or None")
        return float(v) if v is not None else None

    @model_validator(mode="after")
    def _enforce_missing_vs_numeric_consistency(self) -> MetricImpactSpec:
        if self.basis == "missing" and self.value is not None:
            raise ValueError(
                "Missing metric impact must have value=None (never silently replaced with zero or a number)."
            )
        if self.value is None and self.basis != "missing":
            raise ValueError(
                f"Metric impact with value=None must declare basis='missing', got basis='{self.basis}'."
            )
        return self


class RootCauseHypothesis(BaseModel):
    """Structured root-cause hypothesis produced by Qwen3."""

    model_config = ConfigDict(extra="forbid")

    hypothesis_id: str = Field(min_length=1, max_length=64)
    root_cause_hypothesis: str = Field(min_length=3)
    reasoning: str = Field(min_length=3)
    supporting_evidence: list[str] = Field(default_factory=list)
    evidence_status: Literal["measured", "unverified", "insufficient_evidence", "unknown"] = "unverified"


class CandidateSolution(BaseModel):
    """Centralized Phase 3 candidate solution schema."""

    model_config = ConfigDict(extra="forbid")

    candidate_id: str = Field(min_length=1, max_length=64)
    root_cause_hypothesis: str = Field(min_length=3)
    supporting_evidence: list[str] = Field(default_factory=list)
    intervention_name: str = Field(min_length=1, max_length=64)
    intervention_parameters: dict[str, Any] = Field(default_factory=dict)
    explanation: str = Field(min_length=3)
    expected_latency_impact: MetricImpactSpec
    expected_cpu_impact: MetricImpactSpec
    expected_memory_impact: MetricImpactSpec
    expected_error_rate_impact: MetricImpactSpec
    expected_throughput_impact: MetricImpactSpec
    resource_cost: MetricImpactSpec
    execution_risk: Literal["low", "medium", "high", "critical", "unknown"] = "medium"
    prerequisites: list[str] = Field(default_factory=list)
    safety_constraints: list[str] = Field(default_factory=list)
    validation_plan: dict[str, Any] = Field(default_factory=dict)
    rollback_plan: dict[str, Any] = Field(default_factory=dict)
    evidence_status: CandidateLifecycleStatus = CandidateLifecycleStatus.GENERATED


class QwenDecisionGenerationResponse(BaseModel):
    """Structured multi-hypothesis, multi-candidate response from Qwen3-1.7B."""

    model_config = ConfigDict(extra="forbid")

    test_case_id: str = Field(min_length=1, max_length=128)
    service: str = Field(min_length=1, max_length=128)
    model_name: str = "Qwen/Qwen3-1.7B"
    root_cause_hypotheses: list[RootCauseHypothesis] = Field(default_factory=list)
    candidates: list[CandidateSolution] = Field(default_factory=list)
    insufficient_evidence_fields: list[str] = Field(default_factory=list)
    generation_notes: str = ""
    device: str = "cpu"


class CandidateValidationOutcome(BaseModel):
    """Deterministic validation result for a single CandidateSolution."""

    model_config = ConfigDict(extra="forbid")

    candidate_id: str
    canonical_intervention: str | None = None
    valid: bool
    safe_to_test: bool
    status: CandidateLifecycleStatus
    rejection_reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    candidate: CandidateSolution


def _canonical_param_signature(intervention_name: str, params: Mapping[str, Any]) -> str:
    filtered = {
        str(k): params[k]
        for k in sorted(params.keys())
        if k not in {"service", "target_service"}
    }
    return f"{intervention_name}:{json.dumps(filtered, sort_keys=True, default=str)}"


def validate_candidate_solution(
    candidate: CandidateSolution,
    *,
    limits: Any | None = None,
    allow_pre_measured: bool = False,
    current_state: Mapping[str, Any] | None = None,
) -> CandidateValidationOutcome:
    """Validate a single candidate solution for schema, units, safety, feasibility, and anti-hallucination rules."""

    reasons: list[str] = []
    warnings: list[str] = []
    state = dict(current_state or {})

    # 1. Anti-hallucination rule: Qwen3 must never directly declare an intervention SELECTED or MEASURED
    # or fabricate measured metric impacts prior to experimental verification.
    if not allow_pre_measured:
        if candidate.evidence_status == CandidateLifecycleStatus.SELECTED:
            reasons.append("HALLUCINATED_SELECTION:LLM cannot directly declare a candidate SELECTED")
        if candidate.evidence_status == CandidateLifecycleStatus.MEASURED:
            reasons.append("HALLUCINATED_MEASUREMENT:LLM cannot declare evidence_status=MEASURED before testbed execution")

    metric_fields: tuple[tuple[str, MetricImpactSpec], ...] = (
        ("expected_latency_impact", candidate.expected_latency_impact),
        ("expected_cpu_impact", candidate.expected_cpu_impact),
        ("expected_memory_impact", candidate.expected_memory_impact),
        ("expected_error_rate_impact", candidate.expected_error_rate_impact),
        ("expected_throughput_impact", candidate.expected_throughput_impact),
        ("resource_cost", candidate.resource_cost),
    )

    for field_name, spec in metric_fields:
        allowed_units = ALLOWED_METRIC_UNITS[field_name]
        if spec.unit not in allowed_units:
            reasons.append(
                f"INVALID_UNIT:{field_name} has unit '{spec.unit}', expected one of {sorted(allowed_units)}"
            )
        if not allow_pre_measured and spec.basis == "measured":
            reasons.append(
                f"HALLUCINATED_MEASUREMENT:{field_name} claims basis='measured' without testbed experiment evidence"
            )

    # 2. Check for unsafe / destructive intervention tokens
    raw_name_lower = candidate.intervention_name.strip().lower()
    if raw_name_lower in UNSAFE_INTERVENTION_TOKENS or any(
        tok in raw_name_lower for tok in ("drop_", "delete_", "destroy_", "disable_auth", "kill_all")
    ):
        reasons.append(f"UNSAFE_INTERVENTION:{candidate.intervention_name}")

    # 3. Canonical intervention type & supported parameters
    canonical_name: str | None = None
    try:
        canonical_enum = canonicalize_intervention(
            candidate.intervention_name, field="intervention_name"
        )
        canonical_name = canonical_enum.value
    except InterventionValidationError as exc:
        reasons.append(f"UNSUPPORTED_INTERVENTION:{exc}")

    params = candidate.intervention_parameters or {}
    if not params:
        reasons.append("MISSING_PARAMETERS:intervention_parameters cannot be empty")
    elif canonical_name is not None:
        allowed_keys = SUPPORTED_PARAMETER_KEYS.get(canonical_name, frozenset())
        unsupported_keys = [k for k in params.keys() if k not in allowed_keys]
        if unsupported_keys:
            reasons.append(
                f"UNSUPPORTED_PARAMETERS:{canonical_name} does not support keys {sorted(unsupported_keys)}"
            )

    # 4. Parameter bounds & operational feasibility against OperationalLimits
    if canonical_name == InterventionType.REPLICA_SCALING.value:
        replicas = params.get("replicas")
        if replicas is None or not isinstance(replicas, (int, float)) or isinstance(replicas, bool):
            reasons.append("INVALID_PARAMETER:replica_scaling requires numeric 'replicas'")
        else:
            rep_int = int(replicas)
            if rep_int < 1:
                reasons.append("INFEASIBLE_RESOURCE:replicas must be >= 1")
            if limits is not None:
                if rep_int < int(getattr(limits, "min_replicas", 1)):
                    reasons.append(f"BELOW_MIN_REPLICAS:{rep_int}<{limits.min_replicas}")
                if rep_int > int(getattr(limits, "max_replicas", 64)):
                    reasons.append(f"REPLICA_LIMIT_EXCEEDED:{rep_int}>{limits.max_replicas}")
                cur_rep = int(state.get("replicas", params.get("current_replicas", getattr(limits, "min_replicas", 2))))
                max_step = int(getattr(limits, "max_replica_change", 10))
                if abs(rep_int - cur_rep) > max_step:
                    reasons.append(
                        f"REPLICA_STEP_LIMIT_EXCEEDED:|{rep_int}-{cur_rep}|>{max_step}"
                    )

    elif canonical_name == InterventionType.RATE_LIMITING.value:
        rl_frac = params.get("rate_limit_frac")
        if rl_frac is not None:
            if not isinstance(rl_frac, (int, float)) or isinstance(rl_frac, bool) or not (0.1 <= float(rl_frac) <= 1.0):
                reasons.append("INFEASIBLE_RESOURCE:rate_limit_frac must be in [0.1, 1.0]")
            elif float(rl_frac) < 0.5:
                reasons.append("UNSAFE_RATE_LIMIT:rate_limit_frac < 0.5 drops excessive traffic")

    elif canonical_name == InterventionType.TRAFFIC_SHIFTING.value:
        ts_frac = params.get("traffic_shift_frac")
        if ts_frac is None or not isinstance(ts_frac, (int, float)) or isinstance(ts_frac, bool) or not (0.0 < float(ts_frac) <= 1.0):
            reasons.append("INFEASIBLE_RESOURCE:traffic_shift_frac must be in (0.0, 1.0]")

    elif canonical_name == InterventionType.PARAMETER_TUNING.value:
        if "pool_size" in params:
            pool_val = params["pool_size"]
            if not isinstance(pool_val, (int, float)) or isinstance(pool_val, bool) or int(pool_val) < 1 or int(pool_val) > 500:
                reasons.append("INFEASIBLE_RESOURCE:pool_size must be in [1, 500]")
        if "cpu_limit" in params:
            cpu_val = params["cpu_limit"]
            if not isinstance(cpu_val, (int, float)) or isinstance(cpu_val, bool) or float(cpu_val) <= 0 or float(cpu_val) > 64.0:
                reasons.append("INFEASIBLE_RESOURCE:cpu_limit must be in (0, 64]")
        if "mem_limit" in params:
            mem_val = params["mem_limit"]
            if not isinstance(mem_val, (int, float)) or isinstance(mem_val, bool) or float(mem_val) < 64.0 or float(mem_val) > 65536.0:
                reasons.append("INFEASIBLE_RESOURCE:mem_limit must be in [64, 65536] MB")
        if "consumer_count" in params:
            cc_val = params["consumer_count"]
            if not isinstance(cc_val, (int, float)) or isinstance(cc_val, bool) or int(cc_val) < 1 or int(cc_val) > 64:
                reasons.append("INFEASIBLE_RESOURCE:consumer_count must be in [1, 64]")

    # 5. Check OperationalLimits allowed_actions & budget
    if limits is not None and canonical_name is not None:
        allowed_canonical: set[str] = set()
        for raw_allowed in getattr(limits, "allowed_actions", ()):
            try:
                allowed_canonical.add(canonicalize_intervention(raw_allowed).value)
            except InterventionValidationError:
                continue
        if allowed_canonical and canonical_name not in allowed_canonical:
            reasons.append(f"ACTION_NOT_ALLOWED:{canonical_name}")

        max_cost = getattr(limits, "max_hourly_cost", None)
        if (
            max_cost is not None
            and candidate.resource_cost.value is not None
            and candidate.resource_cost.value > float(max_cost)
        ):
            reasons.append(
                f"BUDGET_LIMIT_EXCEEDED:{candidate.resource_cost.value}>{max_cost}"
            )

    # 6. Execution risk, prerequisites, safety constraints, validation plan, rollback plan
    if candidate.execution_risk in ("critical", "unknown"):
        reasons.append(f"UNACCEPTABLE_EXECUTION_RISK:{candidate.execution_risk}")

    if not candidate.prerequisites or any(not str(p).strip() for p in candidate.prerequisites):
        reasons.append("MISSING_PREREQUISITES:prerequisites list must be non-empty")

    if not candidate.safety_constraints or any(not str(s).strip() for s in candidate.safety_constraints):
        reasons.append("MISSING_SAFETY_CONSTRAINTS:safety_constraints list must be non-empty")

    if not candidate.validation_plan or not candidate.validation_plan.get("required_metrics"):
        reasons.append("MISSING_VALIDATION_PLAN:validation_plan must define required_metrics")

    if not candidate.rollback_plan:
        reasons.append("MISSING_ROLLBACK_PLAN:rollback_plan cannot be empty")
    else:
        has_steps = bool(candidate.rollback_plan.get("steps") or candidate.rollback_plan.get("command"))
        is_reversible = candidate.rollback_plan.get("reversible", True) is not False
        if not has_steps:
            reasons.append("INCOMPLETE_ROLLBACK_PLAN:rollback_plan must specify steps or command")
        if not is_reversible:
            reasons.append("IRREVERSIBLE_INTERVENTION:rollback_plan marks intervention as not reversible")

    # 7. Supporting evidence check
    if not candidate.supporting_evidence:
        warnings.append("NO_SUPPORTING_EVIDENCE_LISTED")

    is_valid = len(reasons) == 0
    new_status = (
        CandidateLifecycleStatus.SAFE_TO_TEST
        if is_valid
        else CandidateLifecycleStatus.VALIDATION_FAILED
    )
    updated_candidate = candidate.model_copy(update={"evidence_status": new_status})

    return CandidateValidationOutcome(
        candidate_id=candidate.candidate_id,
        canonical_intervention=canonical_name,
        valid=is_valid,
        safe_to_test=is_valid,
        status=new_status,
        rejection_reasons=reasons,
        warnings=warnings,
        candidate=updated_candidate,
    )


def validate_candidate_batch(
    candidates: Sequence[CandidateSolution],
    *,
    limits: Any | None = None,
    allow_pre_measured: bool = False,
    current_state: Mapping[str, Any] | None = None,
) -> list[CandidateValidationOutcome]:
    """Validate a batch of candidates, rejecting duplicates, malformed, infeasible, or unsafe entries."""

    outcomes: list[CandidateValidationOutcome] = []
    seen_ids: set[str] = set()
    seen_signatures: set[str] = set()

    for cand in candidates:
        base_outcome = validate_candidate_solution(
            cand,
            limits=limits,
            allow_pre_measured=allow_pre_measured,
            current_state=current_state,
        )
        reasons = list(base_outcome.rejection_reasons)

        if cand.candidate_id in seen_ids:
            reasons.append(f"DUPLICATE_CANDIDATE_ID:{cand.candidate_id}")
        seen_ids.add(cand.candidate_id)

        sig_key = _canonical_param_signature(
            base_outcome.canonical_intervention or cand.intervention_name.strip().lower(),
            cand.intervention_parameters,
        )
        if sig_key in seen_signatures:
            reasons.append(f"DUPLICATE_INTERVENTION_SIGNATURE:{sig_key}")
        seen_signatures.add(sig_key)

        is_valid = len(reasons) == 0
        final_status = (
            CandidateLifecycleStatus.SAFE_TO_TEST
            if is_valid
            else CandidateLifecycleStatus.VALIDATION_FAILED
        )
        updated_cand = cand.model_copy(update={"evidence_status": final_status})
        outcomes.append(
            CandidateValidationOutcome(
                candidate_id=cand.candidate_id,
                canonical_intervention=base_outcome.canonical_intervention,
                valid=is_valid,
                safe_to_test=is_valid,
                status=final_status,
                rejection_reasons=reasons,
                warnings=base_outcome.warnings,
                candidate=updated_cand,
            )
        )

    return outcomes

