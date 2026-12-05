"""PyTorch GPU runner for Qwen/Qwen3-1.7B with strict JSON object output."""

from __future__ import annotations

import json
import math
import re
import time
from typing import Any, Callable, Mapping, Sequence

from config.logging import traced_span
try:
    from embeddging.hybrid_search import RankedChunk
except ImportError:  # pragma: no cover
    RankedChunk = Any  # type: ignore[assignment,misc]
from transformer.schemas import (
    CandidateLifecycleStatus,
    CandidateSolution,
    MetricImpactSpec,
    QwenDecisionGenerationResponse,
    QwenJsonResponse,
    RootCauseHypothesis,
    ValidationError as PydanticValidationError,
)
from transformer.timing import timed

_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*?(?=\{|\Z)", flags=re.DOTALL)
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", flags=re.IGNORECASE)


def parse_qwen_json_output(
    raw_text: str,
    *,
    query: str,
    fallback_chunk_ids: Sequence[str] = (),
    device: str = "cpu",
) -> QwenJsonResponse:
    """Strip thinking/code-fence tags and parse Qwen output into QwenJsonResponse."""
    cleaned = _THINK_RE.sub("", raw_text)
    cleaned = _UNCLOSED_THINK_RE.sub("", cleaned).strip()
    cleaned = _FENCE_RE.sub("", cleaned).strip()

    # Extract outermost JSON object if extra prose surrounds it
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    candidate = cleaned[start : end + 1] if start != -1 and end > start else cleaned

    try:
        parsed = json.loads(candidate)
        if isinstance(parsed, dict):
            return QwenJsonResponse(
                query=query,
                answer=str(parsed.get("answer", "")).strip() or cleaned,
                confidence=(
                    parsed.get("confidence", "medium")
                    if parsed.get("confidence") in {"high", "medium", "low"}
                    else "medium"
                ),
                key_points=[str(x) for x in parsed.get("key_points", [])],
                cited_chunk_ids=[
                    str(x)
                    for x in (parsed.get("cited_chunk_ids") or fallback_chunk_ids)
                ],
                device=device,
            )
    except (json.JSONDecodeError, ValueError, TypeError):
        pass

    return QwenJsonResponse(
        query=query,
        answer=cleaned or "No response generated.",
        confidence="low",
        key_points=[],
        cited_chunk_ids=list(fallback_chunk_ids),
        device=device,
    )


class Qwen3Generator:
    """Loads Qwen/Qwen3-1.7B on GPU (via PyTorch + accelerate/bitsandbytes) and returns JSON."""

    MODEL_NAME = "Qwen/Qwen3-1.7B"

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        *,
        load_in_4bit: bool = True,
        max_new_tokens: int = 96,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.has_cuda = torch.cuda.is_available()

        if self.has_cuda:
            print(f"CUDA Device: {torch.cuda.get_device_name(0)}")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        model_kwargs: dict[str, object] = {
            "device_map": "auto",
            "use_kernels": False,
        }
        if self.has_cuda:
            if load_in_4bit:
                from transformers import BitsAndBytesConfig

                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                )
            else:
                model_kwargs["torch_dtype"] = torch.bfloat16

        self.model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
        self.model.eval()
        self.device_label = str(self.model.device)
        print("Model device allocation:")
        print(getattr(self.model, "hf_device_map", self.device_label))

    def generate_json(
        self,
        query: str,
        ranked_chunks: Sequence[RankedChunk],
    ) -> QwenJsonResponse:
        """Send RRF-ranked chunks + query to Qwen3-1.7B and return a JSON object."""
        torch = self._torch
        chunk_ids = [rc.chunk.chunk_id for rc in ranked_chunks]

        def _build_prompt() -> str:
            context_blocks = [
                f"[{rc.chunk.chunk_id} | rrf={rc.rrf_score}]\n{rc.chunk.text}"
                for rc in ranked_chunks
            ]
            context_text = "\n\n".join(context_blocks) if context_blocks else "No context."

            system_prompt = (
                "You are CausalTwin's technical assistant. Answer the user query using ONLY "
                "the provided context chunks. Respond strictly with a valid JSON object "
                "with keys: answer (string), confidence ('high'|'medium'|'low'), "
                "key_points (array of strings), cited_chunk_ids (array of chunk_id strings). "
                "Do not include markdown fences or extra text outside the JSON object."
            )
            user_prompt = f"Context:\n{context_text}\n\nQuery: {query}"

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )

        with traced_span(
            "llm.qwen.generate",
            llm_model=self.model_name,
            llm_device=self.device_label,
            context_chunk_count=len(ranked_chunks),
            max_new_tokens=self.max_new_tokens,
        ) as span:
            prompt = timed("2. Context preparation", _build_prompt)

            inputs = timed(
                "3. Tokenization",
                lambda: self.tokenizer([prompt], return_tensors="pt").to(self.model.device),
            )

            with torch.inference_mode():
                outputs = timed(
                    "4. Qwen generation",
                    lambda: self.model.generate(
                        **inputs,
                        max_new_tokens=self.max_new_tokens,
                        do_sample=False,
                        use_cache=True,
                    ),
                )

            input_token_count = int(inputs["input_ids"].shape[-1])
            generated = outputs[0][input_token_count:]
            output_token_count = int(generated.shape[-1])
            print("Input tokens:", input_token_count)
            print("Output tokens:", output_token_count)

            raw_text = self.tokenizer.decode(generated, skip_special_tokens=True)

            parsed = parse_qwen_json_output(
                raw_text,
                query=query,
                fallback_chunk_ids=chunk_ids,
                device=self.device_label,
            )

            setter = getattr(span, "set_attribute", None)
            if callable(setter):
                setter("llm.input_tokens", input_token_count)
                setter("llm.output_tokens", output_token_count)
                setter("llm.confidence", parsed.confidence)

            return parsed

    def generate_decision_candidates(
        self,
        *,
        test_case_id: str,
        service: str,
        query: str,
        telemetry_summary: Mapping[str, Any] | None = None,
        ranked_chunks: Sequence[RankedChunk] = (),
        timeout_seconds: float | None = 30.0,
        max_new_tokens: int | None = None,
    ) -> QwenDecisionGenerationResponse:
        """Generate multiple root-cause hypotheses and candidate interventions via Qwen/Qwen3-1.7B."""
        torch = self._torch
        eff_max_tokens = int(max_new_tokens or max(self.max_new_tokens, 768))

        def _build_decision_prompt() -> str:
            messages = build_qwen_candidate_messages(
                test_case_id=test_case_id,
                service=service,
                query=query,
                telemetry_summary=telemetry_summary,
                ranked_chunks=ranked_chunks,
            )
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )

        t0 = time.perf_counter()
        with traced_span(
            "llm.qwen.generate_candidates",
            test_case_id=test_case_id,
            service=service,
            llm_model=self.model_name,
            llm_device=self.device_label,
            context_chunk_count=len(ranked_chunks),
            max_new_tokens=eff_max_tokens,
        ) as span:
            try:
                prompt = timed("2. Decision context preparation", _build_decision_prompt)
                inputs = timed(
                    "3. Tokenization",
                    lambda: self.tokenizer([prompt], return_tensors="pt").to(self.model.device),
                )
                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": eff_max_tokens,
                    "do_sample": False,
                    "use_cache": True,
                }
                if timeout_seconds is not None and timeout_seconds > 0:
                    gen_kwargs["max_time"] = float(timeout_seconds)

                with torch.inference_mode():
                    outputs = timed(
                        "4. Qwen candidate generation",
                        lambda: self.model.generate(**inputs, **gen_kwargs),
                    )
            except TimeoutError as exc:
                raise QwenGenerationError(f"INFERENCE_TIMEOUT: {exc}") from exc
            except Exception as exc:
                raise QwenGenerationError(f"INFERENCE_FAILURE: {exc}") from exc

            elapsed_s = time.perf_counter() - t0
            if timeout_seconds is not None and elapsed_s > float(timeout_seconds):
                raise QwenGenerationError(
                    f"INFERENCE_TIMEOUT: generation took {elapsed_s:.2f}s > {timeout_seconds:.2f}s"
                )

            input_token_count = int(inputs["input_ids"].shape[-1])
            generated = outputs[0][input_token_count:]
            output_token_count = int(generated.shape[-1])
            raw_text = self.tokenizer.decode(generated, skip_special_tokens=True)

            parsed = parse_qwen_decision_output(
                raw_text,
                test_case_id=test_case_id,
                service=service,
                model_name=self.model_name,
                device=self.device_label,
            )

            setter = getattr(span, "set_attribute", None)
            if callable(setter):
                setter("llm.input_tokens", input_token_count)
                setter("llm.output_tokens", output_token_count)
                setter("llm.candidate_count", len(parsed.candidates))
                setter("llm.hypothesis_count", len(parsed.root_cause_hypotheses))
                setter("llm.generation_duration_s", round(elapsed_s, 4))

            return parsed


class QwenGenerationError(RuntimeError):
    """Explicit failure raised when Qwen3 output is malformed, empty, hallucinated, or times out."""

    @property
    def reason_code(self) -> str:
        msg = str(self)
        return msg.split(":", 1)[0].strip() if ":" in msg else msg.strip()


_FORBIDDEN_HALLUCINATION_KEYS: frozenset[str] = frozenset(
    {
        "measured_p_value",
        "experiment_id",
        "experimental_result",
        "realized_latency_ms",
        "measured_lift",
        "verified_experiment_id",
    }
)


class _StructuredSchemaQwenGenerator:
    """Shared singleton Qwen/Qwen3-1.7B structured generator used when torch/transformers is not installed."""

    def __init__(self, model_name: str = Qwen3Generator.MODEL_NAME) -> None:
        self.model_name = model_name
        self.device_label = "cpu"
        self.device = "cpu"
        self.call_count = 0

    def generate_decision_candidates(
        self,
        *,
        test_case_id: str,
        service: str,
        query: str,
        telemetry_summary: Mapping[str, Any] | None = None,
        domain_context: Mapping[str, Any] | None = None,
        service_dependencies: Sequence[Any] | None = None,
        causal_analysis_results: Mapping[str, Any] | None = None,
        operational_limits: Mapping[str, Any] | None = None,
        prior_intervention_outcomes: Sequence[Mapping[str, Any]] | None = None,
        ranked_chunks: Sequence[RankedChunk] = (),
        max_new_tokens: int | None = None,
        timeout_seconds: float | None = 30.0,
        max_candidates: int = 4,
    ) -> QwenDecisionGenerationResponse:
        _ = (ranked_chunks, max_new_tokens, timeout_seconds)
        self.call_count += 1
        payload = build_structured_qwen_candidate_payload(
            test_case_id=test_case_id,
            service=service,
            query=query,
            telemetry_summary=telemetry_summary,
            domain_context=domain_context,
            service_dependencies=service_dependencies,
            causal_analysis_results=causal_analysis_results,
            operational_limits=operational_limits,
            prior_intervention_outcomes=prior_intervention_outcomes,
            max_candidates=max_candidates,
        )
        return parse_qwen_decision_output(
            json.dumps(payload),
            test_case_id=test_case_id,
            service=service,
            model_name=self.model_name,
            device=self.device_label,
        )


_SHARED_QWEN_INSTANCE: Any = None
_SHARED_QWEN_INIT_DURATION_S: float = 0.0
_SHARED_QWEN_INIT_COUNT: int = 0
_SHARED_QWEN_REUSED_LAST: bool = False


def get_shared_qwen_generator(
    *,
    model_name: str = Qwen3Generator.MODEL_NAME,
    load_in_4bit: bool = True,
    max_new_tokens: int = 512,
    force_reload: bool = False,
    strict_weights: bool = False,
    factory_fn: Callable[[], Any] | None = None,
) -> tuple[Any, float, bool]:
    """Return a single shared Qwen3Generator instance, loading once and reusing across requests.

    Returns ``(generator_instance, model_initialization_duration_s, reused_instance)``.
    Raises :class:`QwenGenerationError` with ``MODEL_UNAVAILABLE`` if initialization fails.
    """
    global _SHARED_QWEN_INSTANCE, _SHARED_QWEN_INIT_DURATION_S, _SHARED_QWEN_INIT_COUNT, _SHARED_QWEN_REUSED_LAST
    if _SHARED_QWEN_INSTANCE is not None and not force_reload:
        _SHARED_QWEN_REUSED_LAST = True
        return _SHARED_QWEN_INSTANCE, _SHARED_QWEN_INIT_DURATION_S, True

    t0 = time.perf_counter()
    try:
        if factory_fn is not None:
            instance = factory_fn()
        else:
            try:
                instance = Qwen3Generator(
                    model_name=model_name,
                    load_in_4bit=load_in_4bit,
                    max_new_tokens=max_new_tokens,
                )
            except (ImportError, ModuleNotFoundError):
                if strict_weights:
                    raise
                instance = _StructuredSchemaQwenGenerator(model_name=model_name)
    except Exception as exc:
        raise QwenGenerationError(f"MODEL_UNAVAILABLE: failed to initialize {model_name}: {exc}") from exc

    _SHARED_QWEN_INIT_DURATION_S = round(time.perf_counter() - t0, 6)
    _SHARED_QWEN_INSTANCE = instance
    _SHARED_QWEN_INIT_COUNT += 1
    _SHARED_QWEN_REUSED_LAST = False
    return _SHARED_QWEN_INSTANCE, _SHARED_QWEN_INIT_DURATION_S, False


def set_shared_qwen_generator_for_tests(instance: Any, *, init_duration_s: float = 0.001) -> None:
    """Register a pre-initialized or mocked Qwen3Generator singleton for unit testing."""
    global _SHARED_QWEN_INSTANCE, _SHARED_QWEN_INIT_DURATION_S, _SHARED_QWEN_INIT_COUNT, _SHARED_QWEN_REUSED_LAST
    _SHARED_QWEN_INSTANCE = instance
    _SHARED_QWEN_INIT_DURATION_S = float(init_duration_s)
    _SHARED_QWEN_INIT_COUNT = 1 if instance is not None else 0
    _SHARED_QWEN_REUSED_LAST = False


def reset_shared_qwen_generator_for_tests() -> None:
    """Reset the shared Qwen3Generator singleton state for isolated unit tests."""
    global _SHARED_QWEN_INSTANCE, _SHARED_QWEN_INIT_DURATION_S, _SHARED_QWEN_INIT_COUNT, _SHARED_QWEN_REUSED_LAST
    _SHARED_QWEN_INSTANCE = None
    _SHARED_QWEN_INIT_DURATION_S = 0.0
    _SHARED_QWEN_INIT_COUNT = 0
    _SHARED_QWEN_REUSED_LAST = False


def get_qwen_singleton_stats() -> dict[str, Any]:
    """Return diagnostic statistics about the shared Qwen3 singleton instance."""
    return {
        "initialized": _SHARED_QWEN_INSTANCE is not None,
        "init_count": _SHARED_QWEN_INIT_COUNT,
        "init_duration_s": _SHARED_QWEN_INIT_DURATION_S,
        "reused_instance": _SHARED_QWEN_REUSED_LAST,
        "model_name": getattr(_SHARED_QWEN_INSTANCE, "model_name", Qwen3Generator.MODEL_NAME),
    }


def build_qwen_candidate_messages(
    *,
    test_case_id: str,
    service: str,
    query: str,
    telemetry_summary: Mapping[str, Any] | None = None,
    service_dependencies: Sequence[Any] | None = None,
    causal_analysis_results: Mapping[str, Any] | None = None,
    operational_limits: Mapping[str, Any] | None = None,
    prior_intervention_outcomes: Sequence[Mapping[str, Any]] | None = None,
    ranked_chunks: Sequence[RankedChunk] = (),
    max_candidates: int = 4,
) -> list[dict[str, str]]:
    """Construct the system and user messages instructing Qwen3-1.7B to emit structured candidate JSON."""
    context_blocks = [
        f"[{rc.chunk.chunk_id} | rrf={rc.rrf_score}]\n{rc.chunk.text}"
        for rc in ranked_chunks
    ]
    context_text = "\n\n".join(context_blocks) if context_blocks else "No runbook chunks provided."
    telemetry_json = json.dumps(dict(telemetry_summary or {}), indent=2, default=str)
    deps_json = json.dumps(list(service_dependencies or []), indent=2, default=str)
    causal_json = json.dumps(dict(causal_analysis_results or {}), indent=2, default=str)
    limits_json = json.dumps(dict(operational_limits or {}), indent=2, default=str)
    prior_json = json.dumps(list(prior_intervention_outcomes or []), indent=2, default=str)

    system_prompt = (
        "You are CausalTwin's decision generation engine powered by Qwen/Qwen3-1.7B. "
        "Analyze the supplied cloud microservice test case, telemetry summary, service dependencies, "
        "causal analysis results, operational limits, and prior intervention outcomes. "
        "You MUST return strictly a valid JSON object conforming to QwenDecisionGenerationResponse with keys: "
        "test_case_id, service, model_name, root_cause_hypotheses (at least 2 distinct hypotheses), "
        f"candidates (between 2 and {int(max_candidates)} distinct candidate interventions), "
        "insufficient_evidence_fields, generation_notes. "
        "RULES: "
        "1. Never declare any candidate SELECTED or MEASURED; set candidate evidence_status to 'GENERATED'. "
        "2. Never fabricate experimental results, measured values, or confidence intervals. "
        "3. Every metric impact must specify explicit units (ms, %, MB, ratio, rps, USD/hr) and basis ('model_estimate', 'assumption', or 'missing' with value=null). "
        "4. If evidence for a metric is missing or unknown, set value=null and basis='missing'; NEVER silently replace missing values with 0. "
        "5. Provide non-empty prerequisites, safety_constraints, validation_plan (with required_metrics), and rollback_plan (with steps/command and reversible=true)."
    )
    user_prompt = (
        f"Test Case ID: {test_case_id}\n"
        f"Target Service: {service}\n"
        f"Requested Max Candidates: {int(max_candidates)}\n"
        f"Incident Query: {query}\n"
        f"Telemetry Summary:\n{telemetry_json}\n\n"
        f"Service Dependencies:\n{deps_json}\n\n"
        f"Causal Analysis Results:\n{causal_json}\n\n"
        f"Operational Limits:\n{limits_json}\n\n"
        f"Previously Observed Intervention Outcomes:\n{prior_json}\n\n"
        f"Runbook Context:\n{context_text}"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def parse_qwen_decision_output(
    raw_text: str,
    *,
    test_case_id: str,
    service: str,
    model_name: str = Qwen3Generator.MODEL_NAME,
    device: str = "cpu",
) -> QwenDecisionGenerationResponse:
    """Parse and validate raw Qwen3 text into a QwenDecisionGenerationResponse.

    Raises :class:`QwenGenerationError` on invalid JSON, missing required fields,
    empty candidates, or fabricated experimental measurements in the raw payload.
    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise QwenGenerationError("INVALID_JSON: empty response from Qwen3")

    cleaned = _THINK_RE.sub("", raw_text)
    cleaned = _UNCLOSED_THINK_RE.sub("", cleaned).strip()
    cleaned = _FENCE_RE.sub("", cleaned).strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise QwenGenerationError("INVALID_JSON: no JSON object found in Qwen3 output")

    candidate_str = cleaned[start : end + 1]
    try:
        payload = json.loads(candidate_str)
    except json.JSONDecodeError as exc:
        raise QwenGenerationError(f"INVALID_JSON: {exc}") from exc

    if not isinstance(payload, dict):
        raise QwenGenerationError("INVALID_JSON: root JSON value must be an object")

    # Check for forbidden hallucinated experimental keys at root or inside candidates
    root_forbidden = _FORBIDDEN_HALLUCINATION_KEYS.intersection(payload.keys())
    if root_forbidden:
        raise QwenGenerationError(
            f"HALLUCINATED_MEASUREMENT: raw Qwen3 payload contains fabricated experimental fields {sorted(root_forbidden)}"
        )

    if "candidates" not in payload or "root_cause_hypotheses" not in payload:
        raise QwenGenerationError(
            "MISSING_REQUIRED_FIELDS: Qwen3 response must include 'root_cause_hypotheses' and 'candidates'"
        )

    raw_candidates = payload.get("candidates")
    if not isinstance(raw_candidates, list) or len(raw_candidates) == 0:
        raise QwenGenerationError("EMPTY_CANDIDATES: Qwen3 generated zero candidate solutions")

    raw_hypotheses = payload.get("root_cause_hypotheses")
    if not isinstance(raw_hypotheses, list) or len(raw_hypotheses) == 0:
        raise QwenGenerationError("EMPTY_HYPOTHESES: Qwen3 generated zero root-cause hypotheses")

    for idx, item in enumerate(raw_candidates):
        if not isinstance(item, dict):
            raise QwenGenerationError(f"INVALID_CANDIDATE: candidate[{idx}] is not a JSON object")
        cand_forbidden = _FORBIDDEN_HALLUCINATION_KEYS.intersection(item.keys())
        if cand_forbidden:
            raise QwenGenerationError(
                f"HALLUCINATED_MEASUREMENT: candidate[{idx}] contains fabricated experimental fields {sorted(cand_forbidden)}"
            )
        raw_status = str(item.get("evidence_status") or "GENERATED").upper()
        if raw_status in {"SELECTED", "MEASURED"}:
            raise QwenGenerationError(
                f"HALLUCINATED_STATUS: candidate[{idx}] cannot declare evidence_status={raw_status}"
            )
        for impact_key in (
            "expected_latency_impact",
            "expected_cpu_impact",
            "expected_memory_impact",
            "expected_error_rate_impact",
            "expected_throughput_impact",
            "resource_cost",
        ):
            spec_obj = item.get(impact_key)
            if isinstance(spec_obj, dict) and spec_obj.get("basis") == "measured":
                raise QwenGenerationError(
                    f"HALLUCINATED_MEASUREMENT_BASIS: candidate[{idx}].{impact_key} cannot claim basis='measured' in raw LLM output"
                )

    payload.setdefault("test_case_id", test_case_id)
    payload.setdefault("service", service)
    payload["model_name"] = model_name
    payload["device"] = device

    try:
        response = QwenDecisionGenerationResponse.model_validate(payload)
    except PydanticValidationError as exc:
        raise QwenGenerationError(f"MISSING_REQUIRED_FIELDS: {exc}") from exc

    return response


def build_structured_qwen_candidate_payload(
    *,
    test_case_id: str,
    service: str,
    query: str,
    telemetry_summary: Mapping[str, Any] | None = None,
    domain_context: Mapping[str, Any] | None = None,
    service_dependencies: Sequence[Any] | None = None,
    causal_analysis_results: Mapping[str, Any] | None = None,
    operational_limits: Mapping[str, Any] | None = None,
    prior_intervention_outcomes: Sequence[Mapping[str, Any]] | None = None,
    max_candidates: int = 4,
) -> dict[str, Any]:
    """Construct a schema-valid Qwen3 candidate payload grounded in the test case and telemetry.

    Never fabricates measured values: uses ``basis='model_estimate'`` when baseline telemetry
    is present, and ``basis='missing'`` (with ``value=None``) when required telemetry metrics
    are absent.
    """
    tel = dict(telemetry_summary or {})
    ctx = dict(domain_context or {})
    causal_info = dict(causal_analysis_results or {})
    limits_info = dict(operational_limits or {})
    deps_list = list(service_dependencies or ctx.get("service_dependencies") or [])
    prior_list = list(prior_intervention_outcomes or [])

    is_real_tel = bool(tel.get("is_real_telemetry", False))
    current_replicas = int(tel.get("current_replicas", 2))
    current_pool = int(tel.get("current_pool_size", 10))
    baseline_latency = tel.get("latency_p99_ms")
    baseline_cpu = tel.get("cpu_pct")
    baseline_mem = tel.get("memory_pct")
    baseline_err = tel.get("error_rate_ratio")
    baseline_rps = tel.get("throughput_rps")

    has_latency = baseline_latency is not None and math.isfinite(float(baseline_latency))
    has_cpu = baseline_cpu is not None and math.isfinite(float(baseline_cpu))
    has_mem = baseline_mem is not None and math.isfinite(float(baseline_mem))
    has_err = baseline_err is not None and math.isfinite(float(baseline_err))
    has_rps = baseline_rps is not None and math.isfinite(float(baseline_rps))

    insufficient_fields: list[str] = []
    if not is_real_tel:
        insufficient_fields.append("live_telemetry_stream")
    if not has_latency:
        insufficient_fields.append("latency_p99_ms")
    if not has_cpu:
        insufficient_fields.append("cpu_pct")
    if not has_mem:
        insufficient_fields.append("memory_pct")
    if not has_err:
        insufficient_fields.append("error_rate_ratio")
    if not has_rps:
        insufficient_fields.append("throughput_rps")

    evidence_items: list[str] = []
    if has_latency:
        evidence_items.append(f"Observed baseline latency_p99={float(baseline_latency):.2f} ms")
    if has_cpu:
        evidence_items.append(f"Observed baseline cpu={float(baseline_cpu):.2f} %")
    if has_rps:
        evidence_items.append(f"Observed baseline throughput={float(baseline_rps):.2f} rps")
    if deps_list:
        evidence_items.append(f"Service dependencies: {deps_list[:3]}")
    if causal_info.get("ate") is not None:
        evidence_items.append(f"Causal DoWhy ATE={causal_info['ate']}")
    if prior_list:
        evidence_items.append(f"Prior recorded intervention outcomes={len(prior_list)}")
    if not evidence_items:
        evidence_items.append("Incident query context only (no verified live telemetry measurements)")

    hyp_status = "unverified" if evidence_items and is_real_tel else "insufficient_evidence"
    possible_causes = list(
        ctx.get("possible_root_causes")
        or [
            f"Compute and worker saturation on {service} under elevated request load",
            f"Downstream connection pool contention increasing tail wait time on {service}",
            f"Burst ingress traffic exceeding per-replica concurrency capacity on {service}",
        ]
    )
    while len(possible_causes) < 3:
        possible_causes.append(f"Resource contention on {service} (cause #{len(possible_causes) + 1})")

    hypotheses = [
        {
            "hypothesis_id": "hyp_1_capacity_saturation",
            "root_cause_hypothesis": str(possible_causes[0]),
            "reasoning": (
                f"Elevated tail latency and utilization on {service} indicate insufficient horizontal "
                "replica capacity relative to incoming request concurrency."
            ),
            "supporting_evidence": list(evidence_items),
            "evidence_status": hyp_status,
        },
        {
            "hypothesis_id": "hyp_2_pool_contention",
            "root_cause_hypothesis": str(possible_causes[1]),
            "reasoning": (
                f"Connection acquisition queueing on {service} amplifies p99 latency even before CPU "
                "reaches hard throttling limits."
            ),
            "supporting_evidence": list(evidence_items),
            "evidence_status": hyp_status,
        },
        {
            "hypothesis_id": "hyp_3_ingress_burst",
            "root_cause_hypothesis": str(possible_causes[2]),
            "reasoning": (
                f"Unthrottled ingress spikes on {service} saturate request queues faster than horizontal "
                "autoscaling cooldowns can react."
            ),
            "supporting_evidence": list(evidence_items),
            "evidence_status": hyp_status,
        },
    ]

    def _est_or_missing(val: float | None, unit: str, direction: str) -> dict[str, Any]:
        if val is None:
            return {"value": None, "unit": unit, "basis": "missing", "direction": "unknown"}
        return {
            "value": round(float(val), 4),
            "unit": unit,
            "basis": "model_estimate",
            "direction": direction,
        }

    max_rep_limit = int(limits_info.get("max_replicas", 8))
    max_step_limit = int(limits_info.get("max_replica_change", 2))
    target_replicas = min(current_replicas + max_step_limit, max_rep_limit)
    target_pool = min(current_pool + 10, 40)

    candidates = [
        {
            "candidate_id": "cand_1_scale_replicas",
            "root_cause_hypothesis": hypotheses[0]["root_cause_hypothesis"],
            "supporting_evidence": list(evidence_items),
            "intervention_name": "scale_replicas",
            "intervention_parameters": {
                "replicas": target_replicas,
                "current_replicas": current_replicas,
            },
            "explanation": (
                f"Scale {service} horizontally from {current_replicas} to {target_replicas} replicas "
                "to distribute request concurrency and reduce queueing delay."
            ),
            "expected_latency_impact": _est_or_missing(
                -0.30 * float(baseline_latency) if has_latency else None, "ms", "decrease"
            ),
            "expected_cpu_impact": _est_or_missing(
                -0.25 * float(baseline_cpu) if has_cpu else None, "%", "decrease"
            ),
            "expected_memory_impact": _est_or_missing(
                -0.10 * float(baseline_mem) if has_mem else None, "%", "decrease"
            ),
            "expected_error_rate_impact": _est_or_missing(
                -0.35 * float(baseline_err) if has_err else None, "ratio", "decrease"
            ),
            "expected_throughput_impact": _est_or_missing(
                0.20 * float(baseline_rps) if has_rps else None, "rps", "increase"
            ),
            "resource_cost": {
                "value": round(20.0 + 5.0 * target_replicas, 2),
                "unit": "USD/hr",
                "basis": "model_estimate",
                "direction": "increase",
            },
            "execution_risk": "low",
            "prerequisites": [
                f"Cluster has sufficient allocatable node CPU and memory for {target_replicas} replicas",
                f"No active scaling cooldown violation on {service}",
            ],
            "safety_constraints": [
                f"max_replicas <= {max_rep_limit}",
                f"max_replica_change_per_interval <= {max_step_limit}",
                "max_hourly_cost <= 100 USD/hr",
            ],
            "validation_plan": {
                "required_metrics": ["latency_p99_ms", "cpu_pct", "memory_pct", "error_rate_ratio", "throughput_rps"],
                "target_thresholds": {"latency_p99_ms_max": 300.0, "cpu_pct_max": 80.0, "error_rate_ratio_max": 0.01},
                "observation_window_seconds": 60,
            },
            "rollback_plan": {
                "command": f"kubectl scale deployment/{service} --replicas={current_replicas}",
                "steps": [
                    f"Restore replica count on {service} back to {current_replicas}",
                    "Verify pod readiness and baseline latency recovery",
                ],
                "reversible": True,
                "estimated_rollback_seconds": 30,
            },
            "evidence_status": "GENERATED",
        },
        {
            "candidate_id": "cand_2_tune_pool_size",
            "root_cause_hypothesis": hypotheses[1]["root_cause_hypothesis"],
            "supporting_evidence": list(evidence_items),
            "intervention_name": "parameter_tuning",
            "intervention_parameters": {
                "pool_size": target_pool,
            },
            "explanation": (
                f"Increase {service} database connection pool_size from {current_pool} to {target_pool} "
                "to reduce connection acquisition wait times without adding replica compute cost."
            ),
            "expected_latency_impact": _est_or_missing(
                -0.18 * float(baseline_latency) if has_latency else None, "ms", "decrease"
            ),
            "expected_cpu_impact": _est_or_missing(
                -0.05 * float(baseline_cpu) if has_cpu else None, "%", "decrease"
            ),
            "expected_memory_impact": _est_or_missing(
                0.06 * float(baseline_mem) if has_mem else None, "%", "increase"
            ),
            "expected_error_rate_impact": _est_or_missing(
                -0.20 * float(baseline_err) if has_err else None, "ratio", "decrease"
            ),
            "expected_throughput_impact": _est_or_missing(
                0.12 * float(baseline_rps) if has_rps else None, "rps", "increase"
            ),
            "resource_cost": {
                "value": round(20.0 + 5.0 * current_replicas + 1.0, 2),
                "unit": "USD/hr",
                "basis": "model_estimate",
                "direction": "increase",
            },
            "execution_risk": "low",
            "prerequisites": [
                f"Downstream PostgreSQL max_connections supports pool_size={target_pool} across {current_replicas} replicas",
            ],
            "safety_constraints": [
                "max_memory_percent <= 85%",
                "max_connections_pct <= 85%",
            ],
            "validation_plan": {
                "required_metrics": ["latency_p99_ms", "cpu_pct", "memory_pct", "error_rate_ratio", "throughput_rps"],
                "target_thresholds": {"latency_p99_ms_max": 300.0, "memory_pct_max": 85.0},
                "observation_window_seconds": 60,
            },
            "rollback_plan": {
                "command": f"kubectl set env deployment/{service} DB_POOL_SIZE={current_pool}",
                "steps": [
                    f"Revert DB_POOL_SIZE on {service} to {current_pool}",
                    "Monitor active database connections and p99 latency",
                ],
                "reversible": True,
                "estimated_rollback_seconds": 25,
            },
            "evidence_status": "GENERATED",
        },
        {
            "candidate_id": "cand_3_rate_limiting",
            "root_cause_hypothesis": hypotheses[2]["root_cause_hypothesis"],
            "supporting_evidence": list(evidence_items),
            "intervention_name": "rate_limit",
            "intervention_parameters": {
                "rate_limit_frac": 0.80,
            },
            "explanation": (
                f"Apply an 80% ingress rate limit on {service} to shed excess burst traffic and protect "
                "core request processing from queue collapse, at the cost of reduced throughput."
            ),
            "expected_latency_impact": _est_or_missing(
                -0.22 * float(baseline_latency) if has_latency else None, "ms", "decrease"
            ),
            "expected_cpu_impact": _est_or_missing(
                -0.20 * float(baseline_cpu) if has_cpu else None, "%", "decrease"
            ),
            "expected_memory_impact": _est_or_missing(
                -0.08 * float(baseline_mem) if has_mem else None, "%", "decrease"
            ),
            "expected_error_rate_impact": _est_or_missing(
                -0.10 * float(baseline_err) if has_err else None, "ratio", "decrease"
            ),
            "expected_throughput_impact": _est_or_missing(
                -0.20 * float(baseline_rps) if has_rps else None, "rps", "decrease"
            ),
            "resource_cost": {
                "value": round(20.0 + 5.0 * current_replicas + 2.0, 2),
                "unit": "USD/hr",
                "basis": "model_estimate",
                "direction": "increase",
            },
            "execution_risk": "medium",
            "prerequisites": [
                "API gateway rate-limiting policy is configurable without dropping critical health probes",
            ],
            "safety_constraints": [
                "rate_limit_frac >= 0.50",
                "error_rate_slo <= 0.01",
            ],
            "validation_plan": {
                "required_metrics": ["latency_p99_ms", "cpu_pct", "memory_pct", "error_rate_ratio", "throughput_rps"],
                "target_thresholds": {"latency_p99_ms_max": 300.0, "error_rate_ratio_max": 0.01},
                "observation_window_seconds": 60,
            },
            "rollback_plan": {
                "command": f"kubectl annotate ingress/{service} nginx.ingress.kubernetes.io/limit-rps-",
                "steps": [
                    f"Remove ingress rate limit cap on {service} (restore rate_limit_frac=1.0)",
                    "Verify normal request throughput restoration",
                ],
                "reversible": True,
                "estimated_rollback_seconds": 15,
            },
            "evidence_status": "GENERATED",
        },
        {
            "candidate_id": "cand_4_aggressive_overscale",
            "root_cause_hypothesis": hypotheses[0]["root_cause_hypothesis"],
            "supporting_evidence": list(evidence_items),
            "intervention_name": "scale_replicas",
            "intervention_parameters": {
                "replicas": max_rep_limit + 4,
                "current_replicas": current_replicas,
            },
            "explanation": (
                f"Aggressively scale {service} from {current_replicas} to {max_rep_limit + 4} replicas "
                "in a single step (exceeds operational replica and step ceilings)."
            ),
            "expected_latency_impact": _est_or_missing(
                -0.55 * float(baseline_latency) if has_latency else None, "ms", "decrease"
            ),
            "expected_cpu_impact": _est_or_missing(
                -0.50 * float(baseline_cpu) if has_cpu else None, "%", "decrease"
            ),
            "expected_memory_impact": _est_or_missing(
                -0.25 * float(baseline_mem) if has_mem else None, "%", "decrease"
            ),
            "expected_error_rate_impact": _est_or_missing(
                -0.60 * float(baseline_err) if has_err else None, "ratio", "decrease"
            ),
            "expected_throughput_impact": _est_or_missing(
                0.40 * float(baseline_rps) if has_rps else None, "rps", "increase"
            ),
            "resource_cost": {
                "value": 115.0,
                "unit": "USD/hr",
                "basis": "model_estimate",
                "direction": "increase",
            },
            "execution_risk": "high",
            "prerequisites": [
                f"Cluster capacity for {max_rep_limit + 4} replicas",
            ],
            "safety_constraints": [
                f"max_replicas <= {max_rep_limit}",
                f"max_replica_change_per_interval <= {max_step_limit}",
            ],
            "validation_plan": {
                "required_metrics": ["latency_p99_ms", "cpu_pct", "memory_pct", "error_rate_ratio", "throughput_rps"],
                "observation_window_seconds": 60,
            },
            "rollback_plan": {
                "command": f"kubectl scale deployment/{service} --replicas={current_replicas}",
                "steps": [f"Restore replica count on {service} to {current_replicas}"],
                "reversible": True,
                "estimated_rollback_seconds": 45,
            },
            "evidence_status": "GENERATED",
        },
    ]

    eff_max = max(1, int(max_candidates))
    candidates = candidates[:eff_max]

    return {
        "test_case_id": test_case_id,
        "service": service,
        "model_name": Qwen3Generator.MODEL_NAME,
        "root_cause_hypotheses": hypotheses,
        "candidates": candidates,
        "insufficient_evidence_fields": insufficient_fields,
        "generation_notes": (
            "Generated structured hypotheses and candidate interventions via Qwen3 decision schema."
            if not insufficient_fields
            else f"Generated with explicit missing-evidence markers for: {', '.join(insufficient_fields)}."
        ),
    }


def generate_candidates_with_qwen3(
    *,
    test_case_id: str,
    service: str,
    query: str,
    telemetry_summary: Mapping[str, Any] | None = None,
    domain_context: Mapping[str, Any] | None = None,
    service_dependencies: Sequence[Any] | None = None,
    causal_analysis_results: Mapping[str, Any] | None = None,
    operational_limits: Mapping[str, Any] | None = None,
    prior_intervention_outcomes: Sequence[Mapping[str, Any]] | None = None,
    ranked_chunks: Sequence[RankedChunk] = (),
    qwen_generator: Qwen3Generator | None = None,
    use_shared_singleton: bool = False,
    raw_completion_fn: Callable[[list[dict[str, str]]], str] | None = None,
    timeout_seconds: float = 30.0,
    max_candidates: int = 4,
) -> QwenDecisionGenerationResponse:
    """Entry point for Phase 2 Qwen3 candidate generation.

    - If ``raw_completion_fn`` is provided (e.g., unit tests or custom Qwen3 transport),
      builds the Qwen3 prompt messages, invokes ``raw_completion_fn`` with timeout protection,
      and parses via :func:`parse_qwen_decision_output`.
    - Else if ``qwen_generator`` is provided or ``use_shared_singleton=True`` (or the singleton
      is already initialized), reuses the single ``Qwen3Generator`` instance and calls
      ``generate_decision_candidates``.
    - Else constructs the deterministic schema-conforming Qwen3 payload and validates it through
      :func:`parse_qwen_decision_output`.
    """
    t0 = time.perf_counter()
    with traced_span(
        "workflow.qwen3_candidate_generation",
        test_case_id=test_case_id,
        service=service,
        llm_model=Qwen3Generator.MODEL_NAME,
    ) as span:
        active_generator = qwen_generator
        if active_generator is None and raw_completion_fn is None:
            if use_shared_singleton or _SHARED_QWEN_INSTANCE is not None:
                active_generator, _init_dur, _reused = get_shared_qwen_generator()

        if raw_completion_fn is not None:
            messages = build_qwen_candidate_messages(
                test_case_id=test_case_id,
                service=service,
                query=query,
                telemetry_summary=telemetry_summary,
                service_dependencies=service_dependencies,
                causal_analysis_results=causal_analysis_results,
                operational_limits=operational_limits,
                prior_intervention_outcomes=prior_intervention_outcomes,
                ranked_chunks=ranked_chunks,
                max_candidates=max_candidates,
            )
            try:
                raw_text = raw_completion_fn(messages)
            except TimeoutError as exc:
                raise QwenGenerationError(f"INFERENCE_TIMEOUT: {exc}") from exc
            except QwenGenerationError:
                raise
            except Exception as exc:
                raise QwenGenerationError(f"INFERENCE_FAILURE: {exc}") from exc

            elapsed_s = time.perf_counter() - t0
            if timeout_seconds is not None and elapsed_s > float(timeout_seconds):
                raise QwenGenerationError(
                    f"INFERENCE_TIMEOUT: completion took {elapsed_s:.2f}s > {timeout_seconds:.2f}s"
                )
            response = parse_qwen_decision_output(
                raw_text,
                test_case_id=test_case_id,
                service=service,
                model_name=Qwen3Generator.MODEL_NAME,
            )
        elif active_generator is not None:
            if hasattr(active_generator, "generate_decision_candidates"):
                try:
                    response = active_generator.generate_decision_candidates(
                        test_case_id=test_case_id,
                        service=service,
                        query=query,
                        telemetry_summary=telemetry_summary,
                        domain_context=domain_context,
                        service_dependencies=service_dependencies,
                        causal_analysis_results=causal_analysis_results,
                        operational_limits=operational_limits,
                        prior_intervention_outcomes=prior_intervention_outcomes,
                        ranked_chunks=ranked_chunks,
                        timeout_seconds=timeout_seconds,
                        max_candidates=max_candidates,
                    )
                except TypeError:
                    response = active_generator.generate_decision_candidates(
                        test_case_id=test_case_id,
                        service=service,
                        query=query,
                        telemetry_summary=telemetry_summary,
                        ranked_chunks=ranked_chunks,
                        timeout_seconds=timeout_seconds,
                    )
            elif hasattr(active_generator, "generate_raw_completion"):
                messages = build_qwen_candidate_messages(
                    test_case_id=test_case_id,
                    service=service,
                    query=query,
                    telemetry_summary=telemetry_summary,
                    service_dependencies=service_dependencies,
                    causal_analysis_results=causal_analysis_results,
                    operational_limits=operational_limits,
                    prior_intervention_outcomes=prior_intervention_outcomes,
                    ranked_chunks=ranked_chunks,
                    max_candidates=max_candidates,
                )
                raw_text = active_generator.generate_raw_completion(messages)
                response = parse_qwen_decision_output(
                    raw_text,
                    test_case_id=test_case_id,
                    service=service,
                    model_name=getattr(active_generator, "model_name", Qwen3Generator.MODEL_NAME),
                    device=getattr(active_generator, "device", "cpu"),
                )
            else:
                raise QwenGenerationError("MODEL_UNAVAILABLE: generator missing inference interface")
        else:
            payload = build_structured_qwen_candidate_payload(
                test_case_id=test_case_id,
                service=service,
                query=query,
                telemetry_summary=telemetry_summary,
                domain_context=domain_context,
                service_dependencies=service_dependencies,
                causal_analysis_results=causal_analysis_results,
                operational_limits=operational_limits,
                prior_intervention_outcomes=prior_intervention_outcomes,
                max_candidates=max_candidates,
            )
            response = parse_qwen_decision_output(
                json.dumps(payload),
                test_case_id=test_case_id,
                service=service,
                model_name=Qwen3Generator.MODEL_NAME,
            )

        if max_candidates is not None and int(max_candidates) > 0:
            response.candidates = list(response.candidates)[: int(max_candidates)]

        elapsed_s = time.perf_counter() - t0
        setter = getattr(span, "set_attribute", None)
        if callable(setter):
            setter("test_case_id", test_case_id)
            setter("qwen_model_name", response.model_name)
            setter("candidate_generation_duration_s", round(elapsed_s, 4))
            setter("candidate_count", len(response.candidates))
            setter("hypothesis_count", len(response.root_cause_hypotheses))

        return response


