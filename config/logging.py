"""Pydantic Logfire initialization, secret scrubbing, and safe observability helpers."""

from __future__ import annotations

import importlib.util
import logging
import os
import re
from contextlib import contextmanager
from typing import Any, Iterator
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

try:
    import logfire  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    logfire = None  # type: ignore[assignment]

try:
    from config.settings import get_settings
except ImportError:  # pragma: no cover
    def get_settings() -> Any:  # type: ignore[misc]
        class _FallbackSettings:
            env = "test"
            logfire_enabled = False
            logfire_send_to_logfire = "never"
            logfire_token = None
            logfire_service_name = "causaltwin"
            logfire_service_version = "0.1.0"
            logfire_environment = "test"
            logfire_console = False
            resolved_logfire_service_name = "causaltwin"
            resolved_logfire_service_version = "0.1.0"
            resolved_logfire_environment = "test"
            resolved_logfire_token = None
            resolved_logfire_console = False

        return _FallbackSettings()

logger = logging.getLogger("causaltwin.observability")

_CONFIGURED = False
_DJANGO_INSTRUMENTED = False
_HTTP_INSTRUMENTED = False
_LLM_INSTRUMENTED = False

_STATE: dict[str, Any] = {
    "enabled": False,
    "configured": False,
    "token_present": False,
    "remote_export_enabled": False,
    "service_name": None,
    "environment": None,
    "instrumented": {
        "django": False,
        "drf": False,
        "http": [],
        "llm": [],
    },
}

# Sensitive key fragments that must never be forwarded as span/log attributes.
_REDACTED_KEY_FRAGMENTS = (
    "password",
    "passwd",
    "token",
    "secret",
    "authorization",
    "api_key",
    "apikey",
    "cookie",
    "credential",
    "private_key",
)

_REDACTED_EXACT_KEYS = frozenset({"access", "refresh", "auth", "key"})

# Logfire SDK scrubbing extra patterns (applied across auto-instrumented spans).
_LOGFIRE_SCRUBBING_PATTERNS = (
    "logfire_token",
    "pylf_",
    "secret_key",
    "refresh_token",
    "access_token",
    "authorization",
    "bearer",
    "api_key",
    "password",
)

# Value patterns that indicate leaked tokens/credentials inside strings.
_SECRET_VALUE_RE = re.compile(
    r"(pylf_[A-Za-z0-9_\-]+|Bearer\s+[A-Za-z0-9\-._~+/]+=*|LOGFIRE_TOKEN\s*=\s*\S+)",
    flags=re.IGNORECASE,
)

_REDACTED_PLACEHOLDER = "[REDACTED]"


def _is_sensitive_key(key: str) -> bool:
    lowered = key.lower()
    if lowered in _REDACTED_EXACT_KEYS:
        return True
    return any(fragment in lowered for fragment in _REDACTED_KEY_FRAGMENTS)


def _scrub_value(value: Any) -> Any:
    """Recursively scrub sensitive keys and secret-like string patterns."""
    if isinstance(value, str):
        return _SECRET_VALUE_RE.sub(_REDACTED_PLACEHOLDER, value)
    if isinstance(value, dict):
        return _scrub_attributes(value)
    if isinstance(value, list):
        return [_scrub_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_scrub_value(item) for item in value)
    return value


def _scrub_attributes(attrs: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of attributes with sensitive keys removed and secret strings redacted."""
    cleaned: dict[str, Any] = {}
    for key, value in attrs.items():
        if _is_sensitive_key(str(key)):
            continue
        cleaned[key] = _scrub_value(value)
    return cleaned


def sanitize_url(url: str) -> str:
    """Remove embedded credentials and sensitive query parameters from a URL before tracing."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return _REDACTED_PLACEHOLDER

    netloc = parts.hostname or ""
    if parts.port:
        netloc = f"{netloc}:{parts.port}"

    safe_query_items = [
        (k, _REDACTED_PLACEHOLDER if _is_sensitive_key(k) else _scrub_value(v))
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
    ]
    safe_query = urlencode(safe_query_items)
    return urlunsplit((parts.scheme, netloc, parts.path, safe_query, ""))


def _resolve_logfire_token(settings: Any) -> str | None:
    """Resolve LOGFIRE_TOKEN from validated settings or process env without exposing it."""
    if getattr(settings, "logfire_token", None) is not None:
        raw = settings.logfire_token.get_secret_value().strip()
        if raw:
            return raw
    env_token = os.getenv("LOGFIRE_TOKEN", "").strip()
    return env_token or None


def _try_instrument_optional(
    instrumentor_attr: str,
    required_module: str,
    label: str,
    recorded_list: list[str],
) -> None:
    """Attach an optional Logfire auto-instrumentor when its target library is installed."""
    if importlib.util.find_spec(required_module) is None:
        return
    instrumentor = getattr(logfire, instrumentor_attr, None)
    if not callable(instrumentor):
        return
    try:
        instrumentor()
        if label not in recorded_list:
            recorded_list.append(label)
    except Exception as exc:
        logger.warning(
            "Skipping optional Logfire %s instrumentation: %s",
            label,
            type(exc).__name__,
        )


def configure_observability(
    *,
    instrument_django: bool = False,
    instrument_http: bool = True,
    instrument_llm: bool = True,
) -> dict[str, Any]:
    """Configure Logfire strictly before attaching Django/DRF, HTTP, and LLM instrumentors.

    - Prefers LOGFIRE_ENVIRONMENT and LOGFIRE_SERVICE_NAME, falling back to CAUSALTWIN_* vars.
    - Reads LOGFIRE_TOKEN from environment/.env via SecretStr; never logs or exposes the token.
    - If LOGFIRE_TOKEN is missing/blank, disables remote export with a safe warning and allows startup.
    """
    global _CONFIGURED, _DJANGO_INSTRUMENTED, _HTTP_INSTRUMENTED, _LLM_INSTRUMENTED
    settings = get_settings()

    service_name = settings.resolved_logfire_service_name
    environment = settings.resolved_logfire_environment

    if not settings.logfire_enabled:
        _STATE.update(
            {
                "enabled": False,
                "configured": False,
                "token_present": False,
                "remote_export_enabled": False,
                "service_name": service_name,
                "environment": environment,
            }
        )
        return get_observability_status()

    if not _CONFIGURED:
        token = _resolve_logfire_token(settings)
        token_present = bool(token)

        send_setting: str = settings.logfire_send_to_logfire
        if send_setting == "never":
            send_arg: bool | str = False
        elif not token_present:
            send_arg = False
            if environment != "test" or send_setting == "always":
                logger.warning(
                    "LOGFIRE_TOKEN is not set; skipping remote Logfire export "
                    "(service=%s, environment=%s). Set LOGFIRE_TOKEN in your environment "
                    "to authenticate live traces.",
                    service_name,
                    environment,
                )
        else:
            send_arg = True

        configure_kwargs: dict[str, Any] = {
            "service_name": service_name,
            "environment": environment,
            "send_to_logfire": send_arg,
            "console": False if environment == "test" else None,
        }
        if token_present and send_arg:
            configure_kwargs["token"] = token

        scrubbing_cls = getattr(logfire, "ScrubbingOptions", None)
        if callable(scrubbing_cls):
            configure_kwargs["scrubbing"] = scrubbing_cls(
                extra_patterns=list(_LOGFIRE_SCRUBBING_PATTERNS)
            )

        logfire.configure(**configure_kwargs)
        _CONFIGURED = True

        _STATE.update(
            {
                "enabled": True,
                "configured": True,
                "token_present": token_present,
                "remote_export_enabled": bool(send_arg),
                "service_name": service_name,
                "environment": environment,
            }
        )

    # Strict ordering guarantee: all instrumentors attach only after logfire.configure(...) succeeds.
    if instrument_django and not _DJANGO_INSTRUMENTED:
        logfire.instrument_django()
        _DJANGO_INSTRUMENTED = True
        _STATE["instrumented"]["django"] = True
        _STATE["instrumented"]["drf"] = True

    if instrument_http and not _HTTP_INSTRUMENTED:
        http_layers: list[str] = _STATE["instrumented"]["http"]
        if "urllib_prometheus" not in http_layers:
            http_layers.append("urllib_prometheus")
        _try_instrument_optional("instrument_requests", "requests", "requests", http_layers)
        _try_instrument_optional("instrument_httpx", "httpx", "httpx", http_layers)
        _HTTP_INSTRUMENTED = True

    if instrument_llm and not _LLM_INSTRUMENTED:
        llm_layers: list[str] = _STATE["instrumented"]["llm"]
        if "qwen_local" not in llm_layers:
            llm_layers.append("qwen_local")
        _try_instrument_optional("instrument_openai", "openai", "openai", llm_layers)
        _try_instrument_optional("instrument_anthropic", "anthropic", "anthropic", llm_layers)
        _LLM_INSTRUMENTED = True

    return get_observability_status()


def get_observability_status() -> dict[str, Any]:
    """Return a secret-free diagnostic snapshot of active Logfire configuration."""
    return {
        "enabled": _STATE["enabled"],
        "configured": _STATE["configured"],
        "token_present": _STATE["token_present"],
        "remote_export_enabled": _STATE["remote_export_enabled"],
        "service_name": _STATE["service_name"],
        "environment": _STATE["environment"],
        "instrumented": {
            "django": _STATE["instrumented"]["django"],
            "drf": _STATE["instrumented"]["drf"],
            "http": list(_STATE["instrumented"]["http"]),
            "llm": list(_STATE["instrumented"]["llm"]),
        },
    }


def flush_observability(timeout_millis: int = 5000) -> bool:
    """Flush buffered Logfire spans to the collector before process exit."""
    force_flush = getattr(logfire, "force_flush", None)
    if not callable(force_flush):
        return False
    try:
        result = force_flush(timeout_millis=timeout_millis)
        return True if result is None else bool(result)
    except TypeError:
        result = force_flush()
        return True if result is None else bool(result)
    except Exception as exc:
        logger.warning("Logfire flush failed: %s", type(exc).__name__)
        return False


def reset_observability_for_tests() -> None:
    """Reset module-level configuration flags and settings cache for isolated unit tests."""
    global _CONFIGURED, _DJANGO_INSTRUMENTED, _HTTP_INSTRUMENTED, _LLM_INSTRUMENTED
    _CONFIGURED = False
    _DJANGO_INSTRUMENTED = False
    _HTTP_INSTRUMENTED = False
    _LLM_INSTRUMENTED = False
    _STATE.update(
        {
            "enabled": False,
            "configured": False,
            "token_present": False,
            "remote_export_enabled": False,
            "service_name": None,
            "environment": None,
            "instrumented": {
                "django": False,
                "drf": False,
                "http": [],
                "llm": [],
            },
        }
    )
    get_settings.cache_clear()


class _NoopSpan:
    def __init__(self, name: str, attributes: dict[str, Any]) -> None:
        self.name = name
        self.attributes = dict(attributes)

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value


@contextmanager
def traced_span(name: str, **attributes: Any) -> Iterator[Any]:
    """Open a Logfire span with automatic configuration and recursive secret scrubbing."""
    if not _CONFIGURED:
        configure_observability()
    safe_attrs = _scrub_attributes(attributes)
    if logfire is None:
        yield _NoopSpan(name, safe_attrs)
        return
    with logfire.span(name, **safe_attrs) as span:
        yield span


def record_pipeline_step(step: str, duration_ms: float, **attributes: Any) -> None:
    """Emit a structured Logfire metric/event for a data_pipeline step."""
    if not _CONFIGURED:
        configure_observability()
    safe_attrs = _scrub_attributes(attributes)
    if logfire is None:
        logger.debug("data_pipeline.step step=%s duration_ms=%.3f attrs=%s", step, duration_ms, safe_attrs)
        return
    logfire.info(
        "data_pipeline.step",
        step=step,
        duration_ms=round(duration_ms, 3),
        **safe_attrs,
    )


def record_model_inference_span(
    *,
    model_name: str,
    checkpoint_hash: str | None = None,
    feature_schema: Any = None,
    input_shape: Any = None,
    device: str = "cpu",
    dtype: str = "float32",
    prediction_latency: float = 0.0,
    eval_verified: bool = False,
    residual_active: bool = False,
    extra_attributes: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Emit structured Logfire observability metadata for model inference calls.

    Records:
      model_name, checkpoint_hash, feature_schema, input_shape, device, dtype,
      prediction_latency, eval_verified, residual_active, and
      approved_for_recommendation (always False whenever eval_verified is False).
    """
    if isinstance(feature_schema, (list, tuple)):
        norm_schema: Any = [str(f) for f in feature_schema]
    elif feature_schema is None:
        norm_schema = []
    else:
        norm_schema = str(feature_schema)

    if isinstance(input_shape, (list, tuple)):
        norm_shape = [int(dim) for dim in input_shape]
    else:
        norm_shape = []

    verified_bool = bool(eval_verified)
    payload: dict[str, Any] = {
        "model_name": str(model_name),
        "checkpoint_hash": str(checkpoint_hash) if checkpoint_hash else "unhashed",
        "feature_schema": norm_schema,
        "input_shape": norm_shape,
        "device": str(device),
        "dtype": str(dtype),
        "prediction_latency": round(float(prediction_latency), 6),
        "eval_verified": verified_bool,
        "residual_active": bool(residual_active),
        "approved_for_recommendation": verified_bool,
    }
    if extra_attributes:
        payload.update(extra_attributes)

    safe_attrs = _scrub_attributes(payload)
    try:
        if not _CONFIGURED:
            configure_observability()
        logfire.info("model.inference", **safe_attrs)
    except Exception as exc:  # noqa: BLE001 - observability must never crash inference
        logger.debug("Skipping Logfire model.inference emission: %s", type(exc).__name__)
    return safe_attrs


def record_qwen_mcda_decision_span(
    *,
    test_case_id: str,
    qwen_model_name: str,
    qwen_config: dict[str, Any] | None = None,
    model_initialization_duration_s: float = 0.0,
    inference_duration_s: float = 0.0,
    candidate_generation_duration_s: float = 0.0,
    candidate_count: int = 0,
    validation_outcomes: list[dict[str, Any]] | None = None,
    shortlisted_candidate_ids: list[str] | None = None,
    experiment_ids: list[str] | None = None,
    evaluation_measurements: dict[str, Any] | None = None,
    mcda_scores: dict[str, float | None] | None = None,
    final_selection: str | None = None,
    final_status: str = "NO_VALIDATED_SOLUTION",
    stage_timings_ms: dict[str, float] | None = None,
    total_execution_time_s: float = 0.0,
    errors: list[str] | None = None,
) -> dict[str, Any]:
    """Emit Phase 10 structured Logfire event for Qwen3 + MCDA decision evaluation with secret scrubbing."""
    val_list = list(validation_outcomes or [])
    meas_dict = dict(evaluation_measurements or {})
    payload: dict[str, Any] = {
        "incident_id": str(test_case_id),
        "test_case_id": str(test_case_id),
        "qwen_model_name": str(qwen_model_name),
        "qwen_config": dict(qwen_config or {}),
        "model_initialization_duration_s": round(float(model_initialization_duration_s), 6),
        "inference_duration_s": round(float(inference_duration_s), 6),
        "candidate_generation_duration_s": round(float(candidate_generation_duration_s), 6),
        "candidate_count": int(candidate_count),
        "validation_results": val_list,
        "validation_outcomes": val_list,
        "shortlisted_candidate_ids": list(shortlisted_candidate_ids or []),
        "experiment_ids": list(experiment_ids or []),
        "measured_outcomes": meas_dict,
        "evaluation_measurements": meas_dict,
        "mcda_scores": dict(mcda_scores or {}),
        "selected_candidate": final_selection,
        "final_selection": final_selection,
        "final_status": str(final_status),
        "stage_timings_ms": dict(stage_timings_ms or {}),
        "total_execution_time_s": round(float(total_execution_time_s), 6),
        "errors": list(errors or []),
    }
    safe_attrs = _scrub_attributes(payload)
    try:
        if not _CONFIGURED:
            configure_observability()
        if logfire is not None:
            logfire.info("workflow.qwen3_mcda_decision", **safe_attrs)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Skipping Logfire workflow.qwen3_mcda_decision emission: %s", type(exc).__name__)
    return safe_attrs

