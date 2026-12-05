"""Tests for Logfire token hygiene, env precedence, instrumentation order, and verify_logfire."""

from __future__ import annotations

import io
import logging
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from django.core.management import call_command
from django.core.management.base import CommandError

import config.logging as log_mod
from config.middleware import LogfireDRFObservabilityMiddleware
from config.settings import AppSettings


class _FakeSpan:
    def __init__(self, name: str, attrs: dict) -> None:
        self.name = name
        self.attrs = dict(attrs)

    def set_attribute(self, key: str, value: object) -> None:
        self.attrs[key] = value


class _FakeLogfire:
    """In-memory stub recording call ordering, configure kwargs, and emitted spans."""

    class ScrubbingOptions:
        def __init__(self, *, extra_patterns=None) -> None:
            self.extra_patterns = list(extra_patterns or [])

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.configure_kwargs: dict | None = None
        self.spans: list[_FakeSpan] = []
        self.infos: list[tuple[str, dict]] = []
        self.flushed = False

    def configure(self, **kwargs) -> None:
        self.calls.append("configure")
        self.configure_kwargs = dict(kwargs)

    def instrument_django(self) -> None:
        self.calls.append("instrument_django")

    def instrument_requests(self) -> None:
        self.calls.append("instrument_requests")

    def instrument_httpx(self) -> None:
        self.calls.append("instrument_httpx")

    def instrument_openai(self) -> None:
        self.calls.append("instrument_openai")

    def instrument_anthropic(self) -> None:
        self.calls.append("instrument_anthropic")

    @contextmanager
    def span(self, name: str, **attrs):
        s = _FakeSpan(name, attrs)
        self.spans.append(s)
        yield s

    def info(self, msg: str, **attrs) -> None:
        self.infos.append((msg, dict(attrs)))

    def force_flush(self, timeout_millis: int = 5000) -> bool:
        self.calls.append("force_flush")
        self.flushed = True
        return True


@pytest.fixture(autouse=True)
def _reset_observability():
    log_mod.reset_observability_for_tests()
    yield
    log_mod.reset_observability_for_tests()


def test_env_precedence_prefers_logfire_vars_with_causaltwin_fallback(monkeypatch):
    monkeypatch.setenv("CAUSALTWIN_ENV", "staging")
    monkeypatch.setenv("CAUSALTWIN_LOGFIRE_SERVICE_NAME", "legacy-service")
    monkeypatch.setenv("LOGFIRE_ENVIRONMENT", "production")
    monkeypatch.setenv("LOGFIRE_SERVICE_NAME", "causaltwin-prod")
    monkeypatch.setenv("LOGFIRE_TOKEN", "pylf_v1_us_rotated_test_secret_12345")

    settings = AppSettings(_env_file=None)
    assert settings.resolved_logfire_environment == "production"
    assert settings.resolved_logfire_service_name == "causaltwin-prod"
    assert settings.has_logfire_token is True

    # Ensure secret token never leaks in repr, str, or serialized dumps
    assert "pylf_v1_us_rotated_test_secret_12345" not in repr(settings)
    assert "pylf_v1_us_rotated_test_secret_12345" not in str(settings)
    assert "logfire_token" not in settings.model_dump()

    # Blank standard vars fall back cleanly to CAUSALTWIN_* vars
    monkeypatch.setenv("LOGFIRE_ENVIRONMENT", "   ")
    monkeypatch.setenv("LOGFIRE_SERVICE_NAME", "")
    monkeypatch.setenv("LOGFIRE_TOKEN", "   ")
    fallback_settings = AppSettings(_env_file=None)
    assert fallback_settings.resolved_logfire_environment == "staging"
    assert fallback_settings.resolved_logfire_service_name == "legacy-service"
    assert fallback_settings.has_logfire_token is False


def test_missing_token_skips_remote_export_warns_safely_and_boots(monkeypatch, caplog):
    fake_lf = _FakeLogfire()
    monkeypatch.setattr(log_mod, "logfire", fake_lf)
    monkeypatch.delenv("LOGFIRE_TOKEN", raising=False)
    monkeypatch.setenv("CAUSALTWIN_ENV", "development")
    monkeypatch.setenv("CAUSALTWIN_LOGFIRE_SEND_TO_LOGFIRE", "if-token-present")
    monkeypatch.setattr(log_mod, "get_settings", lambda: AppSettings(_env_file=None))

    with caplog.at_level(logging.WARNING, logger="causaltwin.observability"):
        status = log_mod.configure_observability(
            instrument_django=True,
            instrument_http=True,
            instrument_llm=True,
        )

    assert status["configured"] is True
    assert status["token_present"] is False
    assert status["remote_export_enabled"] is False
    assert fake_lf.configure_kwargs is not None
    assert fake_lf.configure_kwargs["send_to_logfire"] is False
    assert "token" not in fake_lf.configure_kwargs
    assert any("LOGFIRE_TOKEN is not set" in rec.message for rec in caplog.records)


def test_configure_runs_strictly_before_django_http_and_llm_instrumentation(monkeypatch):
    fake_lf = _FakeLogfire()
    monkeypatch.setattr(log_mod, "logfire", fake_lf)
    monkeypatch.setenv("LOGFIRE_TOKEN", "pylf_v1_us_valid_rotated_token")
    monkeypatch.setenv("LOGFIRE_ENVIRONMENT", "production")
    monkeypatch.setenv("LOGFIRE_SERVICE_NAME", "causaltwin-api")
    monkeypatch.setattr(log_mod, "get_settings", lambda: AppSettings(_env_file=None))

    status = log_mod.configure_observability(
        instrument_django=True,
        instrument_http=True,
        instrument_llm=True,
    )

    assert fake_lf.calls[0] == "configure"
    assert "instrument_django" in fake_lf.calls
    assert fake_lf.calls.index("configure") < fake_lf.calls.index("instrument_django")

    assert fake_lf.configure_kwargs is not None
    assert fake_lf.configure_kwargs["token"] == "pylf_v1_us_valid_rotated_token"
    assert fake_lf.configure_kwargs["service_name"] == "causaltwin-api"
    assert fake_lf.configure_kwargs["environment"] == "production"
    assert fake_lf.configure_kwargs["send_to_logfire"] is True
    assert "pylf_" in fake_lf.configure_kwargs["scrubbing"].extra_patterns

    # Status snapshot never contains raw token material
    assert "pylf_v1_us_valid_rotated_token" not in str(status)
    assert status["instrumented"]["django"] is True
    assert status["instrumented"]["drf"] is True
    assert "urllib_prometheus" in status["instrumented"]["http"]
    assert "qwen_local" in status["instrumented"]["llm"]


def test_recursive_secret_scrubbing_and_url_sanitization(monkeypatch):
    fake_lf = _FakeLogfire()
    monkeypatch.setattr(log_mod, "logfire", fake_lf)
    monkeypatch.setattr(log_mod, "get_settings", lambda: AppSettings(_env_file=None))

    with log_mod.traced_span(
        "test.scrub",
        logfire_token="pylf_v1_should_never_appear",
        authorization="Bearer super-secret-jwt",
        note="leaked pylf_v1_inline_secret and Bearer abc.def.ghi",
        nested={"api_key": "secret-123", "safe": "ok"},
    ):
        pass

    emitted = fake_lf.spans[-1]
    assert "logfire_token" not in emitted.attrs
    assert "authorization" not in emitted.attrs
    assert "pylf_v1_inline_secret" not in emitted.attrs["note"]
    assert "abc.def.ghi" not in emitted.attrs["note"]
    assert emitted.attrs["nested"] == {"safe": "ok"}

    clean_url = log_mod.sanitize_url(
        "https://admin:topsecret@prom.internal:9090/api/v1/query_range?query=up&token=pylf_v1_abc"
    )
    assert "topsecret" not in clean_url
    assert "pylf_v1_abc" not in clean_url
    assert "prom.internal:9090/api/v1/query_range" in clean_url


def test_drf_middleware_traces_api_requests_safely(monkeypatch):
    fake_lf = _FakeLogfire()
    monkeypatch.setattr(log_mod, "logfire", fake_lf)
    monkeypatch.setattr(log_mod, "get_settings", lambda: AppSettings(_env_file=None))

    def fake_view(_request):
        return SimpleNamespace(status_code=200)

    middleware = LogfireDRFObservabilityMiddleware(fake_view)
    api_request = SimpleNamespace(
        path="/api/dashboard/summary/",
        method="GET",
        resolver_match=SimpleNamespace(route="api/dashboard/summary/", view_name="dashboard-summary"),
        user=SimpleNamespace(is_authenticated=True, id=42),
    )
    resp = middleware(api_request)
    assert resp.status_code == 200

    span = fake_lf.spans[-1]
    assert span.name == "drf.request"
    assert span.attrs["http.route"] == "api/dashboard/summary/"
    assert span.attrs["drf.view_name"] == "dashboard-summary"
    assert span.attrs["http.status_code"] == 200
    assert span.attrs["user.id"] == 42


def test_verify_logfire_command_emits_spans_and_never_prints_token(monkeypatch):
    fake_lf = _FakeLogfire()
    secret_token = "pylf_v1_us_super_secret_rotated_999"
    monkeypatch.setattr(log_mod, "logfire", fake_lf)
    monkeypatch.setenv("LOGFIRE_TOKEN", secret_token)
    monkeypatch.setenv("LOGFIRE_ENVIRONMENT", "staging")
    monkeypatch.setenv("LOGFIRE_SERVICE_NAME", "causaltwin-staging")
    monkeypatch.setattr(log_mod, "get_settings", lambda: AppSettings(_env_file=None))

    stdout = io.StringIO()
    call_command("verify_logfire", "--strict", stdout=stdout)
    output = stdout.getvalue()

    assert secret_token not in output
    assert "causaltwin-staging" in output
    assert "staging" in output
    assert "Flush completed       : yes" in output
    assert fake_lf.flushed is True

    span_names = {s.name for s in fake_lf.spans}
    assert {
        "observability.verify_logfire",
        "drf.verify_probe",
        "http.verify_probe",
        "llm.verify_probe",
    }.issubset(span_names)


def test_verify_logfire_strict_fails_when_token_missing(monkeypatch):
    fake_lf = _FakeLogfire()
    monkeypatch.setattr(log_mod, "logfire", fake_lf)
    monkeypatch.delenv("LOGFIRE_TOKEN", raising=False)
    monkeypatch.setattr(log_mod, "get_settings", lambda: AppSettings(_env_file=None))

    stdout = io.StringIO()
    with pytest.raises(CommandError):
        call_command("verify_logfire", "--strict", stdout=stdout)
    assert "LOGFIRE_TOKEN set     : no" in stdout.getvalue()
