"""Secret-safe Django & DRF observability middleware for Logfire tracing."""

from __future__ import annotations

from asgiref.sync import iscoroutinefunction
from django.utils.decorators import sync_and_async_middleware

from config.logging import sanitize_url, traced_span


def _safe_set_attribute(span: object, key: str, value: object) -> None:
    setter = getattr(span, "set_attribute", None)
    if callable(setter):
        setter(key, value)


def _enrich_response_span(span: object, request: object, response: object) -> None:
    resolver = getattr(request, "resolver_match", None)
    if resolver is not None:
        if getattr(resolver, "route", None):
            _safe_set_attribute(span, "http.route", str(resolver.route))
        if getattr(resolver, "view_name", None):
            _safe_set_attribute(span, "drf.view_name", str(resolver.view_name))

    status_code = getattr(response, "status_code", None)
    if status_code is not None:
        _safe_set_attribute(span, "http.status_code", int(status_code))

    user = getattr(request, "user", None)
    is_authenticated = bool(getattr(user, "is_authenticated", False))
    _safe_set_attribute(span, "auth.authenticated", is_authenticated)
    if is_authenticated and getattr(user, "id", None) is not None:
        _safe_set_attribute(span, "user.id", int(user.id))


@sync_and_async_middleware
def LogfireDRFObservabilityMiddleware(get_response):
    """Attach sanitized DRF route, status, and user metadata to Logfire spans."""

    if iscoroutinefunction(get_response):

        async def async_middleware(request):
            path = getattr(request, "path", "")
            if not path.startswith("/api/"):
                return await get_response(request)

            method = getattr(request, "method", "GET")
            with traced_span(
                "drf.request",
                http_method=method,
                http_path=sanitize_url(path),
            ) as span:
                response = await get_response(request)
                _enrich_response_span(span, request, response)
                return response

        return async_middleware

    def sync_middleware(request):
        path = getattr(request, "path", "")
        if not path.startswith("/api/"):
            return get_response(request)

        method = getattr(request, "method", "GET")
        with traced_span(
            "drf.request",
            http_method=method,
            http_path=sanitize_url(path),
        ) as span:
            response = get_response(request)
            _enrich_response_span(span, request, response)
            return response

    return sync_middleware
