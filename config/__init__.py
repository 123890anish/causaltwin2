"""Shared configuration and observability package for CausalTwin."""

try:
    from config.settings import AppSettings, get_settings
except ImportError:  # pragma: no cover
    AppSettings = None  # type: ignore[assignment,misc]
    get_settings = None  # type: ignore[assignment]

__all__ = ["AppSettings", "get_settings"]
