"""Validated application settings loaded once at startup via pydantic-settings."""

import json
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parent.parent


class AppSettings(BaseSettings):
    """Centralized, validated configuration for backend and data_pipeline."""

    model_config = SettingsConfigDict(
        env_prefix="CAUSALTWIN_",
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Core
    env: Literal["development", "staging", "production", "test"] = "development"
    debug: bool = True
    secret_key: str = Field(
        default="dev-only-change-me-in-production-32-chars-min",
        min_length=16,
    )

    # Hosts & CORS
    allowed_hosts: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["localhost", "127.0.0.1"]
    )
    cors_allowed_origins: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ]
    )

    # Database
    database_path: Path = Field(default=REPO_ROOT / "backend" / "db.sqlite3")

    # JWT
    jwt_access_minutes: int = Field(default=30, ge=1, le=1440)
    jwt_refresh_days: int = Field(default=7, ge=1, le=90)

    # Data pipeline
    pipeline_chunk_size: int = Field(default=128, ge=16, le=4096)
    pipeline_sample_points: int = Field(default=360, ge=24, le=5000)
    pipeline_cache_ttl_seconds: int = Field(default=300, ge=5, le=86400)

    # Logfire observability (prefer standard LOGFIRE_* vars, fall back to CAUSALTWIN_*)
    logfire_enabled: bool = True
    logfire_send_to_logfire: Literal["always", "never", "if-token-present"] = (
        "if-token-present"
    )
    logfire_service_name: str = "causaltwin-backend"
    logfire_service_name_override: str | None = Field(
        default=None,
        validation_alias=AliasChoices("LOGFIRE_SERVICE_NAME"),
    )
    logfire_environment: str | None = Field(
        default=None,
        validation_alias=AliasChoices("LOGFIRE_ENVIRONMENT"),
    )
    logfire_token: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("LOGFIRE_TOKEN"),
        repr=False,
        exclude=True,
    )

    @field_validator("logfire_token", mode="before")
    @classmethod
    def _normalize_logfire_token(cls, value: object) -> object:
        if value is None:
            return None
        if isinstance(value, SecretStr):
            stripped = value.get_secret_value().strip()
            return SecretStr(stripped) if stripped else None
        if isinstance(value, str):
            stripped = value.strip()
            return stripped if stripped else None
        return value

    @field_validator("logfire_environment", "logfire_service_name_override", mode="before")
    @classmethod
    def _normalize_optional_str(cls, value: object) -> str | None:
        if value is None:
            return None
        stripped = str(value).strip()
        return stripped if stripped else None

    @field_validator("allowed_hosts", "cors_allowed_origins", mode="before")
    @classmethod
    def _parse_comma_list(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            if stripped.startswith("["):
                return json.loads(stripped)
            return [item.strip() for item in stripped.split(",") if item.strip()]
        return value

    @property
    def resolved_logfire_environment(self) -> str:
        """Return LOGFIRE_ENVIRONMENT if set, otherwise fall back to CAUSALTWIN_ENV."""
        return self.logfire_environment or self.env

    @property
    def resolved_logfire_service_name(self) -> str:
        """Return LOGFIRE_SERVICE_NAME if set, otherwise CAUSALTWIN_LOGFIRE_SERVICE_NAME."""
        return self.logfire_service_name_override or self.logfire_service_name

    @property
    def has_logfire_token(self) -> bool:
        """Return True when a non-empty LOGFIRE_TOKEN is configured."""
        return bool(self.logfire_token and self.logfire_token.get_secret_value().strip())


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Validate and cache settings once per process."""
    return AppSettings()
