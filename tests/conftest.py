"""Shared pytest fixtures for CausalTwin's four-layer test framework."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backend"
for p in (str(REPO_ROOT), str(BACKEND_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")


@pytest.fixture
def rng() -> np.random.Generator:
    """Deterministic NumPy generator for reproducible synthetic tests."""
    return np.random.default_rng(42)


@pytest.fixture
def sample_runbook_docs() -> list[tuple[str, str]]:
    """Representative microservice runbook and historical incident corpus."""
    return [
        (
            "runbook_payment_latency",
            "Payment service p99 latency spikes above 300ms when CPU utilization exceeds 80%. "
            "Recommended mitigation: scale replicas or tune database connection pool_size.",
        ),
        (
            "runbook_db_overload",
            "PostgreSQL connection pool exhaustion causes connection_waiting_time_ms spikes "
            "and downstream inventory-service timeouts. Increase pool_size cautiously.",
        ),
        (
            "incident_2026_01_aws",
            "AWS Beanstalk deployment v2.4 caused health_check_failures and error_rate_pct surge "
            "on auth-service due to startup_duration_s exceeding grace period.",
        ),
    ]
