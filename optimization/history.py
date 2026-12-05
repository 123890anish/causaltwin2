"""Authoritative executed-action history for cooldown enforcement.

An empty in-memory ``ActionHistory()`` is never proof that no action was
previously executed. History is resolved from an explicit backend; if the
backend is missing, fails, or cannot confirm a genuinely new service, action
authorization is blocked.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Iterable, Mapping, Sequence

from optimization.schemas import ActionHistory


class HistoryStatus(str, Enum):
    VERIFIED_EMPTY = "verified_empty"
    VERIFIED_WITH_ACTIONS = "verified_with_actions"
    UNAVAILABLE = "unavailable"
    LOOKUP_FAILED = "lookup_failed"
    INVALID = "invalid"


class HistoryBackendError(RuntimeError):
    """Raised by a backend when executed-action history cannot be retrieved."""


@dataclass(frozen=True)
class ExecutedAction:
    action_id: str
    action_type: str
    executed_at: datetime
    service: str
    idempotency_key: str
    source: str = "authorized_execution"

    def as_dict(self) -> dict[str, Any]:
        return {
            "action_id": self.action_id,
            "action_type": self.action_type,
            "executed_at": self.executed_at.isoformat(),
            "service": self.service,
            "idempotency_key": self.idempotency_key,
            "source": self.source,
        }


@dataclass(frozen=True)
class ActionHistorySnapshot:
    status: HistoryStatus
    service: str
    actions: tuple[ExecutedAction, ...] = ()
    issues: tuple[str, ...] = ()
    source: str = "unspecified"
    checked_at: datetime | None = None

    @property
    def verified(self) -> bool:
        return self.status in (
            HistoryStatus.VERIFIED_EMPTY,
            HistoryStatus.VERIFIED_WITH_ACTIONS,
        )

    @property
    def last_action_at(self) -> datetime | None:
        if not self.actions:
            return None
        return max(a.executed_at for a in self.actions)

    @property
    def last_action_type(self) -> str | None:
        if not self.actions:
            return None
        latest = max(self.actions, key=lambda a: a.executed_at)
        return latest.action_type

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "service": self.service,
            "verified": self.verified,
            "actions": [a.as_dict() for a in self.actions],
            "issues": list(self.issues),
            "source": self.source,
            "checked_at": self.checked_at.isoformat() if self.checked_at else None,
        }


class ActionHistoryBackend:
    """Interface for authoritative executed-action history retrieval."""

    name = "abstract"

    def load(self, service: str) -> Sequence[Mapping[str, Any]]:
        raise NotImplementedError

    def genuinely_new(self, service: str) -> bool:
        """True only when the backend can prove the service has no prior actions."""

        return False


class MissingActionHistoryBackend(ActionHistoryBackend):
    """No history source configured; authorization must be blocked."""

    name = "missing"

    def load(self, service: str) -> Sequence[Mapping[str, Any]]:
        raise HistoryBackendError("no executed-action history backend configured")


class InMemoryActionHistoryBackend(ActionHistoryBackend):
    """Explicit, testable backend. Never defaults to 'no actions'."""

    name = "in_memory"

    def __init__(
        self,
        records: Iterable[Mapping[str, Any]] | None = None,
        *,
        genuinely_new_services: Iterable[str] = (),
    ) -> None:
        self._records: list[dict[str, Any]] = [dict(r) for r in (records or [])]
        self._new_services = set(genuinely_new_services)
        self._seen_keys: set[str] = {str(r.get("idempotency_key")) for r in self._records}
        self._lock = threading.Lock()

    def load(self, service: str) -> Sequence[Mapping[str, Any]]:
        with self._lock:
            return [
                dict(r) for r in self._records if str(r.get("service")) == service
            ]

    def genuinely_new(self, service: str) -> bool:
        return service in self._new_services

    def record_execution(self, record: Mapping[str, Any]) -> None:
        """Atomically persist one executed action; duplicate keys are rejected."""

        key = str(record.get("idempotency_key") or "")
        if not key:
            raise HistoryBackendError("missing idempotency_key")
        with self._lock:
            if key in self._seen_keys:
                raise HistoryBackendError(f"duplicate action request: {key}")
            self._seen_keys.add(key)
            entry = dict(record)
            entry.setdefault("source", "authorized_execution")
            self._records.append(entry)
            self._new_services.discard(str(entry.get("service")))


class DjangoExecutedActionHistoryBackend(ActionHistoryBackend):
    """Reads the authoritative ``ExecutedActionRecord`` table."""

    name = "django_executed_action_record"

    def __init__(self, known_new_services: Iterable[str] = ()) -> None:
        # Only services explicitly registered as new may return verified-empty
        # history. Silence from the database is never assumed to mean "new".
        self._known_new_services = set(known_new_services)

    def genuinely_new(self, service: str) -> bool:
        return service in self._known_new_services

    def load(self, service: str) -> Sequence[Mapping[str, Any]]:
        try:
            from ranking.models import ExecutedActionRecord
        except Exception as exc:  # noqa: BLE001 - Django may not be configured
            raise HistoryBackendError(
                f"executed-action history backend unavailable: {exc}"
            ) from exc
        rows = ExecutedActionRecord.objects.filter(service=service)
        return [
            {
                "action_id": row.action_id,
                "action_type": row.action_type,
                "executed_at": row.executed_at,
                "service": row.service,
                "idempotency_key": row.idempotency_key,
                "source": row.source,
            }
            for row in rows
        ]


def default_history_backend() -> ActionHistoryBackend:
    """Production default: DB-backed history; never an empty in-memory list."""

    try:
        from django.apps import apps

        if apps.ready and apps.is_installed("ranking"):
            return DjangoExecutedActionHistoryBackend()
    except Exception:  # noqa: BLE001
        pass
    return MissingActionHistoryBackend()


def _coerce_datetime(value: Any, field_name: str, issues: list[str]) -> datetime | None:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            issues.append(f"invalid {field_name}: {value!r}")
            return None
    else:
        issues.append(f"missing/invalid {field_name}: {value!r}")
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def resolve_action_history(
    service: str,
    backend: ActionHistoryBackend | None = None,
    *,
    now: datetime | None = None,
) -> ActionHistorySnapshot:
    """Resolve executed-action history, failing closed on any gap."""

    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    checked_at = now
    backend = backend or MissingActionHistoryBackend()
    issues: list[str] = []

    try:
        raw = list(backend.load(service))
    except Exception as exc:  # noqa: BLE001 - lookup failures must be explicit
        return ActionHistorySnapshot(
            status=HistoryStatus.LOOKUP_FAILED,
            service=service,
            issues=(f"history lookup failed: {exc}",),
            source=backend.name,
            checked_at=checked_at,
        )

    actions: list[ExecutedAction] = []
    for row in raw:
        action_id = str(row.get("action_id") or "").strip()
        if not action_id:
            issues.append("history record missing action_id")
            continue
        executed_at = _coerce_datetime(row.get("executed_at"), "executed_at", issues)
        if executed_at is None:
            continue
        if executed_at > now + timedelta(seconds=5):
            issues.append(f"future executed_at for action {action_id}")
            continue
        actions.append(
            ExecutedAction(
                action_id=action_id,
                action_type=str(row.get("action_type") or ""),
                executed_at=executed_at,
                service=str(row.get("service") or service),
                idempotency_key=str(row.get("idempotency_key") or action_id),
                source=str(row.get("source") or "authorized_execution"),
            )
        )

    if issues:
        return ActionHistorySnapshot(
            status=HistoryStatus.INVALID,
            service=service,
            actions=tuple(actions),
            issues=tuple(issues),
            source=backend.name,
            checked_at=checked_at,
        )
    if not actions:
        if backend.genuinely_new(service):
            return ActionHistorySnapshot(
                status=HistoryStatus.VERIFIED_EMPTY,
                service=service,
                issues=("no prior executed actions (verified new service)",),
                source=backend.name,
                checked_at=checked_at,
            )
        return ActionHistorySnapshot(
            status=HistoryStatus.UNAVAILABLE,
            service=service,
            issues=(
                "empty history cannot be verified; an empty in-memory list is "
                "not proof that no action was previously executed",
            ),
            source=backend.name,
            checked_at=checked_at,
        )
    return ActionHistorySnapshot(
        status=HistoryStatus.VERIFIED_WITH_ACTIONS,
        service=service,
        actions=tuple(actions),
        source=backend.name,
        checked_at=checked_at,
    )


def verified_empty_history(
    service: str = "test-service",
    *,
    now: datetime | None = None,
) -> ActionHistory:
    """Explicitly verified empty history for offline tests only.

    Production code must use :func:`resolve_action_history` with a real
    backend; this helper is never used by the recommendation workflow.
    """

    snapshot = ActionHistorySnapshot(
        status=HistoryStatus.VERIFIED_EMPTY,
        service=service,
        issues=("no prior executed actions (explicit test fixture)",),
        source="test_fixture",
        checked_at=now or datetime.now(timezone.utc),
    )
    return to_action_history(snapshot)


def history_with_actions(
    records: Iterable[Mapping[str, Any]],
    *,
    service: str = "test-service",
    now: datetime | None = None,
) -> ActionHistory:
    """Explicit verified history with prior actions for offline tests."""

    backend = InMemoryActionHistoryBackend(records, genuinely_new_services=(service,))
    snapshot = resolve_action_history(service, backend, now=now)
    if not snapshot.verified:
        raise HistoryBackendError("invalid test history: " + "; ".join(snapshot.issues))
    return to_action_history(snapshot)


def to_action_history(snapshot: ActionHistorySnapshot) -> ActionHistory:
    """Convert a verified snapshot into the legacy constraint input."""

    return ActionHistory(
        last_action_at=snapshot.last_action_at,
        last_action_type=snapshot.last_action_type,
        verified=snapshot.verified,
        history_status=snapshot.status.value,
        service=snapshot.service,
        source=snapshot.source,
        issues=snapshot.issues,
        recent_actions=tuple(
            (a.action_id, a.action_type, a.executed_at) for a in snapshot.actions
        ),
    )
