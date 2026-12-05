"""Centralized canonical intervention taxonomy for the NNR subsystem.

This module is the single source of truth for intervention names used by
dataset builders, models, ranking logic and evaluation.

Legacy identifiers are accepted *only* through :data:`LEGACY_ALIASES`, an
explicit and documented compatibility mapping.  Any name that is neither a
canonical identifier nor a documented legacy alias raises
:class:`InterventionValidationError`; there are deliberately no silent
fallback categories or fallback multipliers.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Iterable, Mapping

INTERVENTION_ENUM_VERSION = "nnr_intervention_enum_v2"


class InterventionValidationError(ValueError):
    """Raised when an intervention name/action is unknown or malformed."""


class CanonicalIntervention(str, Enum):
    """Canonical intervention categories.

    The first five members are the validated intervention categories used for
    NNR evidence and labels.  ``RATE_LIMITING`` and ``PARAMETER_TUNING`` are
    retained as *operational candidate* categories that the candidate
    generator still emits; they are not treated as validated evidence
    categories until matched-pair outcomes exist for them.  The two control
    members describe do-nothing arms and are never treatments.
    """

    REPLICA_SCALING = "replica_scaling"
    CPU_LIMIT_ADJUSTMENT = "cpu_limit_adjustment"
    MEMORY_LIMIT_ADJUSTMENT = "memory_limit_adjustment"
    TRAFFIC_SHIFTING = "traffic_shifting"
    COMBINED_CPU_REPLICA = "combined_cpu_replica"

    RATE_LIMITING = "rate_limiting"
    PARAMETER_TUNING = "parameter_tuning"

    NO_ACTION_CONTROL = "no_action_control"
    BASELINE_OBSERVATION = "baseline_observation"

    @property
    def is_treatment(self) -> bool:
        return self not in CONTROL_CATEGORIES

    @property
    def is_control(self) -> bool:
        return self in CONTROL_CATEGORIES

    @property
    def is_combined(self) -> bool:
        return self is CanonicalIntervention.COMBINED_CPU_REPLICA

    @property
    def is_validated_evidence_category(self) -> bool:
        return self in VALIDATED_EVIDENCE_CATEGORIES


InterventionType = CanonicalIntervention


VALIDATED_EVIDENCE_CATEGORIES = frozenset(
    {
        CanonicalIntervention.REPLICA_SCALING,
        CanonicalIntervention.CPU_LIMIT_ADJUSTMENT,
        CanonicalIntervention.MEMORY_LIMIT_ADJUSTMENT,
        CanonicalIntervention.TRAFFIC_SHIFTING,
        CanonicalIntervention.COMBINED_CPU_REPLICA,
    }
)

CONTROL_CATEGORIES = frozenset(
    {
        CanonicalIntervention.NO_ACTION_CONTROL,
        CanonicalIntervention.BASELINE_OBSERVATION,
    }
)

COMBINED_CATEGORY = CanonicalIntervention.COMBINED_CPU_REPLICA

#: Explicit, documented legacy -> canonical compatibility mapping.
#: Never add an entry here that would make an unknown identifier look valid.
LEGACY_ALIASES: Mapping[str, str] = {
    "scale_replicas": "replica_scaling",
    "traffic_shift": "traffic_shifting",
    "cpu_limit_adjust": "cpu_limit_adjustment",
    "increase_cpu_limit": "cpu_limit_adjustment",
    "mem_limit_adjustment": "memory_limit_adjustment",
    "increase_mem_limit": "memory_limit_adjustment",
    "combined_cpu_and_replica": "combined_cpu_replica",
}

CANONICAL_VALUES: frozenset[str] = frozenset(i.value for i in CanonicalIntervention)


def validate_alias_map(aliases: Mapping[str, str] = LEGACY_ALIASES) -> None:
    """Reject a compatibility map whose aliases collide with canonical names.

    Two kinds of collision are rejected:

    * an alias that is itself a canonical name but maps somewhere else;
    * an alias that maps to an unknown canonical value.
    """

    for alias, target in aliases.items():
        if alias in LEGACY_ALIASES and LEGACY_ALIASES[alias] != target:
            raise InterventionValidationError(
                f"legacy alias {alias!r} collides with documented mapping "
                f"({LEGACY_ALIASES[alias]!r} != {target!r})"
            )
        if alias in CANONICAL_VALUES and alias != target:
            raise InterventionValidationError(
                f"legacy alias {alias!r} collides with canonical identifier"
            )
        if target not in CANONICAL_VALUES:
            raise InterventionValidationError(
                f"legacy alias {alias!r} maps to unknown canonical {target!r}"
            )
        if alias == target:
            raise InterventionValidationError(
                f"legacy alias {alias!r} is redundant (already canonical)"
            )


validate_alias_map()


def canonicalize_intervention(
    name: Any,
    *,
    allow_legacy: bool = True,
    field: str = "intervention",
) -> CanonicalIntervention:
    """Return the canonical enum member for ``name``.

    Parameters
    ----------
    name:
        A canonical string, a :class:`CanonicalIntervention`, a string enum
        from another module, or a documented legacy alias.
    allow_legacy:
        When ``False`` only canonical identifiers are accepted.
    field:
        Name used in the error message for better diagnostics.

    Raises
    ------
    InterventionValidationError
        If the name is missing, malformed, unknown, or a legacy alias is used
        while ``allow_legacy`` is ``False``.
    """

    if isinstance(name, CanonicalIntervention):
        return name
    if isinstance(name, Enum):
        name = name.value
    if not isinstance(name, str) or not name.strip():
        raise InterventionValidationError(f"missing {field} identifier: {name!r}")
    key = name.strip()
    if key in CANONICAL_VALUES:
        return CanonicalIntervention(key)
    if allow_legacy and key in LEGACY_ALIASES:
        return CanonicalIntervention(LEGACY_ALIASES[key])
    hint = f" (legacy alias; pass allow_legacy=True)" if key in LEGACY_ALIASES else ""
    raise InterventionValidationError(
        f"unknown {field} identifier {name!r}{hint}; "
        f"expected one of {sorted(CANONICAL_VALUES)}"
    )


def require_action_id(record: Mapping[str, Any], *, field: str = "action_id") -> str:
    """Return a non-empty action identifier or raise."""

    value = record.get(field)
    if not isinstance(value, str) or not value.strip():
        raise InterventionValidationError(f"missing {field} in intervention record")
    return value.strip()


def canonicalize_record(
    record: Mapping[str, Any],
    *,
    allow_legacy: bool = True,
    name_field: str = "intervention",
) -> dict[str, Any]:
    """Return a copy of ``record`` with its intervention name canonicalized.

    ``action_id`` is mandatory: unknown actions must never receive a
    fabricated utility value.
    """

    out = dict(record)
    out["action_id"] = require_action_id(record)
    out[name_field] = canonicalize_intervention(
        record.get(name_field), allow_legacy=allow_legacy, field=name_field
    ).value
    return out


def is_combined(name: Any) -> bool:
    """True only for the combined CPU+replica category."""

    return canonicalize_intervention(name) is COMBINED_CATEGORY


def all_names() -> tuple[str, ...]:
    return tuple(i.value for i in CanonicalIntervention)


def legacy_names() -> Iterable[str]:
    return tuple(LEGACY_ALIASES)
