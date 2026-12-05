"""Training-eligibility gate for intervention evidence used by NNR.

The reconciled Stage 9C pilot and follow-up datasets are exploratory and
``training_eligible=false``.  This module inspects the actual manifests and
refuses to open a training path when sufficient approved evidence is absent.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

TRAINING_BLOCKED_STATUS = "NNR_TRAINING_BLOCKED_INSUFFICIENT_INTERVENTION_EVIDENCE"
PRESERVED_DATASET_PREFIXES = (
    "stage9c_pilot_v1",
    "stage9c_followup_v1",
    "stage9",
    "stage9b",
)


class NNRTrainingBlocked(RuntimeError):
    """Raised to block NNR training/fine-tuning on insufficient evidence."""


@dataclass(frozen=True)
class DatasetEligibility:
    status: str
    eligible_sources: tuple[str, ...] = ()
    ineligible_sources: tuple[tuple[str, str], ...] = ()
    independent_episodes: int = 0
    category_episode_counts: dict[str, int] = field(default_factory=dict)
    min_independent_episodes: int = 3
    min_episodes_per_category: int = 0
    reasons: tuple[str, ...] = ()
    inspected_paths: tuple[str, ...] = field(default_factory=tuple)

    @property
    def training_allowed(self) -> bool:
        return self.status != TRAINING_BLOCKED_STATUS


def inspect_intervention_datasets(
    root: str | Path = "data/interventions",
    *,
    min_independent_episodes: int = 3,
    min_episodes_per_category: int = 0,
) -> DatasetEligibility:
    """Read every available intervention manifest without modifying data.

    Note: ``min_independent_episodes=3`` is only the minimum basic split gate
    (train/validation/test); production training should also enforce per-category
    minimum counts via ``min_episodes_per_category`` and statistical power checks.
    """

    root_path = Path(root)
    inspected: list[str] = []
    eligible: list[str] = []
    ineligible: list[tuple[str, str]] = []
    reasons: list[str] = []
    episodes = 0
    category_counts: dict[str, int] = {}

    if not root_path.exists():
        return DatasetEligibility(
            status=TRAINING_BLOCKED_STATUS,
            min_independent_episodes=min_independent_episodes,
            min_episodes_per_category=min_episodes_per_category,
            reasons=(f"intervention data root missing: {root_path}",),
        )

    for manifest in sorted(root_path.glob("*/processed/experiment_manifest.json")):
        name = manifest.parents[1].name
        inspected.append(str(manifest))
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            ineligible.append((name, f"unreadable manifest: {exc}"))
            continue
        is_eligible = data.get("training_eligible") is True
        evidence = str(data.get("evidence_status") or "")
        if evidence == "exploratory_pilot":
            is_eligible = False
        if is_eligible:
            eligible.append(name)
            episodes += int(data.get("paired_effects_count", 0))
            raw_cats = data.get("category_episode_counts") or data.get("episodes_by_category") or {}
            if isinstance(raw_cats, dict):
                for cat, count in raw_cats.items():
                    category_counts[str(cat)] = category_counts.get(str(cat), 0) + int(count)
        else:
            reason = str(
                data.get("training_restriction")
                or f"training_eligible={data.get('training_eligible')}, evidence_status={evidence!r}"
            )
            ineligible.append((name, reason))

    # Datasets with no manifest (historical Stage 9 / 9B) cannot be shown to
    # contain measured matched-pair outcomes suitable for NNR training.
    for child in sorted(root_path.iterdir()):
        if not child.is_dir():
            continue
        if not (child / "processed" / "experiment_manifest.json").exists():
            ineligible.append(
                (child.name, "no experiment manifest / provenance available")
            )

    independent_episodes = episodes
    if not eligible:
        reasons.append(
            "no training-eligible intervention dataset with validated matched-pair outcomes"
        )
    if independent_episodes < min_independent_episodes:
        reasons.append(
            f"fewer than {min_independent_episodes} independent matched-pair episodes are available "
            f"(found {independent_episodes}); three groups is only a minimum split gate, "
            "provide further evidence or statistical justification"
        )
    if min_episodes_per_category > 0:
        if not category_counts:
            reasons.append(
                "missing per-category episode counts required for category coverage gate "
                f"(min_episodes_per_category={min_episodes_per_category})"
            )
        else:
            under_covered = {
                cat: cnt
                for cat, cnt in sorted(category_counts.items())
                if cnt < min_episodes_per_category
            }
            if under_covered:
                reasons.append(
                    f"insufficient episodes per intervention category "
                    f"(required >= {min_episodes_per_category}): {under_covered}"
                )

    blocked = bool(reasons) or not eligible
    return DatasetEligibility(
        status=TRAINING_BLOCKED_STATUS if blocked else "NNR_TRAINING_ELIGIBLE",
        eligible_sources=tuple(eligible),
        ineligible_sources=tuple(ineligible),
        independent_episodes=independent_episodes,
        category_episode_counts=category_counts,
        min_independent_episodes=min_independent_episodes,
        min_episodes_per_category=min_episodes_per_category,
        reasons=tuple(reasons),
        inspected_paths=tuple(inspected),
    )


def require_training_evidence(
    root: str | Path = "data/interventions",
    *,
    min_independent_episodes: int = 3,
    min_episodes_per_category: int = 0,
) -> DatasetEligibility:
    """Raise :class:`NNRTrainingBlocked` unless evidence is sufficient."""

    result = inspect_intervention_datasets(
        root,
        min_independent_episodes=min_independent_episodes,
        min_episodes_per_category=min_episodes_per_category,
    )
    if not result.training_allowed:
        raise NNRTrainingBlocked(
            f"{result.status}: " + "; ".join(result.reasons)
        )
    return result
