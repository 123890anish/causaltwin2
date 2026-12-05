"""Episode-aware, leakage-free splitting for NNR.

Splits are grouped by independent fault-injection episode / experiment ID and
persisted as deterministic manifests.  There is deliberately no sliding-window
random-split fallback: related windows must never cross a split boundary.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

INSUFFICIENT_GROUPS_STATUS = "NNR_INSUFFICIENT_INDEPENDENT_EPISODES"


class DataLeakageError(ValueError):
    """Raised when split evidence is missing, duplicated or leaking."""


@dataclass(frozen=True)
class SplitManifest:
    """Persisted, deterministic group-aware split."""

    group_column: str
    seed: int
    splits: dict[str, tuple[str, ...]]
    dataset_hash: str
    passed: bool
    issues: tuple[str, ...] = ()
    scenario_family_overlap: dict[str, tuple[str, ...]] = field(default_factory=dict)
    n_independent_groups: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_column": self.group_column,
            "seed": self.seed,
            "splits": {k: list(v) for k, v in self.splits.items()},
            "dataset_hash": self.dataset_hash,
            "passed": self.passed,
            "issues": list(self.issues),
            "scenario_family_overlap": {
                k: list(v) for k, v in self.scenario_family_overlap.items()
            },
            "n_independent_groups": self.n_independent_groups,
        }

    def write(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target


def _stable_hash(records: Sequence[Mapping[str, Any]]) -> str:
    payload = json.dumps(
        [dict(r) for r in records], sort_keys=True, default=str, ensure_ascii=True
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _episode_id(record: Mapping[str, Any], group_column: str) -> str:
    value = record.get(group_column)
    if value is None or not str(value).strip():
        raise DataLeakageError(f"missing or blank {group_column} in record")
    return str(value).strip()


def group_aware_split(
    records: Sequence[Mapping[str, Any]],
    *,
    group_column: str = "episode_id",
    family_column: str | None = "scenario_family",
    fractions: Mapping[str, float] | None = None,
    seed: int = 9001,
) -> SplitManifest:
    """Split records by independent episode/pair ID.

    All windows (treatment + control) from one episode are kept together.
    Duplicated episode IDs are rejected rather than deduplicated.  Scenario
    family overlap across splits is detected and reported.
    """

    fractions = dict(fractions or {"train": 0.6, "validation": 0.2, "test": 0.2})
    if not np.isclose(sum(fractions.values()), 1.0):
        raise DataLeakageError("split fractions must sum to 1.0")
    if any(v <= 0 for v in fractions.values()):
        raise DataLeakageError("split fractions must be positive")

    episode_to_rows: dict[str, list[Mapping[str, Any]]] = {}
    episode_family: dict[str, str] = {}
    issues: list[str] = []
    for rec in records:
        try:
            ep = _episode_id(rec, group_column)
        except DataLeakageError as exc:
            issues.append(str(exc))
            continue
        if ep in episode_to_rows:
            # Related windows may share an episode; duplicate identifiers are
            # only an error when they are the *same* intervention record.
            fingerprint = json.dumps(dict(rec), sort_keys=True, default=str)
            if any(
                json.dumps(dict(r), sort_keys=True, default=str) == fingerprint
                for r in episode_to_rows[ep]
            ):
                issues.append(f"duplicate {group_column} record: {ep}")
            episode_to_rows[ep].append(rec)
        else:
            episode_to_rows[ep] = [rec]
            if family_column and family_column in rec:
                episode_family[ep] = str(rec[family_column])

    n_groups = len(episode_to_rows)
    if n_groups < 3:
        issues.append(
            f"{INSUFFICIENT_GROUPS_STATUS}: need at least three independent "
            f"groups for train/validation/test, found {n_groups}"
        )
    for split_name in fractions:
        if n_groups >= 3 and n_groups * fractions[split_name] < 1:
            issues.append(
                f"{INSUFFICIENT_GROUPS_STATUS}: {split_name} split has no "
                f"independent episode at {n_groups} groups"
            )

    groups = sorted(episode_to_rows)
    rng = np.random.default_rng(seed)
    # Shuffle whole episodes, then allocate by cumulative fraction. related
    # windows never cross the boundary because the group is atomic.
    shuffled = list(rng.permutation(groups))
    splits: dict[str, tuple[str, ...]] = {k: () for k in fractions}
    cursor = 0
    names = list(fractions)
    for idx, name in enumerate(names):
        count = (
            n_groups - cursor
            if idx == len(names) - 1
            else max(1, int(round(n_groups * fractions[name])))
        )
        splits[name] = tuple(shuffled[cursor : cursor + count])
        cursor += count

    # Leakage audit: episodes must be disjoint and scenario families must not
    # span more than one split.
    for a_idx, a_name in enumerate(names):
        for b_name in names[a_idx + 1 :]:
            overlap = set(splits[a_name]) & set(splits[b_name])
            if overlap:
                issues.append(f"episode leakage between {a_name}/{b_name}: {sorted(overlap)}")

    family_overlap: dict[str, tuple[str, ...]] = {}
    if family_column:
        family_splits: dict[str, set[str]] = {}
        for name, eps in splits.items():
            for ep in eps:
                family = episode_family.get(ep)
                if family:
                    family_splits.setdefault(family, set()).add(name)
        for family, names_set in family_splits.items():
            if len(names_set) > 1:
                family_overlap[family] = tuple(sorted(names_set))
                issues.append(
                    f"scenario_family {family!r} spans splits {sorted(names_set)}"
                )

    passed = not issues
    return SplitManifest(
        group_column=group_column,
        seed=seed,
        splits=splits,
        dataset_hash=_stable_hash(records),
        passed=passed,
        issues=tuple(issues),
        scenario_family_overlap=family_overlap,
        n_independent_groups=n_groups,
    )


def detect_episode_leakage(
    manifest: SplitManifest,
    records: Sequence[Mapping[str, Any]],
) -> list[str]:
    """Verify that every record's episode appears in at most one split."""

    placement: dict[str, str] = {}
    violations: list[str] = []
    for split_name, eps in manifest.splits.items():
        for ep in eps:
            if ep in placement:
                violations.append(
                    f"episode {ep} appears in both {placement[ep]} and {split_name}"
                )
            placement[ep] = split_name
    for rec in records:
        try:
            ep = _episode_id(rec, manifest.group_column)
        except DataLeakageError as exc:
            violations.append(str(exc))
            continue
        if ep not in placement:
            violations.append(f"episode {ep} from records is absent from split manifest")
    return violations


def fit_training_only_normalizer(train_features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit mean/std on training rows only.

    Validation/test statistics must never be passed here.  The returned std
    is clamped away from zero to avoid division-by-zero fabrication.
    """

    arr = np.asarray(train_features, dtype=float)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise DataLeakageError("training features must be a non-empty 2-D array")
    if not np.all(np.isfinite(arr)):
        raise DataLeakageError("non-finite training features")
    mu = arr.mean(axis=0)
    sd = arr.std(axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return mu, sd


def require_sufficient_groups(manifest: SplitManifest) -> None:
    """Reject training when group counts cannot support the intended split.

    No arbitrary minimum sample-size rule is imposed: the requirement is
    structural (one independent episode per split) and any further adequacy
    claim must be justified statistically with measured evidence.
    """

    if not manifest.passed:
        raise DataLeakageError(
            "group-aware split failed: " + "; ".join(manifest.issues)
        )
    for name, eps in manifest.splits.items():
        if not eps:
            raise DataLeakageError(
                f"insufficient independent episodes for {name} split; "
                "provide further evidence or statistical justification"
            )
