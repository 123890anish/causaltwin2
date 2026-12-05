"""Episode-aware, leakage-free splitting for NNR.

Splits are grouped by independent fault-injection episode / matched-pair /
ranking-group ID and persisted as deterministic manifests.  There is deliberately
no sliding-window random-split fallback: related windows and treatment/control
arms of a matched pair must never cross a split boundary.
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
    pair_split_overlap: dict[str, tuple[str, ...]] = field(default_factory=dict)
    n_independent_groups: int = 0

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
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
        if self.pair_split_overlap:
            out["pair_split_overlap"] = {
                k: list(v) for k, v in self.pair_split_overlap.items()
            }
        return out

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
    pair_column: str | None = "pair_id",
    fractions: Mapping[str, float] | None = None,
    seed: int = 9001,
) -> SplitManifest:
    """Split records by independent episode/pair/ranking-group ID.

    All windows (treatment + control) from one episode/pair are kept together.
    Duplicated episode IDs are rejected rather than deduplicated.  Scenario
    family overlap across splits and treatment/control pair separation across
    splits are detected and rejected.
    """

    fractions = dict(fractions or {"train": 0.6, "validation": 0.2, "test": 0.2})
    if not np.isclose(sum(fractions.values()), 1.0):
        raise DataLeakageError("split fractions must sum to 1.0")
    if any(v <= 0 for v in fractions.values()):
        raise DataLeakageError("split fractions must be positive")

    episode_to_rows: dict[str, list[Mapping[str, Any]]] = {}
    episode_family: dict[str, str] = {}
    episode_pairs: dict[str, set[str]] = {}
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
            if family_column and family_column in rec and rec[family_column] is not None:
                episode_family[ep] = str(rec[family_column])
        if pair_column and pair_column in rec and rec[pair_column] is not None:
            pid = str(rec[pair_column]).strip()
            if pid:
                episode_pairs.setdefault(ep, set()).add(pid)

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
    # Shuffle whole episodes, then allocate by cumulative fraction. Related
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

    # Leakage audit: episodes must be disjoint, scenario families must not
    # span more than one split, and treatment/control arms sharing a pair_id
    # must never be separated across partitions.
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

    pair_overlap: dict[str, tuple[str, ...]] = {}
    if pair_column and episode_pairs:
        pair_to_splits: dict[str, set[str]] = {}
        for name, eps in splits.items():
            for ep in eps:
                for pid in episode_pairs.get(ep, ()):
                    pair_to_splits.setdefault(pid, set()).add(name)
        for pid, split_set in sorted(pair_to_splits.items()):
            if len(split_set) > 1:
                pair_overlap[pid] = tuple(sorted(split_set))
                issues.append(
                    f"treatment/control pair_id {pid!r} split across partitions {sorted(split_set)}"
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
        pair_split_overlap=pair_overlap,
        n_independent_groups=n_groups,
    )


def detect_episode_leakage(
    manifest: SplitManifest,
    records: Sequence[Mapping[str, Any]],
) -> list[str]:
    """Verify that every record's episode, pair_id, and scenario_family appear in at most one split."""

    placement: dict[str, str] = {}
    violations: list[str] = []
    for split_name, eps in manifest.splits.items():
        for ep in eps:
            if ep in placement:
                violations.append(
                    f"episode {ep} appears in both {placement[ep]} and {split_name}"
                )
            placement[ep] = split_name

    pair_placement: dict[str, str] = {}
    family_placement: dict[str, str] = {}
    for rec in records:
        try:
            ep = _episode_id(rec, manifest.group_column)
        except DataLeakageError as exc:
            violations.append(str(exc))
            continue
        if ep not in placement:
            violations.append(f"episode {ep} from records is absent from split manifest")
            continue
        split_name = placement[ep]
        pid = str(rec.get("pair_id") or "").strip()
        if pid:
            if pid in pair_placement and pair_placement[pid] != split_name:
                violations.append(
                    f"treatment/control pair_id {pid} split across {pair_placement[pid]} and {split_name}"
                )
            pair_placement[pid] = split_name
        fam = str(rec.get("scenario_family") or "").strip()
        if fam:
            if fam in family_placement and family_placement[fam] != split_name:
                violations.append(
                    f"scenario_family {fam} leaks across {family_placement[fam]} and {split_name}"
                )
            family_placement[fam] = split_name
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


def require_sufficient_groups(manifest: SplitManifest | Mapping[str, Any]) -> None:
    """Reject training when group counts cannot support the intended split.

    No arbitrary minimum sample-size rule is imposed: the requirement is
    structural (one independent episode per split) and any further adequacy
    claim must be justified statistically with measured evidence.
    """

    if isinstance(manifest, SplitManifest):
        passed = manifest.passed
        issues = manifest.issues
        splits = manifest.splits
        n_groups = manifest.n_independent_groups
    elif isinstance(manifest, Mapping):
        passed = manifest.get("passed") is True
        issues = tuple(manifest.get("issues") or ())
        splits = manifest.get("splits") or {}
        n_groups = int(manifest.get("n_independent_groups", 0))
    else:
        raise DataLeakageError("invalid split manifest type")

    if not passed:
        raise DataLeakageError(
            "group-aware split failed: " + ("; ".join(issues) or "passed=False")
        )
    if n_groups < 3:
        raise DataLeakageError(
            f"{INSUFFICIENT_GROUPS_STATUS}: split manifest has only {n_groups} independent groups (< 3)"
        )
    for name, eps in splits.items():
        if not eps:
            raise DataLeakageError(
                f"insufficient independent episodes for {name} split; "
                "provide further evidence or statistical justification"
            )
