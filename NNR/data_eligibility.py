"""Training-eligibility gate for intervention evidence used by NNR.

The reconciled Stage 9C pilot and follow-up datasets are exploratory and
``training_eligible=false``.  This module inspects the actual manifests and
measured treatment/control records on disk, verifies SHA-256 file hashes and
pair-level validity, and refuses to open a training path when sufficient
approved evidence is absent.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

from NNR.enums import (
    VALIDATED_EVIDENCE_CATEGORIES,
    CanonicalIntervention,
    InterventionValidationError,
    canonicalize_intervention,
)

TRAINING_BLOCKED_STATUS = "NNR_TRAINING_BLOCKED_INSUFFICIENT_INTERVENTION_EVIDENCE"
PRESERVED_DATASET_PREFIXES = (
    "stage9c_pilot_v1",
    "stage9c_followup_v1",
    "stage9",
    "stage9b",
)

REQUIRED_INTERVENTION_CATEGORIES: tuple[str, ...] = (
    CanonicalIntervention.REPLICA_SCALING.value,
    CanonicalIntervention.CPU_LIMIT_ADJUSTMENT.value,
    CanonicalIntervention.MEMORY_LIMIT_ADJUSTMENT.value,
    CanonicalIntervention.TRAFFIC_SHIFTING.value,
    CanonicalIntervention.COMBINED_CPU_REPLICA.value,
)

REQUIRED_MEASURED_METRICS: tuple[str, ...] = (
    "p50_ms",
    "p90_ms",
    "rps",
    "error_pct",
    "cpu_quota_util_pct",
    "mem_mb",
)

MAX_SAMPLING_GAP_S = 8.0


class NNRTrainingBlocked(RuntimeError):
    """Raised to block NNR training/fine-tuning on insufficient evidence."""


@dataclass(frozen=True)
class PairValidationReport:
    """Detailed pair-level audit for an intervention dataset."""

    total_records: int = 0
    valid_independent_pairs: int = 0
    valid_pair_ids: tuple[str, ...] = ()
    rejected_pair_ids: tuple[tuple[str, str], ...] = ()
    category_pair_counts: dict[str, int] = field(default_factory=dict)
    category_eligibility: dict[str, dict[str, Any]] = field(default_factory=dict)
    hash_verification_passed: bool = True
    issues: tuple[str, ...] = ()

    @property
    def passed(self) -> bool:
        return self.hash_verification_passed and not self.issues


@dataclass(frozen=True)
class DatasetEligibility:
    status: str
    eligible_sources: tuple[str, ...] = ()
    ineligible_sources: tuple[tuple[str, str], ...] = ()
    independent_episodes: int = 0
    category_episode_counts: dict[str, int] = field(default_factory=dict)
    category_eligibility_table: dict[str, dict[str, Any]] = field(default_factory=dict)
    min_independent_episodes: int = 3
    min_episodes_per_category: int = 0
    reasons: tuple[str, ...] = ()
    inspected_paths: tuple[str, ...] = field(default_factory=tuple)
    pair_validation_reports: dict[str, PairValidationReport] = field(default_factory=dict)

    @property
    def training_allowed(self) -> bool:
        return self.status != TRAINING_BLOCKED_STATUS


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_timestamp(value: Any) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        val = float(value)
        return val if math.isfinite(val) else None
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        pass
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _is_finite_number(value: Any) -> bool:
    if value is None or value == "" or isinstance(value, bool):
        return False
    try:
        num = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(num)


def _is_truthy_flag(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes")
    return False


def _is_falsy_flag(value: Any) -> bool:
    if isinstance(value, bool):
        return not value
    if isinstance(value, str):
        return value.strip().lower() in ("false", "0", "no")
    return False


def _is_synthetic_record(rec: Mapping[str, Any]) -> bool:
    if _is_truthy_flag(rec.get("is_synthetic")) or _is_truthy_flag(rec.get("synthetic")):
        return True
    for key in ("source_type", "evidence_status", "data_source", "source", "origin"):
        val = str(rec.get(key) or "").strip().lower()
        if "synthetic" in val or "simulated" in val or "heuristic" in val or "mock" in val:
            return True
    return False


def _load_records_from_processed_dir(processed_dir: Path) -> tuple[list[dict[str, Any]] | None, str | None]:
    """Load measured intervention records from JSON, CSV, or Parquet in ``processed_dir``."""

    json_candidates = (
        processed_dir / "intervention_outcomes.json",
        processed_dir / "intervention_records.json",
    )
    for jpath in json_candidates:
        if jpath.exists():
            try:
                payload = json.loads(jpath.read_text(encoding="utf-8"))
                if isinstance(payload, list):
                    return [dict(r) for r in payload if isinstance(r, Mapping)], None
                if isinstance(payload, dict) and isinstance(payload.get("records"), list):
                    return [dict(r) for r in payload["records"] if isinstance(r, Mapping)], None
                return None, f"malformed JSON records in {jpath}"
            except (OSError, json.JSONDecodeError) as exc:
                return None, f"unreadable JSON records {jpath}: {exc}"

    csv_path = processed_dir / "intervention_outcomes.csv"
    if csv_path.exists():
        try:
            with csv_path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                return [dict(row) for row in reader], None
        except OSError as exc:
            return None, f"unreadable CSV records {csv_path}: {exc}"

    parquet_path = processed_dir / "intervention_outcomes.parquet"
    if parquet_path.exists():
        try:
            import pandas as pd

            df = pd.read_parquet(parquet_path)
            return df.to_dict(orient="records"), None
        except Exception as exc:  # noqa: BLE001
            return None, f"unreadable Parquet records {parquet_path}: {exc}"

    return None, None


def verify_manifest_file_hashes(
    manifest_data: Mapping[str, Any],
    processed_dir: Path,
) -> tuple[bool, list[str]]:
    """Verify SHA-256 hashes recorded in ``experiment_manifest.json`` against actual files."""

    issues: list[str] = []
    hash_map = (
        manifest_data.get("file_hashes_sha256")
        or manifest_data.get("artifact_hashes_sha256")
        or manifest_data.get("hashes_sha256")
    )
    if hash_map is None:
        return True, issues
    if not isinstance(hash_map, Mapping) or not hash_map:
        issues.append("manifest file_hashes_sha256 must be a non-empty mapping when present")
        return False, issues

    dataset_root = processed_dir.parent
    for rel_name, expected_hash in hash_map.items():
        expected = str(expected_hash or "").strip().lower()
        if not expected:
            issues.append(f"empty SHA-256 hash in manifest for {rel_name!r}")
            continue
        candidate_paths = [
            processed_dir / str(rel_name),
            dataset_root / str(rel_name),
            Path(str(rel_name)),
        ]
        target = next((p for p in candidate_paths if p.exists() and p.is_file()), None)
        if target is None:
            issues.append(f"hashed dataset file missing on disk: {rel_name}")
            continue
        actual = _sha256_file(target).lower()
        if actual != expected:
            issues.append(
                f"SHA-256 mismatch for {rel_name}: manifest={expected[:16]}... != actual={actual[:16]}..."
            )
    return not issues, issues


def validate_intervention_records_for_nnr(
    records: Sequence[Mapping[str, Any]],
    *,
    manifest_data: Mapping[str, Any] | None = None,
    processed_dir: Path | None = None,
    min_pairs_per_category: int = 3,
) -> PairValidationReport:
    """Perform pair-level validation on measured treatment/control records.

    Required checks enforced:
      1. Read measured treatment/control records.
      2. Verify unique ``pair_id`` and ``experiment_id`` (or ``episode_id``) values.
      3. Verify ``treatment`` and ``control`` assignments.
      4. Check that outcomes were measured after the intervention
         (``start_timestamp < intervention_timestamp < end_timestamp``).
      5. Reject ``exploratory_pilot`` datasets and records.
      6. Reject synthetic training records.
      7. Count genuinely independent pairs.
      8. Count pairs separately for every canonical intervention category.
      9. Verify actual dataset file SHA-256 hashes against ``experiment_manifest.json``.
     10. Reject incomplete or invalid measurements.
    """

    issues: list[str] = []
    hash_ok = True
    if manifest_data is not None:
        evidence_status = str(manifest_data.get("evidence_status") or "").strip()
        if evidence_status == "exploratory_pilot":
            issues.append("dataset manifest has evidence_status='exploratory_pilot'")
        if manifest_data.get("training_eligible") is not True:
            issues.append(f"dataset manifest has training_eligible={manifest_data.get('training_eligible')!r}")
        if _is_synthetic_record(manifest_data):
            issues.append("dataset manifest indicates synthetic data source")
        if processed_dir is not None:
            hash_ok, hash_issues = verify_manifest_file_hashes(manifest_data, processed_dir)
            issues.extend(hash_issues)

    if not records:
        issues.append("no measured treatment/control records found")

    seen_experiment_ids: set[str] = set()
    duplicate_experiment_ids: set[str] = set()
    by_pair: dict[str, list[Mapping[str, Any]]] = {}

    for idx, rec in enumerate(records):
        pair_id = str(rec.get("pair_id") or "").strip()
        exp_id = str(rec.get("experiment_id") or rec.get("episode_id") or "").strip()
        if not pair_id:
            issues.append(f"record[{idx}] missing pair_id")
            continue
        if not exp_id:
            issues.append(f"record[{idx}] (pair_id={pair_id}) missing experiment_id/episode_id")
            continue
        if exp_id in seen_experiment_ids:
            duplicate_experiment_ids.add(exp_id)
            issues.append(f"duplicate experiment_id across records: {exp_id!r}")
        seen_experiment_ids.add(exp_id)
        by_pair.setdefault(pair_id, []).append(rec)

    valid_pairs: list[str] = []
    rejected_pairs: list[tuple[str, str]] = []
    category_counts: dict[str, int] = {cat: 0 for cat in REQUIRED_INTERVENTION_CATEGORIES}

    for pair_id, pair_rows in sorted(by_pair.items()):
        pair_issues: list[str] = []
        if len(pair_rows) != 2:
            pair_issues.append(
                f"expected exactly 2 records (1 treatment, 1 control), found {len(pair_rows)}"
            )
            rejected_pairs.append((pair_id, "; ".join(pair_issues)))
            continue

        treatments = [
            r for r in pair_rows
            if str(r.get("treatment_assignment") or "").strip().lower() == "treatment"
        ]
        controls = [
            r for r in pair_rows
            if str(r.get("treatment_assignment") or "").strip().lower() == "control"
        ]
        if len(treatments) != 1 or len(controls) != 1:
            pair_issues.append(
                f"invalid treatment/control assignment counts: "
                f"treatments={len(treatments)}, controls={len(controls)}"
            )
            rejected_pairs.append((pair_id, "; ".join(pair_issues)))
            continue

        t_rec = treatments[0]
        c_rec = controls[0]
        t_exp = str(t_rec.get("experiment_id") or t_rec.get("episode_id") or "").strip()
        c_exp = str(c_rec.get("experiment_id") or c_rec.get("episode_id") or "").strip()
        if t_exp == c_exp or t_exp in duplicate_experiment_ids or c_exp in duplicate_experiment_ids:
            pair_issues.append("treatment and control arms must have unique experiment_id values")

        for arm_name, arm in (("treatment", t_rec), ("control", c_rec)):
            if _is_synthetic_record(arm):
                pair_issues.append(f"{arm_name} record is synthetic")
            arm_evidence = str(arm.get("evidence_status") or "").strip()
            if arm_evidence == "exploratory_pilot":
                pair_issues.append(f"{arm_name} record is from exploratory_pilot")
            if _is_truthy_flag(arm.get("is_observational")):
                pair_issues.append(f"{arm_name} record is observational")
            if _is_truthy_flag(arm.get("is_forecast_outcome")):
                pair_issues.append(f"{arm_name} outcome is forecast-generated rather than measured")
            validity = str(arm.get("experiment_validity") or "valid").strip().lower()
            if validity != "valid":
                pair_issues.append(f"{arm_name} experiment_validity={validity!r}")

            start_ts = _parse_timestamp(arm.get("start_timestamp"))
            iv_ts = _parse_timestamp(arm.get("intervention_timestamp"))
            end_ts = _parse_timestamp(arm.get("end_timestamp"))
            if start_ts is None or iv_ts is None or end_ts is None:
                pair_issues.append(f"{arm_name} missing start/intervention/end timestamps")
            elif not (start_ts < iv_ts < end_ts):
                pair_issues.append(
                    f"{arm_name} outcome not measured strictly after intervention "
                    f"(start={start_ts}, intervention={iv_ts}, end={end_ts})"
                )

            gap = arm.get("max_step_gap_s")
            if gap is not None:
                if not _is_finite_number(gap) or float(gap) > MAX_SAMPLING_GAP_S:
                    pair_issues.append(f"{arm_name} invalid sampling gap max_step_gap_s={gap!r}")

            for metric in REQUIRED_MEASURED_METRICS:
                pre_val = arm.get(f"pre_{metric}")
                post_val = arm.get(f"post_{metric}")
                if not _is_finite_number(pre_val) or not _is_finite_number(post_val):
                    pair_issues.append(f"{arm_name} incomplete or non-finite {metric} measurement")

        try:
            t_iv = canonicalize_intervention(
                t_rec.get("intervention") or t_rec.get("intervention_type"),
                field="treatment.intervention",
            )
            if not t_iv.is_treatment or t_iv not in VALIDATED_EVIDENCE_CATEGORIES:
                pair_issues.append(f"treatment intervention {t_iv.value!r} is not a validated category")
        except InterventionValidationError as exc:
            t_iv = None
            pair_issues.append(str(exc))

        raw_c_iv = c_rec.get("intervention") or c_rec.get("intervention_type") or "no_action_control"
        try:
            c_iv = canonicalize_intervention(raw_c_iv, field="control.intervention")
            if not c_iv.is_control:
                pair_issues.append(f"control arm has non-control intervention {c_iv.value!r}")
        except InterventionValidationError as exc:
            pair_issues.append(str(exc))

        if _is_falsy_flag(t_rec.get("configuration_feasible")):
            pair_issues.append("treatment configuration_feasible is False")

        if pair_issues or t_iv is None:
            rejected_pairs.append((pair_id, "; ".join(pair_issues)))
        else:
            valid_pairs.append(pair_id)
            category_counts[t_iv.value] = category_counts.get(t_iv.value, 0) + 1

    if rejected_pairs:
        issues.extend(f"pair {pid} rejected: {reason}" for pid, reason in rejected_pairs)

    eff_min = max(1, int(min_pairs_per_category)) if min_pairs_per_category > 0 else 3
    category_eligibility: dict[str, dict[str, Any]] = {}
    for cat in REQUIRED_INTERVENTION_CATEGORIES:
        cnt = category_counts.get(cat, 0)
        cat_ok = cnt >= eff_min
        category_eligibility[cat] = {
            "valid_independent_pairs": cnt,
            "minimum_required": eff_min,
            "eligibility": "Pass" if cat_ok else "blocked",
        }
        if min_pairs_per_category > 0 and not cat_ok:
            issues.append(
                f"category {cat!r} has {cnt} valid independent pairs (< {eff_min} required)"
            )

    return PairValidationReport(
        total_records=len(records),
        valid_independent_pairs=len(valid_pairs),
        valid_pair_ids=tuple(valid_pairs),
        rejected_pair_ids=tuple(rejected_pairs),
        category_pair_counts=category_counts,
        category_eligibility=category_eligibility,
        hash_verification_passed=hash_ok,
        issues=tuple(issues),
    )


def inspect_intervention_datasets(
    root: str | Path = "data/interventions",
    *,
    min_independent_episodes: int = 3,
    min_episodes_per_category: int = 0,
    require_measured_records: bool = False,
) -> DatasetEligibility:
    """Inspect every intervention dataset manifest and validate measured pair records.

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
    pair_reports: dict[str, PairValidationReport] = {}

    if not root_path.exists():
        default_ineligible: tuple[tuple[str, str], ...] = ()
        if root_path == Path("data/interventions"):
            default_ineligible = tuple(
                (name, "exploratory pilot / historical dataset missing or training_eligible=False")
                for name in PRESERVED_DATASET_PREFIXES
            )
        return DatasetEligibility(
            status=TRAINING_BLOCKED_STATUS,
            ineligible_sources=default_ineligible,
            min_independent_episodes=min_independent_episodes,
            min_episodes_per_category=min_episodes_per_category,
            reasons=(f"intervention data root missing: {root_path}",),
        )

    for manifest in sorted(root_path.glob("*/processed/experiment_manifest.json")):
        name = manifest.parents[1].name
        processed_dir = manifest.parent
        inspected.append(str(manifest))
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            ineligible.append((name, f"unreadable manifest: {exc}"))
            continue

        is_eligible = data.get("training_eligible") is True
        evidence = str(data.get("evidence_status") or "")
        if evidence == "exploratory_pilot" or _is_synthetic_record(data):
            is_eligible = False

        hash_ok, hash_issues = verify_manifest_file_hashes(data, processed_dir)
        if not hash_ok:
            is_eligible = False
            reasons.extend(f"{name}: {msg}" for msg in hash_issues)

        records, load_err = _load_records_from_processed_dir(processed_dir)
        if load_err is not None:
            is_eligible = False
            reasons.append(f"{name}: {load_err}")

        if is_eligible and records is not None:
            report = validate_intervention_records_for_nnr(
                records,
                manifest_data=data,
                processed_dir=processed_dir,
                min_pairs_per_category=min_episodes_per_category,
            )
            pair_reports[name] = report
            if not report.hash_verification_passed or report.rejected_pair_ids or report.valid_independent_pairs == 0:
                is_eligible = False
                reason = "; ".join(report.issues) or "no valid independent pairs in measured records"
                ineligible.append((name, reason))
                reasons.extend(f"{name}: {issue}" for issue in report.issues)
            else:
                manifest_pair_count = int(data.get("paired_effects_count", report.valid_independent_pairs))
                if manifest_pair_count != report.valid_independent_pairs:
                    is_eligible = False
                    mismatch_msg = (
                        f"manifest paired_effects_count={manifest_pair_count} disagrees with "
                        f"validated independent pair count={report.valid_independent_pairs}"
                    )
                    ineligible.append((name, mismatch_msg))
                    reasons.append(f"{name}: {mismatch_msg}")
                else:
                    eligible.append(name)
                    episodes += report.valid_independent_pairs
                    for cat, cnt in report.category_pair_counts.items():
                        if cnt > 0:
                            category_counts[cat] = category_counts.get(cat, 0) + cnt
        elif is_eligible and records is None:
            if require_measured_records:
                is_eligible = False
                msg = "missing measured treatment/control outcome records file in processed/"
                ineligible.append((name, msg))
                reasons.append(f"{name}: {msg}")
            else:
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

    eff_cat_min = min_episodes_per_category if min_episodes_per_category > 0 else 3
    category_table: dict[str, dict[str, Any]] = {}
    for cat in REQUIRED_INTERVENTION_CATEGORIES:
        cnt = category_counts.get(cat, 0)
        category_table[cat] = {
            "valid_independent_pairs": cnt,
            "minimum_required": eff_cat_min,
            "eligibility": "Pass" if cnt >= eff_cat_min else "blocked",
        }

    if min_episodes_per_category > 0:
        if not category_counts:
            reasons.append(
                "missing per-category episode counts required for category coverage gate "
                f"(min_episodes_per_category={min_episodes_per_category})"
            )
        else:
            all_cats_to_check = set(category_counts.keys())
            if all(cat in REQUIRED_INTERVENTION_CATEGORIES for cat in all_cats_to_check):
                all_cats_to_check |= set(REQUIRED_INTERVENTION_CATEGORIES)
            under_covered = {
                cat: category_counts.get(cat, 0)
                for cat in sorted(all_cats_to_check)
                if category_counts.get(cat, 0) < min_episodes_per_category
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
        category_eligibility_table=category_table,
        min_independent_episodes=min_independent_episodes,
        min_episodes_per_category=min_episodes_per_category,
        reasons=tuple(reasons),
        inspected_paths=tuple(inspected),
        pair_validation_reports=pair_reports,
    )


def require_training_evidence(
    root: str | Path = "data/interventions",
    *,
    min_independent_episodes: int = 3,
    min_episodes_per_category: int = 0,
    require_measured_records: bool = False,
) -> DatasetEligibility:
    """Raise :class:`NNRTrainingBlocked` unless evidence is sufficient."""

    result = inspect_intervention_datasets(
        root,
        min_independent_episodes=min_independent_episodes,
        min_episodes_per_category=min_episodes_per_category,
        require_measured_records=require_measured_records,
    )
    if not result.training_allowed:
        raise NNRTrainingBlocked(
            f"{result.status}: " + "; ".join(result.reasons)
        )
    return result


def verify_nnr_pre_training_readiness(
    records: Sequence[Mapping[str, Any]],
    *,
    data_root: str | Path = "data/interventions",
    min_episodes_per_category: int = 3,
    group_column: str = "ranking_group_id",
    seed: int = 42,
) -> dict[str, Any]:
    """Verify feature extraction, measured labels, group splits, and dataset provenance before NNR training.

    Fails closed (`ready_for_training=False`) if any of the four pre-training stages fails.
    """
    from NNR.data_builder import build_measured_ranking_groups
    from NNR.splitting import group_aware_split

    issues: list[str] = []
    dataset_elig = inspect_intervention_datasets(
        data_root,
        min_episodes_per_category=min_episodes_per_category,
    )
    if not dataset_elig.training_allowed:
        issues.extend(dataset_elig.reasons)

    pair_report = validate_intervention_records_for_nnr(
        records,
        min_pairs_per_category=min_episodes_per_category,
    )
    if not pair_report.passed:
        issues.extend(pair_report.issues)

    feature_and_label_ok = False
    n_ranking_groups = 0
    split_ok = False
    split_issues: list[str] = []

    if records:
        try:
            measured_ds = build_measured_ranking_groups(
                records,
                group_column=group_column,
                allow_synthetic=False,
            )
            n_ranking_groups = measured_ds.n_groups
            if measured_ds.rejected_pairs:
                issues.extend(f"pair {pid}: {r}" for pid, r in measured_ds.rejected_pairs)
            if measured_ds.rejected_groups:
                issues.extend(f"group {gid}: {r}" for gid, r in measured_ds.rejected_groups)
            feature_and_label_ok = (
                measured_ds.n_groups >= 3
                and not measured_ds.rejected_pairs
                and not measured_ds.rejected_groups
            )
            if measured_ds.n_groups >= 3:
                split_rows = [
                    {
                        "ranking_group_id": g.group_id,
                        "scenario_family": g.scenario_family,
                        "pair_id": g.pair_ids[0] if g.pair_ids else g.group_id,
                    }
                    for g in measured_ds.group_metadata
                ]
                sm = group_aware_split(
                    split_rows,
                    group_column="ranking_group_id",
                    family_column="scenario_family",
                    pair_column="pair_id",
                    seed=seed,
                )
                split_ok = sm.passed
                split_issues = list(sm.issues)
                issues.extend(split_issues)
            else:
                issues.append(f"insufficient candidate-ranking groups ({measured_ds.n_groups} < 3)")
        except Exception as exc:  # noqa: BLE001
            issues.append(f"feature/label group construction failed: {exc}")

    ready = (
        dataset_elig.training_allowed
        and pair_report.passed
        and feature_and_label_ok
        and split_ok
        and not issues
    )
    return {
        "ready_for_training": ready,
        "dataset_provenance_eligible": dataset_elig.training_allowed,
        "pair_validation_passed": pair_report.passed,
        "feature_and_label_groups_valid": feature_and_label_ok,
        "group_split_valid": split_ok,
        "valid_independent_pairs": pair_report.valid_independent_pairs,
        "valid_ranking_groups": n_ranking_groups,
        "category_eligibility": pair_report.category_eligibility,
        "issues": issues,
    }

