"""Dataset loading (Lemma-RCA Cloud_Computing_Original & Parquet), cleaning, and episode splitting."""

from __future__ import annotations

import gzip
import hashlib
import json
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from chronous.schemas import (
    ACTIONS,
    FREQ,
    MIN_LEN,
    TARGETS,
    DatasetPurpose,
    InterventionEpisodeRecord,
)


def clean_and_resample(
    df: pd.DataFrame,
    *,
    targets: Sequence[str] = TARGETS,
    actions: Sequence[str] = ACTIONS,
    freq: str = FREQ,
    min_len: int = MIN_LEN,
) -> pd.DataFrame:
    """Clean, resample per item_id, interpolate short target gaps, and forward-fill actions."""
    required_cols = {"episode_id", "timestamp", "service", *targets, *actions}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for Chronos-2: {sorted(missing)}")

    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True, errors="coerce")
    work = work.dropna(subset=["timestamp"])
    work["item_id"] = work["episode_id"].astype(str) + "_" + work["service"].astype(str)
    has_purpose = "dataset_purpose" in work.columns

    cleaned_groups: list[pd.DataFrame] = []
    for item_id, group in work.groupby("item_id", sort=False):
        ep_id = str(group["episode_id"].iloc[0])
        svc = str(group["service"].iloc[0])
        purpose_val = str(group["dataset_purpose"].iloc[0]) if has_purpose else None
        g = group.sort_values("timestamp").set_index("timestamp")
        g = g[~g.index.duplicated(keep="last")].resample(freq).mean(numeric_only=True)
        for col in targets:
            g[col] = pd.to_numeric(g[col], errors="coerce").interpolate(limit=3)
        for col in actions:
            g[col] = pd.to_numeric(g[col], errors="coerce").ffill()
        g = g.reset_index()
        g["item_id"] = item_id
        g["episode_id"] = ep_id
        g["service"] = svc
        if purpose_val is not None:
            g["dataset_purpose"] = purpose_val
        cleaned_groups.append(g)

    if not cleaned_groups:
        cols = ["timestamp", "item_id", "episode_id", "service", *targets, *actions]
        if has_purpose:
            cols.append("dataset_purpose")
        return pd.DataFrame(columns=cols)

    out = pd.concat(cleaned_groups, ignore_index=True)
    out = out.dropna(subset=[*targets, *actions]).reset_index(drop=True)
    if out.empty:
        return out

    out = out.groupby("item_id").filter(lambda g: len(g) >= min_len).reset_index(drop=True)
    return out


def split_by_episode(
    df: pd.DataFrame,
    *,
    test_size: float = 0.3,
    seed: int = 42,
    held_out_service: str | None = None,
    group_col: str = "episode_id",
    fail_on_insufficient_groups: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    """Split strictly by group (episode_id or scenario_family) with disjointness guarantees."""
    if df.empty:
        raise ValueError("Cannot split an empty DataFrame.")
    if "episode_id" not in df.columns or df["episode_id"].isna().any():
        raise ValueError("Missing or null episode_id values detected; failing closed.")
    if (df["episode_id"].astype(str).str.strip() == "").any():
        raise ValueError("Blank episode_id values detected; failing closed.")
    if group_col not in df.columns or df[group_col].isna().any():
        raise ValueError(f"Missing or null group column '{group_col}'; failing closed.")

    gen_df: pd.DataFrame | None = None
    work = df
    if held_out_service and "service" in df.columns:
        gen_df = df[df["service"] == held_out_service].copy()
        work = df[df["service"] != held_out_service].copy()

    # Check if an episode_id spans multiple scenario families when grouping by scenario_family
    groups = sorted(work[group_col].astype(str).unique().tolist())
    if len(groups) < 3:
        if fail_on_insufficient_groups:
            raise ValueError(
                f"At least 3 independent '{group_col}' groups are required for disjoint "
                f"train/val/test splits, got {len(groups)}."
            )
        return work.copy(), work.iloc[0:0].copy(), work.iloc[0:0].copy(), gen_df

    train_grp, tmp_grp = train_test_split(groups, test_size=test_size, random_state=seed)
    if len(tmp_grp) < 2:
        # Move one group from train if needed so val and test are strictly disjoint
        if len(train_grp) < 2:
            raise ValueError("Insufficient groups to form disjoint train, validation, and test splits.")
        tmp_grp = list(tmp_grp) + [train_grp.pop()]
    val_grp, test_grp = train_test_split(tmp_grp, test_size=0.5, random_state=seed)

    train_df = work[work[group_col].astype(str).isin(train_grp)].reset_index(drop=True)
    val_df = work[work[group_col].astype(str).isin(val_grp)].reset_index(drop=True)
    test_df = work[work[group_col].astype(str).isin(test_grp)].reset_index(drop=True)

    audit = audit_group_split(train_df, val_df, test_df, group_col=group_col)
    if not audit["passed"]:
        raise ValueError(f"Group split audit failed: {audit['issues']}")
    return train_df, val_df, test_df, gen_df


def audit_group_split(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    group_col: str = "episode_id",
    check_scenario_family: bool = True,
) -> dict[str, Any]:
    """Audit train/val/test splits for episode/group disjointness and scenario-family leakage."""
    issues: list[str] = []
    splits = {"train": train_df, "val": val_df, "test": test_df}
    ep_sets: dict[str, set[str]] = {}
    grp_sets: dict[str, set[str]] = {}
    fam_sets: dict[str, set[str]] = {}

    for name, sdf in splits.items():
        if sdf.empty:
            issues.append(f"empty_split:{name}")
            ep_sets[name] = set()
            grp_sets[name] = set()
            fam_sets[name] = set()
            continue
        if "episode_id" not in sdf.columns or sdf["episode_id"].isna().any():
            issues.append(f"missing_episode_id_in:{name}")
            ep_sets[name] = set()
        else:
            ep_sets[name] = set(sdf["episode_id"].astype(str).unique())

        if group_col in sdf.columns and not sdf[group_col].isna().any():
            grp_sets[name] = set(sdf[group_col].astype(str).unique())
        else:
            issues.append(f"missing_group_col_{group_col}_in:{name}")
            grp_sets[name] = set()

        if "scenario_family" in sdf.columns:
            fam_sets[name] = set(sdf["scenario_family"].dropna().astype(str).unique())
        else:
            fam_sets[name] = set()

    ep_overlaps = {
        "train_val": sorted(ep_sets["train"] & ep_sets["val"]),
        "train_test": sorted(ep_sets["train"] & ep_sets["test"]),
        "val_test": sorted(ep_sets["val"] & ep_sets["test"]),
    }
    for k, ov in ep_overlaps.items():
        if ov:
            issues.append(f"episode_overlap_{k}:{ov}")

    grp_overlaps = {
        "train_val": sorted(grp_sets["train"] & grp_sets["val"]),
        "train_test": sorted(grp_sets["train"] & grp_sets["test"]),
        "val_test": sorted(grp_sets["val"] & grp_sets["test"]),
    }
    for k, ov in grp_overlaps.items():
        if ov:
            issues.append(f"group_overlap_{k}:{ov}")

    fam_overlaps = {
        "train_val": sorted(fam_sets["train"] & fam_sets["val"]),
        "train_test": sorted(fam_sets["train"] & fam_sets["test"]),
        "val_test": sorted(fam_sets["val"] & fam_sets["test"]),
    }
    if check_scenario_family and any(fam_overlaps.values()):
        for k, ov in fam_overlaps.items():
            if ov:
                issues.append(f"scenario_family_overlap_{k}:{ov}")

    return {
        "passed": len(issues) == 0,
        "issues": issues,
        "group_col": group_col,
        "unique_incidents_per_split": {k: len(v) for k, v in ep_sets.items()},
        "row_counts_per_split": {k: int(len(v)) for k, v in splits.items()},
        "episode_overlaps": ep_overlaps,
        "group_overlaps": grp_overlaps,
        "scenario_family_overlaps": fam_overlaps if any(fam_sets.values()) else None,
        "split_episodes": {k: sorted(v) for k, v in ep_sets.items()},
    }


def persist_split_manifest(
    output_path: str | Path,
    *,
    audit: dict[str, Any],
    dataset_hash: str,
    seed: int,
    window_counts_per_split: dict[str, int] | None = None,
) -> Path:
    """Persist deterministic split assignments and audit evidence to JSON."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset_hash": dataset_hash,
        "seed": int(seed),
        "group_col": audit["group_col"],
        "passed": bool(audit["passed"]),
        "issues": list(audit["issues"]),
        "unique_incidents_per_split": audit["unique_incidents_per_split"],
        "row_counts_per_split": audit["row_counts_per_split"],
        "window_counts_per_split": window_counts_per_split or {},
        "episode_overlaps": audit["episode_overlaps"],
        "scenario_family_overlaps": audit["scenario_family_overlaps"],
        "split_episodes": audit["split_episodes"],
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


def compute_training_normalization_stats(
    train_df: pd.DataFrame,
    *,
    targets: Sequence[str] = TARGETS,
) -> dict[str, dict[str, float | bool]]:
    """Compute per-target normalization statistics EXCLUSIVELY from the training split."""
    if train_df.empty:
        raise ValueError("Cannot compute training normalization stats from an empty training DataFrame.")
    stats: dict[str, dict[str, float | bool]] = {}
    for t in targets:
        if t not in train_df.columns:
            continue
        vals = pd.to_numeric(train_df[t], errors="coerce").dropna().to_numpy(dtype=float)
        if len(vals) == 0:
            stats[t] = {"mean": 0.0, "std": 0.0, "median": 0.0, "iqr": 0.0, "constant_or_near_constant": True, "n": 0}
            continue
        std_v = float(np.std(vals, ddof=1)) if len(vals) >= 2 else 0.0
        q75, q25 = np.percentile(vals, [75, 25])
        iqr_v = float(q75 - q25)
        stats[t] = {
            "mean": round(float(np.mean(vals)), 6),
            "std": round(std_v, 6),
            "median": round(float(np.median(vals)), 6),
            "iqr": round(iqr_v, 6),
            "constant_or_near_constant": bool(std_v <= 1e-9 or iqr_v <= 1e-9),
            "n": int(len(vals)),
        }
    return stats


def validate_action_boundary_change(
    df: pd.DataFrame,
    *,
    actions: Sequence[str] = ("replicas", "cpu_limit", "mem_limit"),
) -> dict[str, Any]:
    """Verify real action changes exist across episodes rather than constant placeholder covariates.

    Never fabricates artificial action changes; returns passed=False if covariates are flat.
    """
    if df.empty:
        return {"passed": False, "reason": "empty_dataframe", "changing_actions": [], "change_count": 0}

    present_actions = [a for a in actions if a in df.columns]
    if not present_actions:
        return {"passed": False, "reason": "no_action_columns_present", "changing_actions": [], "change_count": 0}

    changing_actions: list[str] = []
    total_changes = 0
    group_key = "item_id" if "item_id" in df.columns else ("episode_id" if "episode_id" in df.columns else None)

    for col in present_actions:
        col_changes = 0
        if group_key is not None:
            for _, g in df.groupby(group_key, sort=False):
                vals = pd.to_numeric(g[col], errors="coerce").dropna().to_numpy(dtype=float)
                if len(vals) >= 2:
                    col_changes += int(np.sum(np.abs(np.diff(vals)) > 1e-6))
        else:
            vals = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy(dtype=float)
            if len(vals) >= 2:
                col_changes += int(np.sum(np.abs(np.diff(vals)) > 1e-6))
        if col_changes > 0:
            changing_actions.append(col)
            total_changes += col_changes

    return {
        "passed": len(changing_actions) > 0,
        "reason": "real_action_changes_detected" if changing_actions else "constant_action_covariates_no_real_interventions",
        "changing_actions": sorted(changing_actions),
        "change_count": int(total_changes),
    }


def build_validated_intervention_dataset(
    records: Sequence[InterventionEpisodeRecord | dict[str, Any]],
    *,
    targets: Sequence[str] = TARGETS,
    actions: Sequence[str] = ACTIONS,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate paired treatment/control intervention records and build a clean DataFrame.

    Rejects records where treatment_action == control_action (no real intervention change)
    or where telemetry arrays are empty or non-finite. Never fabricates missing action changes.
    """
    validated_rows: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []
    accepted_episodes: list[str] = []

    for idx, raw in enumerate(records):
        try:
            rec = raw if isinstance(raw, InterventionEpisodeRecord) else InterventionEpisodeRecord.model_validate(raw)
        except Exception as exc:
            rejected.append({"index": str(idx), "reason": f"schema_validation_failed:{exc}"})
            continue

        # Verify a genuine action change exists at the intervention boundary
        action_keys = sorted(set(rec.treatment_action.keys()) | set(rec.control_action.keys()))
        action_differs = any(
            abs(float(rec.treatment_action.get(k, 0.0)) - float(rec.control_action.get(k, 0.0))) > 1e-6
            for k in action_keys
        )
        if not action_differs:
            rejected.append({"episode_id": rec.episode_id, "reason": "no_action_change_at_boundary"})
            continue

        pre_len = min((len(rec.pre_intervention_telemetry.get(t, [])) for t in targets if t in rec.pre_intervention_telemetry), default=0)
        post_len = min((len(rec.post_intervention_telemetry.get(t, [])) for t in targets if t in rec.post_intervention_telemetry), default=0)
        if pre_len == 0 or post_len == 0:
            rejected.append({"episode_id": rec.episode_id, "reason": "empty_pre_or_post_telemetry"})
            continue

        base_ts = pd.to_datetime(rec.timestamp, utc=True, errors="coerce")
        if pd.isna(base_ts):
            rejected.append({"episode_id": rec.episode_id, "reason": "invalid_timestamp"})
            continue

        step_delta = pd.to_timedelta(rec.sampling_interval, unit="s")
        # Build pre-intervention rows (control_action) and post-intervention rows (treatment_action)
        ep_rows: list[dict[str, Any]] = []
        valid_ep = True
        for phase, length, telemetry, act_map, offset in (
            ("pre", pre_len, rec.pre_intervention_telemetry, rec.control_action, -pre_len),
            ("post", post_len, rec.post_intervention_telemetry, rec.treatment_action, 0),
        ):
            for step in range(length):
                row: dict[str, Any] = {
                    "episode_id": rec.episode_id,
                    "pair_id": rec.pair_id,
                    "scenario_id": rec.scenario_id,
                    "scenario_family": rec.scenario_id,
                    "service": rec.service_id,
                    "timestamp": base_ts + step_delta * (offset + step),
                    "phase": phase,
                    "dataset_purpose": DatasetPurpose.VALIDATED_INTERVENTION.value,
                }
                for t in targets:
                    if t not in telemetry:
                        valid_ep = False
                        break
                    val = float(telemetry[t][step])
                    if not np.isfinite(val):
                        valid_ep = False
                        break
                    row[t] = val
                if not valid_ep:
                    break
                for a in actions:
                    row[a] = float(act_map.get(a, 0.0))
                ep_rows.append(row)
            if not valid_ep:
                break

        if not valid_ep:
            rejected.append({"episode_id": rec.episode_id, "reason": "missing_or_non_finite_target_values"})
            continue

        validated_rows.extend(ep_rows)
        accepted_episodes.append(rec.episode_id)

    df_out = pd.DataFrame(validated_rows)
    boundary_check = validate_action_boundary_change(df_out, actions=actions) if not df_out.empty else {
        "passed": False,
        "reason": "no_valid_intervention_episodes",
        "changing_actions": [],
        "change_count": 0,
    }
    report = {
        "dataset_purpose": DatasetPurpose.VALIDATED_INTERVENTION.value,
        "accepted_episodes": accepted_episodes,
        "accepted_count": len(accepted_episodes),
        "rejected_count": len(rejected),
        "rejected": rejected,
        "boundary_change_check": boundary_check,
        "training_eligible": bool(len(accepted_episodes) >= 3 and boundary_check["passed"]),
    }
    return df_out, report


def validate_chronos_dataset_provenance(
    source: str | Path,
    *,
    dataset_kind: str = DatasetPurpose.OBSERVATIONAL.value,
    for_training: bool = True,
    for_intervention_learning: bool = False,
) -> tuple[bool, str, dict[str, Any]]:
    """Verify dataset provenance, separate observational vs intervention roles, and block exploratory pilots."""
    valid_kinds = {
        DatasetPurpose.OBSERVATIONAL.value,
        DatasetPurpose.FAULT_TELEMETRY.value,
        DatasetPurpose.VALIDATED_INTERVENTION.value,
        "measured_intervention_outcome",
    }
    if dataset_kind not in valid_kinds:
        return False, f"invalid_dataset_kind:{dataset_kind}", {}

    if for_intervention_learning and dataset_kind in {
        DatasetPurpose.OBSERVATIONAL.value,
        DatasetPurpose.FAULT_TELEMETRY.value,
    }:
        return (
            False,
            f"intervention_learning_rejected:dataset_kind_{dataset_kind}_cannot_learn_treatment_effects",
            {"dataset_kind": dataset_kind},
        )

    path = Path(source)
    # Check if this is a Stage 9C dataset directory with experiment_manifest.json
    manifest_path = path / "processed" / "experiment_manifest.json"
    if manifest_path.exists():
        from validation.stage9c_runner import validate_dataset_for_training

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if for_training:
            ok, reason = validate_dataset_for_training(path)
            if not ok:
                return False, reason, {"dataset_kind": "measured_intervention_outcome", "manifest": manifest}
        return True, "provenance_verified", {"dataset_kind": "measured_intervention_outcome", "manifest": manifest}

    if "stage9c_pilot" in path.as_posix().lower() and for_training:
        return False, "training_rejected:stage9c_exploratory_pilot_requires_explicit_validation", {}

    if not path.exists():
        return False, f"missing_dataset_source:{path.as_posix()}", {}

    return True, "provenance_verified", {"dataset_kind": dataset_kind, "source": str(path.as_posix())}


def compute_file_sha256(path: str | Path) -> str:
    """Compute full SHA-256 hex digest over file contents."""
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_cell(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, (pd.Timestamp,)):
        ts = val.tz_convert("UTC") if val.tzinfo is not None else val.tz_localize("UTC")
        return ts.isoformat()
    if isinstance(val, (float, np.floating)):
        if not np.isfinite(val):
            return "NaN"
        return f"{float(val):.10g}"
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if pd.isna(val):
        return None
    return str(val)


def compute_dataset_hash(df: pd.DataFrame) -> str:
    """Compute a deterministic full-content SHA-256 hash over sorted, cleaned records.

    Hashes column names and every cell value in canonical sorted row order so any
    single value mutation, reorder, or row insertion changes the digest.
    """
    cols = sorted(str(c) for c in df.columns)
    h = hashlib.sha256()
    h.update(json.dumps({"columns": cols, "row_count": int(len(df))}, sort_keys=True).encode("utf-8"))
    h.update(b"\n")
    if df.empty:
        return h.hexdigest()

    # Build canonical string representations per row and sort lexicographically for order invariance
    canonical_rows: list[str] = []
    ordered_df = df[cols]
    for row in ordered_df.itertuples(index=False, name=None):
        encoded = json.dumps([_canonical_cell(v) for v in row], separators=(",", ":"))
        canonical_rows.append(encoded)
    canonical_rows.sort()
    for row_str in canonical_rows:
        h.update(row_str.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def compute_provenance_hashes(
    *,
    cleaned_df: pd.DataFrame,
    source_files: Sequence[str | Path] = (),
    split_manifest: dict[str, Any] | str | Path | None = None,
    training_config: dict[str, Any] | None = None,
    checkpoint_path: str | Path | None = None,
) -> dict[str, Any]:
    """Compute complete content-addressable provenance hashes for reproducible artifacts."""
    src_hashes: dict[str, str] = {}
    for sf in sorted(Path(p) for p in source_files):
        if sf.exists() and sf.is_file():
            src_hashes[sf.as_posix()] = compute_file_sha256(sf)

    cleaned_hash = compute_dataset_hash(cleaned_df)

    if split_manifest is None:
        split_hash = None
    elif isinstance(split_manifest, (str, Path)):
        sp = Path(split_manifest)
        split_hash = compute_file_sha256(sp) if sp.exists() else None
    else:
        split_hash = hashlib.sha256(
            json.dumps(split_manifest, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()

    config_hash = (
        hashlib.sha256(json.dumps(training_config, sort_keys=True, default=str).encode("utf-8")).hexdigest()
        if training_config is not None
        else None
    )

    ckpt_hash: str | None = None
    if checkpoint_path is not None:
        cp = Path(checkpoint_path)
        if cp.is_file():
            ckpt_hash = compute_file_sha256(cp)
        elif cp.is_dir():
            h = hashlib.sha256()
            for child in sorted(p for p in cp.rglob("*") if p.is_file() and p.name != "model_metadata.json"):
                h.update(child.relative_to(cp).as_posix().encode("utf-8"))
                h.update(b":")
                h.update(compute_file_sha256(child).encode("utf-8"))
                h.update(b"\n")
            ckpt_hash = h.hexdigest()

    return {
        "source_file_hashes": src_hashes,
        "cleaned_dataset_hash": cleaned_hash,
        "split_manifest_hash": split_hash,
        "training_config_hash": config_hash,
        "checkpoint_hash": ckpt_hash,
    }


def _extract_metric_records_from_json(
    payload: object,
    *,
    episode_id: str,
    fault_active: float,
) -> list[dict[str, object]]:
    """Best-effort adapter mapping Lemma-RCA Cloud_Computing_Original JSON metrics to canonical observational schema."""
    rows: list[dict[str, object]] = []
    if isinstance(payload, dict):
        for key, val in payload.items():
            if isinstance(val, list):
                for idx, item in enumerate(val):
                    if isinstance(item, dict):
                        ts = item.get("timestamp") or item.get("time") or (1700000000 + idx * 5)
                        lat_p50 = float(item.get("latency_p50", item.get("latency", 0.0)))
                        lat_p90 = float(item.get("latency_p90", lat_p50))
                        rows.append(
                            {
                                "episode_id": episode_id,
                                "timestamp": ts,
                                "service": str(item.get("service", key)),
                                "dataset_purpose": DatasetPurpose.OBSERVATIONAL.value,
                                "cpu": float(item.get("cpu", item.get("cpu_usage", 0.0))),
                                "mem": float(item.get("mem", item.get("memory_usage", 0.0))),
                                "latency_p50": lat_p50,
                                "latency_p90": lat_p90,
                                "error_rate": float(item.get("error_rate", item.get("errors", 0.0))),
                                "rps": float(item.get("rps", item.get("load", 0.0))),
                                "replicas": float(item.get("replicas", 1.0)),
                                "cpu_limit": float(item.get("cpu_limit", 1.0)),
                                "mem_limit": float(item.get("mem_limit", 512.0)),
                                "fault_active": float(item.get("fault_active", fault_active)),
                            }
                        )
    elif isinstance(payload, list):
        for idx, item in enumerate(payload):
            if isinstance(item, dict):
                ts = item.get("timestamp") or item.get("time") or (1700000000 + idx * 5)
                lat_p50 = float(item.get("latency_p50", item.get("latency", 0.0)))
                lat_p90 = float(item.get("latency_p90", lat_p50))
                rows.append(
                    {
                        "episode_id": episode_id,
                        "timestamp": ts,
                        "service": str(item.get("service", "cloud-node")),
                        "dataset_purpose": DatasetPurpose.OBSERVATIONAL.value,
                        "cpu": float(item.get("cpu", item.get("cpu_usage", 0.0))),
                        "mem": float(item.get("mem", item.get("memory_usage", 0.0))),
                        "latency_p50": lat_p50,
                        "latency_p90": lat_p90,
                        "error_rate": float(item.get("error_rate", item.get("errors", 0.0))),
                        "rps": float(item.get("rps", item.get("load", 0.0))),
                        "replicas": float(item.get("replicas", 1.0)),
                        "cpu_limit": float(item.get("cpu_limit", 1.0)),
                        "mem_limit": float(item.get("mem_limit", 512.0)),
                        "fault_active": float(item.get("fault_active", fault_active)),
                    }
                )
    return rows


def _parse_cloudwatch_gz_members(
    zf: zipfile.ZipFile,
    *,
    episode_id: str,
    max_gz_files: int = 30,
) -> list[dict[str, object]]:
    """Parse /Metrics/pod/**/*.gz JSON-lines from Lemma-RCA Cloud_Computing_Original (observational only)."""
    gz_files = [
        n for n in zf.namelist() if "/Metrics/pod/" in n and n.endswith(".gz")
    ][:max_gz_files]

    buckets: dict[tuple[str, str], dict[str, float]] = defaultdict(
        lambda: {
            "cpu": 0.0,
            "mem": 0.0,
            "latency_p50": 0.0,
            "latency_p90": 0.0,
            "error_rate": 0.0,
            "rps": 0.0,
            "replicas": 1.0,
            "cpu_limit": 1.0,
            "mem_limit": 512.0,
            "fault_active": 1.0,
        }
    )

    for member in gz_files:
        try:
            with zf.open(member) as raw:
                text = gzip.decompress(raw.read()).decode("utf-8", errors="replace")
        except Exception:
            continue

        for line in text.splitlines():
            line = line.strip()
            if not line or " " not in line:
                continue
            ts_str, js_str = line.split(" ", 1)
            try:
                obj = json.loads(js_str)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue

            pod = str(obj.get("PodName") or obj.get("Service") or "cloud-pod")
            service = pod.split("-")[0] if "-" in pod else pod
            ts_bucket = ts_str[:16] + ":00Z"
            b = buckets[(service, ts_bucket)]

            for k, v in obj.items():
                if not isinstance(v, (int, float)):
                    continue
                kl = k.lower()
                if "cpu" in kl:
                    b["cpu"] = float(v)
                elif "memory_working_set" in kl or ("mem" in kl and "fail" not in kl):
                    b["mem"] = float(v)
                elif "fail" in kl or "error" in kl:
                    b["error_rate"] += float(v)
                elif "network_rx" in kl or "receive" in kl or "rps" in kl:
                    b["rps"] = float(v)
                elif "latency_p90" in kl or "p90" in kl:
                    b["latency_p90"] = float(v)
                elif "latency_p50" in kl or "p50" in kl:
                    b["latency_p50"] = float(v)
                elif "latency" in kl or "duration" in kl:
                    b["latency_p50"] = float(v)
                    if b["latency_p90"] == 0.0:
                        b["latency_p90"] = float(v)

    return [
        {
            "episode_id": episode_id,
            "timestamp": ts_bucket,
            "service": service,
            "dataset_purpose": DatasetPurpose.OBSERVATIONAL.value,
            **vals,
        }
        for (service, ts_bucket), vals in buckets.items()
    ]


def load_cloud_computing_dataset(
    data_dir: str | Path = "data/Cloud_Computing_Original",
    *,
    max_archives: int | None = None,
) -> pd.DataFrame:
    """Load Lemma-RCA-NEC/Cloud_Computing_Original zip/gz/parquet files (observational forecasting only)."""
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    all_rows: list[dict[str, object]] = []
    zip_files = sorted(root.glob("*.zip"))
    if max_archives is not None:
        zip_files = zip_files[:max_archives]

    for zpath in zip_files:
        episode_id = zpath.stem
        with zipfile.ZipFile(zpath, "r") as zf:
            all_rows.extend(_parse_cloudwatch_gz_members(zf, episode_id=episode_id))

    for pq_path in sorted(root.rglob("*.parquet")):
        df_pq = pd.read_parquet(pq_path)
        if not df_pq.empty:
            if "dataset_purpose" not in df_pq.columns:
                df_pq = df_pq.assign(dataset_purpose=DatasetPurpose.OBSERVATIONAL.value)
            all_rows.extend(df_pq.to_dict(orient="records"))

    return pd.DataFrame(all_rows)


def load_rcaeval_dataset(
    data_dir: str | Path = "data/RCAEval",
    *,
    max_incidents: int = 30,
) -> pd.DataFrame:
    """Load multi-episode RCAEval metrics.parquet files (fault telemetry only, not intervention learning)."""
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"RCAEval directory not found: {root}")

    candidates = sorted(root.glob("*/metrics.parquet"))
    if not candidates:
        return pd.DataFrame()

    by_fault: dict[str, list[Path]] = defaultdict(list)
    for pq in candidates:
        parts = pq.parent.name.split("_")
        fault = parts[-2] if len(parts) >= 4 else "unknown"
        by_fault[fault].append(pq)

    selected: list[Path] = []
    fault_keys = sorted(by_fault.keys())
    idx = 0
    while len(selected) < max_incidents and any(by_fault.values()):
        fk = fault_keys[idx % len(fault_keys)]
        if by_fault[fk]:
            selected.append(by_fault[fk].pop(0))
        idx += 1

    frames: list[pd.DataFrame] = []
    for pq_path in selected:
        ep_dir = pq_path.parent
        ep_id = ep_dir.name
        inject_file = ep_dir / "inject_time.txt"
        inject_ts = None
        if inject_file.exists():
            try:
                inject_ts = int(inject_file.read_text(encoding="utf-8").strip())
            except ValueError:
                inject_ts = None

        df_raw = pd.read_parquet(pq_path)
        if df_raw.empty or "time" not in df_raw.columns:
            continue

        services = sorted(
            {
                col.rsplit("_", 1)[0]
                for col in df_raw.columns
                if col.endswith("_cpu") or col.endswith("_latency") or col.endswith("_latency-50")
            }
        )
        kept = 0
        for svc in services:
            cpu_col = f"{svc}_cpu"
            mem_col = f"{svc}_mem"
            lat50_col = f"{svc}_latency-50" if f"{svc}_latency-50" in df_raw.columns else f"{svc}_latency"
            lat90_col = f"{svc}_latency-90" if f"{svc}_latency-90" in df_raw.columns else lat50_col
            load_col = f"{svc}_load"
            err_col = f"{svc}_error" if f"{svc}_error" in df_raw.columns else "frontend_error"

            if lat50_col not in df_raw.columns or cpu_col not in df_raw.columns:
                continue
            lat50_series = pd.to_numeric(df_raw[lat50_col], errors="coerce").fillna(0.0)
            lat90_series = pd.to_numeric(df_raw[lat90_col], errors="coerce").fillna(0.0)
            cpu_series = pd.to_numeric(df_raw[cpu_col], errors="coerce").fillna(0.0)
            if float(lat50_series.std()) <= 1e-9 or float(cpu_series.std()) <= 1e-9:
                continue

            mem_vals = (
                pd.to_numeric(df_raw[mem_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
                if mem_col in df_raw.columns
                else np.zeros(len(df_raw), dtype=float)
            )
            if mem_vals.max() > 1e5:
                mem_vals = mem_vals / (1024.0 * 1024.0)  # bytes -> MB
            lat50_vals = lat50_series.to_numpy(dtype=float)
            lat90_vals = lat90_series.to_numpy(dtype=float)
            if lat50_vals.max() < 20.0:
                lat50_vals = lat50_vals * 1000.0  # seconds -> ms
            if lat90_vals.max() < 20.0:
                lat90_vals = lat90_vals * 1000.0  # seconds -> ms

            ts_series = pd.to_datetime(df_raw["time"], unit="s", utc=True)
            fault_vec = (
                (df_raw["time"] >= inject_ts).astype(float)
                if inject_ts is not None
                else np.zeros(len(df_raw), dtype=float)
            )
            ep_df = pd.DataFrame(
                {
                    "episode_id": ep_id,
                    "timestamp": ts_series,
                    "service": svc,
                    "dataset_purpose": DatasetPurpose.FAULT_TELEMETRY.value,
                    "cpu": cpu_series.to_numpy(dtype=float),
                    "mem": mem_vals,
                    "latency_p50": lat50_vals,
                    "latency_p90": lat90_vals,
                    "error_rate": pd.to_numeric(df_raw[err_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
                    if err_col in df_raw.columns
                    else np.zeros(len(df_raw), dtype=float),
                    "rps": pd.to_numeric(df_raw[load_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
                    if load_col in df_raw.columns
                    else np.zeros(len(df_raw), dtype=float),
                    "replicas": np.ones(len(df_raw), dtype=float),
                    "cpu_limit": np.ones(len(df_raw), dtype=float),
                    "mem_limit": np.full(len(df_raw), 512.0, dtype=float),
                    "fault_active": fault_vec,
                }
            )
            frames.append(ep_df)
            kept += 1
            if kept >= 4:
                break

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
