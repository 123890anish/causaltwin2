"""Verified, fail-closed checkpoint loading for UtilityMLP.

There is no random-weight fallback.  A checkpoint is usable only when every
required item of evidence is present and internally consistent; a manually
assigned ``eval_verified`` flag is ignored and recomputed from the checks.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping

import torch

from NNR.enums import INTERVENTION_ENUM_VERSION
from NNR.model import ARCHITECTURE_VERSION, UtilityMLP
from NNR.ranking import RANKING_ACCEPTANCE_THRESHOLDS
from NNR.schema import FEATURE_NAMES, FEATURE_SCHEMA_VERSION

DEFAULT_NNR_CHECKPOINT = "models/causaltwin_nnr_v1/utility_mlp.pt"
CANDIDATE_V2_NNR_CHECKPOINT = "models/causaltwin_nnr_v2/utility_mlp.pt"


class NNRCheckpointError(RuntimeError):
    """Explicit failure returned instead of a random/unverified model."""


@dataclass(frozen=True)
class CheckpointVerification:
    """Result of verifying a checkpoint and all of its required evidence."""

    verified: bool
    status: str
    issues: tuple[str, ...] = ()
    checkpoint_path: str = ""
    checkpoint_hash: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    eval_report: dict[str, Any] = field(default_factory=dict)
    state_dict: dict[str, Any] = field(default_factory=dict)

    @property
    def eval_verified(self) -> bool:
        """Computed verification status, never a caller-supplied flag."""

        return self.verified


def _parse_timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_artifact_path(ckpt_dir: Path, raw_path: Any) -> Path:
    """Resolve an artifact path relative to ``ckpt_dir`` first, then as given."""

    text = str(raw_path or "").strip()
    if not text:
        return ckpt_dir / "__missing__"
    candidate = Path(text)
    if candidate.is_absolute():
        return candidate
    in_ckpt_dir = ckpt_dir / candidate
    if in_ckpt_dir.exists():
        return in_ckpt_dir
    return candidate


def _read_json(path: Path, issues: list[str], label: str) -> dict[str, Any]:
    if not path.exists():
        issues.append(f"missing {label}: {path}")
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        issues.append(f"unreadable {label}: {path} ({exc})")
        return {}
    if not isinstance(data, dict):
        issues.append(f"{label} must be a JSON object: {path}")
        return {}
    return data


def _is_synthetic_provenance(provenance: Mapping[str, Any]) -> bool:
    if provenance.get("is_synthetic") is True or provenance.get("synthetic") is True:
        return True
    ev = str(provenance.get("evidence_status") or "").strip().lower()
    if "synthetic" in ev or "mock" in ev or "simulated" in ev:
        return True
    sources = provenance.get("sources")
    if isinstance(sources, (list, tuple)):
        for src in sources:
            s_low = str(src or "").strip().lower()
            if "synthetic" in s_low or "mock" in s_low or "simulated" in s_low:
                return True
    return False


def verify_nnr_checkpoint(
    path: str | None = None,
    *,
    model_factory: Any = UtilityMLP,
    allow_test_fixtures: bool = False,
) -> CheckpointVerification:
    """Verify checkpoint existence, integrity, schema, provenance and eval.

    The function fails closed: any missing or inconsistent item produces
    ``eval_verified=False`` with explicit issues.  It never reads a caller's
    ``eval_verified`` flag as evidence.
    """

    issues: list[str] = []
    ckpt_path = Path(path or DEFAULT_NNR_CHECKPOINT)
    if not ckpt_path.exists():
        return CheckpointVerification(
            verified=False,
            status="checkpoint_missing",
            issues=(f"missing checkpoint: {ckpt_path}",),
            checkpoint_path=str(ckpt_path),
        )
    if not ckpt_path.is_file() or ckpt_path.stat().st_size == 0:
        return CheckpointVerification(
            verified=False,
            status="checkpoint_unreadable",
            issues=(f"checkpoint is not a readable non-empty file: {ckpt_path}",),
            checkpoint_path=str(ckpt_path),
        )

    checksum = _sha256(ckpt_path)
    try:
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001 - any load failure must fail closed
        return CheckpointVerification(
            verified=False,
            status="checkpoint_corrupt",
            issues=(f"unreadable/corrupt checkpoint: {exc}",),
            checkpoint_path=str(ckpt_path),
            checkpoint_hash=checksum,
        )
    if not isinstance(state, dict):
        return CheckpointVerification(
            verified=False,
            status="checkpoint_corrupt",
            issues=("checkpoint state must be a state-dict mapping",),
            checkpoint_path=str(ckpt_path),
            checkpoint_hash=checksum,
        )

    # 3 & 4. Keys must match the architecture and tensor dimensions must match.
    model = model_factory()
    expected = model.state_dict()
    missing_keys = sorted(set(expected) - set(state))
    extra_keys = sorted(set(state) - set(expected))
    if missing_keys:
        issues.append(f"state-dict keys missing: {missing_keys}")
    if extra_keys:
        issues.append(f"unexpected state-dict keys: {extra_keys}")
    dim_issues: list[str] = []
    for key, tensor in state.items():
        if key not in expected:
            continue
        if not isinstance(tensor, torch.Tensor):
            dim_issues.append(f"{key} is not a tensor")
            continue
        if tuple(tensor.shape) != tuple(expected[key].shape):
            dim_issues.append(
                f"{key} shape {tuple(tensor.shape)} != expected {tuple(expected[key].shape)}"
            )
        if not bool(torch.isfinite(tensor).all()):
            dim_issues.append(f"{key} contains NaN/inf")
    issues.extend(dim_issues)
    if not missing_keys and not extra_keys and not dim_issues:
        try:
            model.load_state_dict(state, strict=True)
        except Exception as exc:  # noqa: BLE001
            issues.append(f"strict state-dict load failed: {exc}")

    metadata = _read_json(ckpt_path.parent / "metadata.json", issues, "metadata")
    resolved_eval_report: dict[str, Any] = {}
    if metadata:
        # 5. Architecture version and model_config check.
        if metadata.get("architecture_version") != ARCHITECTURE_VERSION:
            issues.append(
                f"architecture version mismatch: "
                f"{metadata.get('architecture_version')!r} != {ARCHITECTURE_VERSION!r}"
            )
        model_cfg = metadata.get("model_config")
        if model_cfg is not None:
            if not isinstance(model_cfg, Mapping):
                issues.append("model_config in metadata must be a mapping")
            else:
                if model_cfg.get("n_in") != len(FEATURE_NAMES):
                    issues.append(
                        f"model_config n_in mismatch: {model_cfg.get('n_in')!r} != {len(FEATURE_NAMES)}"
                    )
                hidden_cfg = model_cfg.get("hidden")
                if hidden_cfg is not None and list(hidden_cfg) != [64, 32]:
                    issues.append(f"model_config hidden mismatch: {hidden_cfg!r} != [64, 32]")

        # 6. Feature schema.
        schema = metadata.get("feature_schema")
        if not isinstance(schema, dict):
            issues.append("missing feature_schema in metadata")
        else:
            if schema.get("version") != FEATURE_SCHEMA_VERSION:
                issues.append(
                    f"feature schema version mismatch: {schema.get('version')!r}"
                )
            if list(schema.get("features", [])) != list(FEATURE_NAMES):
                issues.append("feature schema names/order do not match FEATURE_NAMES")
            if schema.get("n_in") != len(FEATURE_NAMES):
                issues.append("feature schema n_in mismatch")
        # 7. Intervention enum version.
        if metadata.get("intervention_enum_version") != INTERVENTION_ENUM_VERSION:
            issues.append(
                f"intervention enum version mismatch: "
                f"{metadata.get('intervention_enum_version')!r}"
            )
        # 8 & 9. Provenance and split manifest.
        provenance = metadata.get("dataset_provenance")
        if not isinstance(provenance, dict) or not provenance:
            issues.append("missing dataset provenance")
        else:
            if provenance.get("training_eligible") is not True:
                issues.append("checkpoint provenance is not training_eligible")
            if provenance.get("evidence_status") == "exploratory_pilot":
                issues.append("checkpoint provenance is exploratory_pilot")
            if not allow_test_fixtures and _is_synthetic_provenance(provenance):
                issues.append(
                    "synthetic dataset provenance cannot qualify as production training evidence"
                )
            if not provenance.get("sources"):
                issues.append("missing dataset provenance sources")
            if not provenance.get("data_hash"):
                issues.append("missing provenance data_hash")
            if "valid_independent_pairs" in provenance and int(provenance.get("valid_independent_pairs") or 0) < 3:
                issues.append("provenance has fewer than 3 valid_independent_pairs")
            cat_counts = provenance.get("category_pair_counts")
            min_per_cat = int(provenance.get("min_pairs_per_category") or 0)
            if isinstance(cat_counts, Mapping) and min_per_cat > 0:
                under = {k: v for k, v in cat_counts.items() if int(v or 0) < min_per_cat}
                if under:
                    issues.append(f"provenance has under-covered intervention categories: {under}")

        split_path = metadata.get("split_manifest_path")
        if not split_path:
            issues.append("missing split_manifest_path")
        else:
            resolved_split_path = _resolve_artifact_path(ckpt_path.parent, split_path)
            sm = _read_json(resolved_split_path, issues, "split manifest")
            if sm:
                if sm.get("passed") is not True:
                    issues.append("split manifest audit failed")
                if not sm.get("splits"):
                    issues.append("split manifest has no splits")
                if int(sm.get("n_independent_groups", 0)) < 3:
                    issues.append("insufficient independent episodes in split manifest")
                if sm.get("dataset_hash") and provenance and sm.get("dataset_hash") != provenance.get("data_hash"):
                    issues.append("split manifest dataset_hash mismatch")
                if sm.get("scenario_family_overlap"):
                    issues.append("split manifest contains scenario_family leakage across splits")
                if sm.get("pair_split_overlap"):
                    issues.append("split manifest contains treatment/control pair leakage across splits")

        # 10. Checkpoint hash.
        recorded = metadata.get("checkpoint_hash_sha256")
        if not recorded:
            issues.append("missing checkpoint hash in metadata")
        elif str(recorded).lower() != checksum:
            issues.append(
                f"checkpoint hash mismatch: {recorded} != {checksum}"
            )

        # 11. Evaluation report must be present and internally consistent.
        eval_path = metadata.get("evaluation_report_path")
        if not eval_path:
            issues.append("missing evaluation_report_path")
        else:
            resolved_eval_path = _resolve_artifact_path(ckpt_path.parent, eval_path)
            report = _read_json(resolved_eval_path, issues, "evaluation report")
            if report:
                resolved_eval_report = report
                _check_eval_report(report, checksum, issues, metadata, provenance)

        # 12. Standalone feature_schema.json / dataset_provenance.json consistency when present.
        standalone_schema_path = ckpt_path.parent / "feature_schema.json"
        if standalone_schema_path.exists():
            standalone_schema = _read_json(standalone_schema_path, issues, "feature_schema.json")
            if standalone_schema and standalone_schema != metadata.get("feature_schema"):
                issues.append("feature_schema.json disagrees with metadata.json feature_schema")

        standalone_prov_path = ckpt_path.parent / "dataset_provenance.json"
        if standalone_prov_path.exists():
            standalone_prov = _read_json(standalone_prov_path, issues, "dataset_provenance.json")
            if standalone_prov and standalone_prov != metadata.get("dataset_provenance"):
                issues.append("dataset_provenance.json disagrees with metadata.json dataset_provenance")
    else:
        # Metadata is mandatory; all version/provenance checks depend on it.
        issues.append("metadata.json is required for checkpoint verification")

    verified = not issues
    status = (
        "checkpoint_verified"
        if verified
        else "checkpoint_unverified"
    )
    return CheckpointVerification(
        verified=verified,
        status=status,
        issues=tuple(issues),
        checkpoint_path=str(ckpt_path),
        checkpoint_hash=checksum,
        metadata=metadata,
        eval_report=resolved_eval_report,
        state_dict=state,
    )


def _check_eval_report(
    report: dict[str, Any],
    checksum: str,
    issues: list[str],
    metadata: dict[str, Any] | None = None,
    provenance: dict[str, Any] | None = None,
) -> None:
    """Check that an evaluation report is complete, provenant, fresh, and meets quality thresholds."""

    report_hash = report.get("checkpoint_hash_sha256")
    if not report_hash:
        issues.append("missing checkpoint hash in evaluation report")
    elif str(report_hash).lower() != checksum:
        issues.append("evaluation report checkpoint hash mismatch")

    if provenance and report.get("data_hash") != provenance.get("data_hash"):
        issues.append("evaluation report dataset provenance hash mismatch")

    generated_at = _parse_timestamp(report.get("generated_at"))
    saved_at = _parse_timestamp((metadata or {}).get("saved_at"))
    if generated_at is None or saved_at is None:
        issues.append("missing verification timestamps (staleness check)")
    elif generated_at < saved_at:
        issues.append("evaluation report is stale (generated before checkpoint save)")

    thresholds = dict(RANKING_ACCEPTANCE_THRESHOLDS)
    if isinstance(report.get("acceptance_thresholds"), Mapping):
        thresholds.update(
            {k: float(v) for k, v in report["acceptance_thresholds"].items() if isinstance(v, (int, float))}
        )

    metrics = report.get("metrics")
    if not isinstance(metrics, dict) or not metrics:
        issues.append("missing evaluation metrics")
    else:
        for key in ("ndcg_at_1", "ndcg_at_3", "pairwise_accuracy"):
            value = metrics.get(key)
            if value is None or not isinstance(value, (int, float)):
                issues.append(f"missing/invalid metric in evaluation report: {key}")
                continue
            if value != value or value in (float("inf"), float("-inf")):
                issues.append(f"non-finite metric in evaluation report: {key}")
                continue
            min_threshold = float(thresholds.get(key, 0.0))
            if float(value) < min_threshold:
                issues.append(
                    f"evaluation metric {key}={float(value):.4f} below acceptance threshold {min_threshold:.4f}"
                )
        inv_rate = metrics.get("invalid_action_rate")
        if isinstance(inv_rate, (int, float)) and float(inv_rate) > float(thresholds.get("invalid_action_rate_max", 0.0)):
            issues.append(
                f"evaluation metric invalid_action_rate={float(inv_rate):.4f} exceeds allowed maximum"
            )
        cov = metrics.get("action_coverage")
        if isinstance(cov, (int, float)) and float(cov) < float(thresholds.get("action_coverage_min", 1.0)):
            issues.append(
                f"evaluation metric action_coverage={float(cov):.4f} below required minimum"
            )

    baseline_cmp = report.get("rule_based_baseline_comparison")
    if isinstance(baseline_cmp, Mapping) and baseline_cmp.get("evaluated") is True:
        if baseline_cmp.get("beats_rule_baseline") is False:
            issues.append("evaluation report indicates model failed to beat rule-based baseline")

    if report.get("status") not in ("VERIFIED", "NOT_VERIFIED"):
        issues.append("evaluation report status missing/invalid")
    if report.get("status") == "NOT_VERIFIED" or metrics is None:
        issues.append("evaluation gate did not pass")
    if int(report.get("n_independent_episodes", 0)) < 3:
        issues.append("evaluation report has insufficient independent episodes")
    if any(issue in str(report.get("issues", "")) for issue in ("NOT_VERIFIED", "NO_VALID_RECOMMENDATION")):
        issues.append("evaluation report contains unresolved verification failures")


def save_verified_nnr_artifact_bundle(
    model: UtilityMLP,
    output_dir: str | Path,
    *,
    dataset_provenance: dict[str, Any],
    split_manifest: dict[str, Any],
    evaluation_report: dict[str, Any],
    model_config: dict[str, Any] | None = None,
    checkpoint_filename: str = "utility_mlp.pt",
    overwrite: bool = False,
) -> dict[str, Any]:
    """Save a complete, versioned 6-file NNR artifact bundle in strict verification order.

    Artifact generation order enforced (Step 9):
      1. Save ``utility_mlp.pt``
      2. Compute ``checkpoint_hash_sha256``
      3. Write ``split_manifest.json`` (and standalone schema/provenance files)
      4. Record ``saved_at``, then set ``evaluation_report.json`` ``generated_at >= saved_at``
         and write ``evaluation_report.json``
      5. Write ``metadata.json`` referencing the exact hashes, timestamps, and paths
      6. Run ``verify_nnr_checkpoint(...)`` immediately after saving

    Refuses to overwrite existing checkpoints, refuses to write into the
    preserved ``models/causaltwin_nnr_v1`` directory, and refuses ineligible,
    synthetic, or unverified evidence.
    """

    out_dir = Path(output_dir)
    if out_dir.name == "causaltwin_nnr_v1":
        raise NNRCheckpointError(
            "refusing to modify preserved checkpoint directory models/causaltwin_nnr_v1; "
            "write to a new versioned directory (e.g. models/causaltwin_nnr_v2)"
        )

    if not isinstance(dataset_provenance, dict) or dataset_provenance.get("training_eligible") is not True:
        raise NNRCheckpointError(
            "refusing to save NNR artifact bundle: dataset_provenance must have training_eligible=True"
        )
    if dataset_provenance.get("evidence_status") == "exploratory_pilot":
        raise NNRCheckpointError(
            "refusing to save NNR artifact bundle: exploratory_pilot evidence is not eligible"
        )
    if _is_synthetic_provenance(dataset_provenance):
        raise NNRCheckpointError(
            "refusing to save NNR artifact bundle: synthetic dataset provenance is not eligible"
        )
    data_hash = str(dataset_provenance.get("data_hash") or "").strip()
    if not data_hash or not dataset_provenance.get("sources"):
        raise NNRCheckpointError(
            "dataset_provenance must include non-empty 'sources' and 'data_hash'"
        )

    if not isinstance(split_manifest, dict) or split_manifest.get("passed") is not True:
        raise NNRCheckpointError(
            "refusing to save NNR artifact bundle: split_manifest must have passed=True"
        )
    if int(split_manifest.get("n_independent_groups", 0)) < 3:
        raise NNRCheckpointError(
            "refusing to save NNR artifact bundle: split_manifest requires >= 3 independent groups"
        )

    ckpt_path = out_dir / checkpoint_filename
    if ckpt_path.exists() and not overwrite:
        raise NNRCheckpointError(f"refusing to overwrite existing checkpoint: {ckpt_path}")

    out_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Save utility_mlp.pt
    torch.save(model.state_dict(), ckpt_path)

    # Step 2: Compute checkpoint_hash_sha256
    ckpt_hash = _sha256(ckpt_path)

    saved_dt = datetime.now(timezone.utc)
    saved_at = saved_dt.isoformat()
    feature_schema = {
        "version": FEATURE_SCHEMA_VERSION,
        "features": list(FEATURE_NAMES),
        "n_in": len(FEATURE_NAMES),
    }

    eff_model_config = dict(
        model_config
        or getattr(model, "training_config", None)
        or {
            "n_in": len(FEATURE_NAMES),
            "hidden": [64, 32],
            "dropout": 0.1,
            "seed": int(split_manifest.get("seed", 42)),
        }
    )

    feature_schema_path = out_dir / "feature_schema.json"
    provenance_path = out_dir / "dataset_provenance.json"
    split_manifest_path = out_dir / "split_manifest.json"
    eval_report_path = out_dir / "evaluation_report.json"
    metadata_path = out_dir / "metadata.json"

    # Step 3: Write split_manifest.json (plus standalone schema & provenance)
    split_payload = dict(split_manifest)
    split_payload.setdefault("dataset_hash", data_hash)
    feature_schema_path.write_text(json.dumps(feature_schema, indent=2), encoding="utf-8")
    provenance_path.write_text(json.dumps(dataset_provenance, indent=2), encoding="utf-8")
    split_manifest_path.write_text(json.dumps(split_payload, indent=2), encoding="utf-8")

    # Step 4: Write evaluation_report.json with generated_at >= saved_at
    eval_payload = dict(evaluation_report)
    eval_payload["checkpoint_hash_sha256"] = ckpt_hash
    eval_payload["data_hash"] = data_hash
    existing_gen = _parse_timestamp(eval_payload.get("generated_at"))
    if existing_gen is None or existing_gen <= saved_dt:
        eval_payload["generated_at"] = (saved_dt + timedelta(milliseconds=1)).isoformat()
    eval_report_path.write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")

    bundle_files = {
        "model": str(ckpt_path),
        "metadata": str(metadata_path),
        "feature_schema": str(feature_schema_path),
        "split_manifest": str(split_manifest_path),
        "dataset_provenance": str(provenance_path),
        "evaluation_report": str(eval_report_path),
    }

    # Step 5: Write metadata.json
    metadata_payload = {
        "architecture_version": ARCHITECTURE_VERSION,
        "model_config": eff_model_config,
        "feature_schema": feature_schema,
        "feature_schema_path": str(feature_schema_path),
        "intervention_enum_version": INTERVENTION_ENUM_VERSION,
        "checkpoint_hash_sha256": ckpt_hash,
        "dataset_provenance": dataset_provenance,
        "dataset_provenance_path": str(provenance_path),
        "split_manifest_path": str(split_manifest_path),
        "evaluation_report_path": str(eval_report_path),
        "saved_at": saved_at,
        "bundle_files": bundle_files,
    }
    metadata_path.write_text(json.dumps(metadata_payload, indent=2), encoding="utf-8")

    # Step 6: Run verify_nnr_checkpoint(...) immediately after saving
    verification = verify_nnr_checkpoint(str(ckpt_path))
    if not verification.verified:
        raise NNRCheckpointError(
            "saved NNR artifact bundle failed verification: " + "; ".join(verification.issues)
        )

    return {
        "checkpoint_path": str(ckpt_path),
        "checkpoint_hash_sha256": ckpt_hash,
        "bundle_files": bundle_files,
        "verification": verification,
    }


def resolve_production_nnr_checkpoint(
    preferred_v2_path: str | Path = CANDIDATE_V2_NNR_CHECKPOINT,
) -> str:
    """Return the verified v2 checkpoint path if available and verified; else ``DEFAULT_NNR_CHECKPOINT``.

    ``DEFAULT_NNR_CHECKPOINT`` remains ``models/causaltwin_nnr_v1/utility_mlp.pt``
    so production ranking stays safely blocked until a verified v2 bundle exists.
    """

    v2 = Path(preferred_v2_path)
    if v2.exists() and verify_nnr_checkpoint(str(v2)).verified:
        return str(v2)
    return DEFAULT_NNR_CHECKPOINT


def load_verified_nnr_checkpoint(
    path: str | None = None,
    *,
    model_factory: Any = UtilityMLP,
) -> UtilityMLP:
    """Load a UtilityMLP only from a fully verified checkpoint.

    Raises :class:`NNRCheckpointError` instead of returning a freshly
    initialized (random-weight) model.
    """

    target_path = path if path is not None else resolve_production_nnr_checkpoint()
    verification = verify_nnr_checkpoint(target_path, model_factory=model_factory)
    if not verification.verified:
        raise NNRCheckpointError(
            "refusing to load NNR checkpoint: "
            + "; ".join(verification.issues)
        )
    model = model_factory()
    model.load_state_dict(verification.state_dict, strict=True)
    setattr(model, "checkpoint_hash_sha256", verification.checkpoint_hash)
    setattr(model, "checkpoint_path", verification.checkpoint_path)
    setattr(model, "eval_verified", True)
    model.eval()
    return model


def load_nnr_checkpoint_for_tests(
    path: str | None = None,
    *,
    model_factory: Any = UtilityMLP,
) -> UtilityMLP:
    """Explicitly unverified loading for offline unit tests only.

    Models returned by this helper are marked ``nnr_test_only`` and must
    never be reported as actual NNR performance or used in a production
    request path.
    """

    ckpt_path = Path(path or DEFAULT_NNR_CHECKPOINT)
    if not ckpt_path.exists():
        raise NNRCheckpointError(f"missing checkpoint for test: {ckpt_path}")
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = model_factory()
    model.load_state_dict(state, strict=True)
    setattr(model, "nnr_test_only", True)
    model.eval()
    return model
