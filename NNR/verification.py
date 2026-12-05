"""Single authoritative source of server-side verification evidence.

Request parameters never set ``eval_verified``.  This module derives forecast
verification from on-disk checkpoint identity, provenance and evaluation-report
evidence, and combines it with the NNR checkpoint gate.  Any missing, stale,
incomplete or inconsistent artifact fails closed.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from chronous.evaluate import verify_chronos_model_artifact
from NNR.checkpoint import (
    DEFAULT_NNR_CHECKPOINT,
    CheckpointVerification,
    verify_nnr_checkpoint,
)

DEFAULT_FORECAST_METADATA = "models/causaltwin_chronos2_lora_v1/model_metadata.json"
FORECAST_ARTIFACT_NAMES = ("adapter_model.safetensors", "adapter_model.bin")


class VerificationEvidenceError(ValueError):
    """Raised when verification evidence itself cannot be resolved."""


@dataclass(frozen=True)
class ServerVerification:
    """Server-derived verification result; never constructed from request data."""

    forecast_eval_verified: bool
    ranker_verified: bool
    forecast_status: str
    ranker_status: str
    issues: tuple[str, ...] = ()
    evidence: dict[str, Any] = field(default_factory=dict)

    @property
    def eval_verified(self) -> bool:
        return self.forecast_eval_verified

    @property
    def verified(self) -> bool:
        return self.forecast_eval_verified and self.ranker_verified

    @property
    def status(self) -> str:
        return "server_verification_verified" if self.verified else "server_verification_unverified"

    def as_dict(self) -> dict[str, Any]:
        return {
            "forecast_eval_verified": self.forecast_eval_verified,
            "ranker_verified": self.ranker_verified,
            "eval_verified": self.forecast_eval_verified,
            "verified": self.verified,
            "status": self.status,
            "forecast_status": self.forecast_status,
            "ranker_status": self.ranker_status,
            "issues": list(self.issues),
            "evidence": dict(self.evidence),
        }


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_iso(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


def verify_forecast_artifact_identity(
    metadata_path: str | Path = DEFAULT_FORECAST_METADATA,
) -> tuple[list[str], dict[str, Any]]:
    """Verify forecast checkpoint identity and evaluation-report provenance.

    Returns ``(issues, evidence)``.  No caller supplied flag is consulted.
    """

    issues: list[str] = []
    evidence: dict[str, Any] = {}
    path = Path(metadata_path)
    if not path.exists():
        return ["missing forecast verification artifact: " + str(path)], evidence
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return ["unreadable forecast metadata: " + str(exc)], evidence
    if not isinstance(metadata, dict):
        return ["forecast metadata must be a JSON object"], evidence

    if metadata.get("training_eligible") is not True:
        issues.append("forecast checkpoint provenance is not training_eligible=True")
    if metadata.get("evidence_status") == "exploratory_pilot":
        issues.append("forecast checkpoint provenance is exploratory_pilot")
    data_hash = metadata.get("data_hash")
    if not data_hash:
        issues.append("missing forecast dataset data_hash")

    # Checkpoint identity: the recorded hash must match the on-disk artifact.
    artifact = next(
        (
            candidate
            for name in FORECAST_ARTIFACT_NAMES
            if (candidate := path.parent / name).exists()
        ),
        None,
    )
    if artifact is None:
        issues.append("missing forecast checkpoint artifact for identity verification")
    else:
        actual_hash = sha256_file(artifact)
        evidence["forecast_checkpoint_path"] = str(artifact)
        evidence["forecast_checkpoint_hash"] = actual_hash
        recorded = metadata.get("checkpoint_hash_sha256")
        if not recorded:
            issues.append("missing forecast checkpoint identity hash in metadata")
        elif str(recorded).lower() != actual_hash:
            issues.append(
                f"forecast checkpoint hash mismatch: {recorded} != {actual_hash}"
            )

    # Evaluation-report provenance and freshness.
    report_path = metadata.get("evaluation_report_path")
    if not report_path:
        issues.append("missing forecast evaluation report provenance")
    else:
        rp = Path(report_path)
        if not rp.exists():
            issues.append("missing forecast evaluation report: " + str(rp))
        else:
            try:
                report = json.loads(rp.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                issues.append("unreadable forecast evaluation report: " + str(exc))
                report = {}
            if not isinstance(report, dict):
                issues.append("forecast evaluation report must be a JSON object")
                report = {}
            if report:
                report_hash = report.get("checkpoint_hash_sha256")
                if not report_hash:
                    issues.append("missing checkpoint hash in forecast evaluation report")
                elif artifact is not None and str(report_hash).lower() != evidence["forecast_checkpoint_hash"]:
                    issues.append("evaluation report checkpoint hash mismatch")
                if report.get("data_hash") and data_hash and report["data_hash"] != data_hash:
                    issues.append("evaluation report dataset hash mismatch")
                if report.get("status") not in ("VERIFIED", "forecast_evaluation_verified"):
                    issues.append("forecast evaluation report status is not verified")
                if any(
                    token in str(report.get("issues", ""))
                    for token in ("NOT_VERIFIED", "unverified", "FAILED")
                ):
                    issues.append("forecast evaluation report contains unresolved failures")
                generated_at = _parse_iso(report.get("generated_at"))
                saved_at = _parse_iso(metadata.get("saved_at"))
                if generated_at is None or saved_at is None:
                    issues.append("missing forecast verification timestamps (staleness check)")
                elif generated_at < saved_at:
                    issues.append("forecast evaluation report is stale (generated before checkpoint save)")
                evidence["forecast_evaluation_generated_at"] = report.get("generated_at")
    evidence["forecast_metadata_saved_at"] = metadata.get("saved_at")
    return issues, evidence


def resolve_server_verification(
    *,
    chronos_verifier: Callable[[], dict[str, Any]] | None = None,
    nnr_verifier: Callable[..., CheckpointVerification] | None = None,
    forecast_metadata_path: str | Path = DEFAULT_FORECAST_METADATA,
    nnr_checkpoint_path: str | Path = DEFAULT_NNR_CHECKPOINT,
    enforce_artifact_identity: bool = True,
) -> ServerVerification:
    """Compute the single authoritative verification result for a request.

    ``chronos_verifier``/``nnr_verifier`` are injectable only to support
    offline tests and to preserve patch points; they are server-side callables
    and never receive request data.
    """

    chronos = (chronos_verifier or verify_chronos_model_artifact)()
    nnr = (nnr_verifier or verify_nnr_checkpoint)(str(nnr_checkpoint_path))
    issues: list[str] = []
    evidence: dict[str, Any] = {
        "forecast_status": chronos.get("status"),
        "forecast_gate_issues": list(chronos.get("issues", [])),
        "nnr_status": nnr.status,
        "nnr_issues": list(nnr.issues),
        "nnr_checkpoint_hash": nnr.checkpoint_hash,
    }

    if enforce_artifact_identity:
        identity_issues, identity_evidence = verify_forecast_artifact_identity(
            forecast_metadata_path
        )
        issues.extend(identity_issues)
        evidence.update(identity_evidence)

    forecast_verified = bool(chronos.get("eval_verified", False)) and not issues
    ranker_verified = bool(nnr.verified)
    if not ranker_verified:
        issues.extend(nnr.issues)

    return ServerVerification(
        forecast_eval_verified=forecast_verified,
        ranker_verified=ranker_verified,
        forecast_status=chronos.get("status", "forecast_evaluation_unverified"),
        ranker_status=nnr.status,
        issues=tuple(issues),
        evidence=evidence,
    )
