"""Offline NNR safety regression suite.

All data in this module is synthetic. These tests verify implementation
behaviour only; they never constitute a claim about real NNR performance and
never train, fine-tune or modify a production checkpoint.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from NNR.checkpoint import (
    NNRCheckpointError,
    load_verified_nnr_checkpoint,
    verify_nnr_checkpoint,
)
from NNR.data_eligibility import (
    TRAINING_BLOCKED_STATUS,
    inspect_intervention_datasets,
)
from NNR.enums import (
    INTERVENTION_ENUM_VERSION,
    CanonicalIntervention,
    InterventionValidationError,
    LEGACY_ALIASES,
    canonicalize_intervention,
    canonicalize_record,
    validate_alias_map,
)
from NNR.labeling import (
    LabelStatus,
    build_utility_label,
    build_utility_labels,
)
from NNR.model import ARCHITECTURE_VERSION, UtilityMLP
from NNR.ranking import (
    RankingStatus,
    RankingVerificationError,
    accept_ranking,
    action_coverage,
    finite_scores,
    invalid_action_rate,
    kendall_tau,
    ndcg_at_k,
    pairwise_accuracy,
    pairwise_softplus_loss,
    precision_at_k,
    ranking_order,
    ranking_regret,
    verify_relative_order,
)
from NNR.safety import (
    NO_VALID_RECOMMENDATION,
    assert_no_automatic_execution,
    build_recommendation,
    filter_feasible_actions,
)
from NNR.schema import FEATURE_NAMES, FEATURE_SCHEMA_VERSION
from NNR.splitting import (
    INSUFFICIENT_GROUPS_STATUS,
    DataLeakageError,
    detect_episode_leakage,
    fit_training_only_normalizer,
    group_aware_split,
    require_sufficient_groups,
)
from NNR.train import NNRTrainingBlocked, train_ranker


# --------------------------------------------------------------------------
# Enum and labels
# --------------------------------------------------------------------------

def test_canonical_enum_contains_required_categories() -> None:
    values = {member.value for member in CanonicalIntervention}
    assert {
        "replica_scaling",
        "cpu_limit_adjustment",
        "memory_limit_adjustment",
        "traffic_shifting",
        "combined_cpu_replica",
    } <= values


def test_legacy_aliases_normalize_only_explicitly() -> None:
    assert LEGACY_ALIASES["scale_replicas"] == "replica_scaling"
    assert LEGACY_ALIASES["traffic_shift"] == "traffic_shifting"
    assert canonicalize_intervention("scale_replicas") is CanonicalIntervention.REPLICA_SCALING
    assert canonicalize_intervention("traffic_shift") is CanonicalIntervention.TRAFFIC_SHIFTING
    with pytest.raises(InterventionValidationError):
        canonicalize_intervention("scale_replicas", allow_legacy=False)


def test_unknown_and_misspelled_intervention_rejected() -> None:
    for bad in ("scal_replicas", "traffic_shif", "combined_cpu_only"):
        with pytest.raises(InterventionValidationError):
            canonicalize_intervention(bad)


def test_alias_map_collision_is_rejected() -> None:
    with pytest.raises(InterventionValidationError):
        validate_alias_map({"scale_replicas": "traffic_shifting"})
    with pytest.raises(InterventionValidationError):
        validate_alias_map({"replica_scaling": "traffic_shifting"})


def test_missing_action_id_rejected() -> None:
    with pytest.raises(InterventionValidationError):
        canonicalize_record({"intervention": "replica_scaling"})


def test_new_records_store_canonical_identifier() -> None:
    record = canonicalize_record(
        {"action_id": "a1", "intervention": "scale_replicas", "pair_id": "p1"}
    )
    assert record["intervention"] == "replica_scaling"


def test_combined_intervention_not_treated_as_single() -> None:
    combined = canonicalize_intervention("combined_cpu_replica")
    assert combined.is_combined
    assert not CanonicalIntervention.REPLICA_SCALING.is_combined


def _pair(norm_stats=None, **overrides):
    def arm(assignment, intervention):
        base = {
            "action_id": f"a_{assignment}",
            "episode_id": "ep1",
            "experiment_id": "exp1",
            "pair_id": "pair1",
            "intervention": intervention,
            "treatment_assignment": assignment,
            "experiment_validity": "valid",
            "evidence_status": "validated_campaign",
            "effect_scope": "single_intervention",
            "start_timestamp": "2026-01-01T00:00:00+00:00",
            "intervention_timestamp": "2026-01-01T00:00:10+00:00",
            "end_timestamp": "2026-01-01T00:00:20+00:00",
            "max_step_gap_s": 3.0,
            "iv_cost": 1.0,
            "operational_risk": 0.1,
            "configuration_feasible": True,
            "pre_p50_ms": 200.0,
            "post_p50_ms": 150.0,
            "pre_p90_ms": 300.0,
            "post_p90_ms": 250.0,
            "pre_rps": 100.0,
            "post_rps": 110.0,
            "pre_error_pct": 2.0,
            "post_error_pct": 1.0,
            "pre_cpu_quota_util_pct": 80.0,
            "post_cpu_quota_util_pct": 60.0,
            "pre_mem_mb": 1000.0,
            "post_mem_mb": 1050.0,
        }
        base.update(overrides)
        return base

    t = arm("treatment", "replica_scaling")
    c = arm("control", "no_action_control")
    c["action_id"] = "a_control"
    c.update(
        {
            "post_p50_ms": 195.0,
            "post_p90_ms": 295.0,
            "post_rps": 101.0,
            "post_error_pct": 1.9,
            "post_cpu_quota_util_pct": 79.0,
            "post_mem_mb": 1000.0,
        }
    )
    stats = norm_stats or {
        m: {"mean": 0.0, "std": 1.0}
        for m in ("p50_ms", "p90_ms", "rps", "error_pct", "cpu_quota_util_pct", "mem_mb")
    }
    return t, c, stats


def test_utility_label_available_from_validated_pair() -> None:
    t, c, stats = _pair()
    label = build_utility_label(t, c, norm_stats=stats)
    assert label.status is LabelStatus.AVAILABLE
    assert label.utility_score is not None
    assert label.intervention == "replica_scaling"
    effects = {m.metric: m for m in label.metric_effects}
    assert effects["p50_ms"].did == pytest.approx(-45.0)
    assert effects["p50_ms"].improvement is True
    assert effects["rps"].improvement is True


def test_utility_label_unavailable_without_norm_stats() -> None:
    t, c, _ = _pair()
    label = build_utility_label(t, c, norm_stats=None)
    assert label.status is LabelStatus.UNAVAILABLE
    assert label.utility_score is None


def test_utility_label_unavailable_for_exploratory_evidence() -> None:
    t, c, stats = _pair()
    t["evidence_status"] = "exploratory_pilot"
    label = build_utility_label(t, c, norm_stats=stats)
    assert label.status is not LabelStatus.AVAILABLE
    assert label.utility_score is None


def test_incomplete_matched_pair_produces_no_label() -> None:
    t, _, _ = _pair()
    batch = build_utility_labels([t])
    assert batch.n_available == 0
    assert batch.labels == ()


def test_mismatched_pair_ids_rejected() -> None:
    t, c, stats = _pair()
    c["pair_id"] = "other_pair"
    label = build_utility_label(t, c, norm_stats=stats)
    assert label.status is not LabelStatus.AVAILABLE
    assert any("mismatched pair" in issue for issue in label.issues)


def test_invalid_telemetry_and_sampling_interval_rejected() -> None:
    t, c, stats = _pair()
    t["post_p50_ms"] = float("nan")
    t["max_step_gap_s"] = 12.0
    label = build_utility_label(t, c, norm_stats=stats)
    assert label.utility_score is None
    assert any("sampling interval" in issue for issue in label.issues)
    assert any("non-finite" in issue for issue in label.issues)


def test_combined_effect_separation_and_observational_rejection() -> None:
    t, c, stats = _pair()
    t["intervention"] = "combined_cpu_replica"
    t["effect_scope"] = "single_intervention"
    label = build_utility_label(t, c, norm_stats=stats)
    assert label.utility_score is None
    assert any("combined" in issue for issue in label.issues)

    t2, c2, _ = _pair()
    t2["is_observational"] = True
    label2 = build_utility_label(t2, c2, norm_stats=stats)
    assert label2.utility_score is None
    assert any("observational" in issue for issue in label2.issues)


# --------------------------------------------------------------------------
# Ranking
# --------------------------------------------------------------------------

def test_all_positive_all_negative_and_mixed_scores_rank_by_relative_order() -> None:
    labels = np.array([3.0, 1.0, 2.0])
    for scores in (
        np.array([3.0, 1.0, 2.0]),
        np.array([-3.0, -5.0, -4.0]),
        np.array([0.7, -0.2, 0.1]),
    ):
        result = verify_relative_order(scores, labels)
        assert result["accepted"] is True
        assert result["sign_requirement"] is False
        assert ranking_order(scores).tolist() == [0, 2, 1]


def test_valid_shift_preserves_ranking_acceptance() -> None:
    scores = np.array([-5.0, -9.0, -7.0])
    labels = np.array([3.0, 1.0, 2.0])
    assert accept_ranking(scores, labels)["accepted"] is True
    assert accept_ranking(scores + 100.0, labels)["accepted"] is True


def test_reversed_candidate_ordering_is_detected() -> None:
    scores = np.array([1.0, 3.0, 2.0])
    labels = np.array([3.0, 1.0, 2.0])
    assert verify_relative_order(scores, labels)["accepted"] is False


def test_ties_handled_consistently() -> None:
    scores = np.array([1.0, 1.0])
    labels = np.array([2.0, 2.0])
    result = verify_relative_order(scores, labels)
    assert result["accepted"] is True
    assert ranking_order(scores).tolist() == [0, 1]
    assert np.allclose(
        __import__("NNR.ranking", fromlist=["ranks_from_scores"]).ranks_from_scores(
            scores, tie="average"
        ),
        [1.5, 1.5],
    )


def test_nan_and_infinite_scores_rejected() -> None:
    for bad in (np.array([1.0, np.nan]), np.array([1.0, np.inf])):
        with pytest.raises(RankingVerificationError):
            finite_scores(bad)
        with pytest.raises(RankingVerificationError):
            verify_relative_order(bad, np.array([1.0, 2.0]))


def test_very_large_scores_keep_relative_order() -> None:
    scores = np.array([1e12, -1e12, 0.0])
    labels = np.array([3.0, 1.0, 2.0])
    assert verify_relative_order(scores, labels)["accepted"] is True


def test_incompatible_dimensions_rejected() -> None:
    with pytest.raises(RankingVerificationError):
        verify_relative_order(np.array([1.0, 2.0]), np.array([1.0]))
    with pytest.raises(RankingVerificationError):
        pairwise_softplus_loss(torch.zeros(2), torch.zeros(3))


def test_pairwise_loss_rewards_preferred_action_and_is_shift_invariant() -> None:
    preferred = torch.tensor([2.0, 0.0])
    labels = torch.tensor([1.0, 0.0])
    base = pairwise_softplus_loss(preferred, labels)
    reversed_loss = pairwise_softplus_loss(torch.tensor([0.0, 2.0]), labels)
    assert base < reversed_loss
    assert torch.allclose(base, pairwise_softplus_loss(preferred + 7.0, labels))


def test_ndcg_precision_pairwise_accuracy_and_regret() -> None:
    scores = np.array([3.0, 1.0, 2.0])
    rel = np.array([3.0, 1.0, 2.0])
    assert ndcg_at_k(scores, rel, 3) == pytest.approx(1.0)
    assert ndcg_at_k(scores, rel, 1) == pytest.approx(1.0)
    assert ndcg_at_k(scores, rel, 5) == pytest.approx(1.0)
    assert pairwise_accuracy(scores, rel) == pytest.approx(1.0)
    assert kendall_tau(scores, rel) == pytest.approx(1.0)
    assert precision_at_k(scores, rel, 2, relevance_threshold=2.0) == pytest.approx(1.0)
    assert ranking_regret(scores, rel) == pytest.approx(0.0)
    assert ranking_regret(np.array([1.0, 3.0, 2.0]), rel) == pytest.approx(2.0)


def test_coverage_and_invalid_action_rate() -> None:
    scores = np.array([3.0, 1.0, 2.0])
    mask = np.array([True, True, False])
    assert action_coverage(2, 2) == pytest.approx(1.0)
    assert invalid_action_rate(scores, mask, k=2) == pytest.approx(0.5)


def test_degenerate_episodes_return_not_verified() -> None:
    from NNR.ranking import evaluate_ranking_metrics

    result = evaluate_ranking_metrics([])
    assert result.status is RankingStatus.NOT_VERIFIED
    single = evaluate_ranking_metrics(
        [{"episode_id": "e1", "scores": [1.0], "relevance": [1.0]}]
    )
    assert single.status is RankingStatus.NOT_VERIFIED
    assert single.n_independent_episodes == 1


# --------------------------------------------------------------------------
# Checkpoint integrity
# --------------------------------------------------------------------------

def _write_verified_checkpoint(tmp_path: Path) -> Path:
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir(exist_ok=True)
    ckpt = ckpt_dir / "utility_mlp.pt"
    torch.save(UtilityMLP().state_dict(), ckpt)
    checksum = hashlib.sha256(ckpt.read_bytes()).hexdigest()

    split = ckpt_dir / "split_manifest.json"
    split.write_text(
        json.dumps(
            {
                "passed": True,
                "splits": {"train": ["e1"], "val": ["e2"], "test": ["e3"]},
                "n_independent_groups": 3,
                "dataset_hash": "dataset-hash",
                "issues": [],
            }
        ),
        encoding="utf-8",
    )
    report = ckpt_dir / "evaluation_report.json"
    report.write_text(
        json.dumps(
            {
                "status": "VERIFIED",
                "checkpoint_hash_sha256": checksum,
                "generated_at": "2026-12-04T12:00:00+00:00",
                "data_hash": "dataset-hash",
                "metrics": {
                    "ndcg_at_1": 0.9,
                    "ndcg_at_3": 0.95,
                    "pairwise_accuracy": 0.9,
                },
                "n_independent_episodes": 3,
                "issues": [],
            }
        ),
        encoding="utf-8",
    )
    metadata = {
        "architecture_version": ARCHITECTURE_VERSION,
        "model_config": {
            "n_in": len(FEATURE_NAMES),
            "hidden": [64, 32],
            "dropout": 0.1,
            "seed": 42,
        },
        "feature_schema": {
            "version": FEATURE_SCHEMA_VERSION,
            "features": FEATURE_NAMES,
            "n_in": len(FEATURE_NAMES),
        },
        "intervention_enum_version": INTERVENTION_ENUM_VERSION,
        "checkpoint_hash_sha256": checksum,
        "dataset_provenance": {
            "training_eligible": True,
            "evidence_status": "validated_campaign",
            "sources": ["stage9c_validated_campaign_v2"],
            "data_hash": "dataset-hash",
        },
        "split_manifest_path": str(split),
        "evaluation_report_path": str(report),
        "saved_at": "2026-12-04T11:00:00+00:00",
        "metrics": {"ndcg_at_3": 0.95},
    }
    (ckpt_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return ckpt


def test_verified_checkpoint_fixture_passes(tmp_path: Path) -> None:
    ckpt = _write_verified_checkpoint(tmp_path)
    result = verify_nnr_checkpoint(str(ckpt))
    assert result.verified is True
    assert result.eval_verified is True
    assert isinstance(load_verified_nnr_checkpoint(str(ckpt)), UtilityMLP)


def test_existing_v1_checkpoint_with_metrics_only_metadata_rejected() -> None:
    result = verify_nnr_checkpoint("models/causaltwin_nnr_v1/utility_mlp.pt")
    assert result.verified is False
    assert result.eval_verified is False
    assert any("architecture version" in issue or "feature_schema" in issue for issue in result.issues)
    with pytest.raises(NNRCheckpointError):
        load_verified_nnr_checkpoint("models/causaltwin_nnr_v1/utility_mlp.pt")


def test_missing_checkpoint_has_no_random_fallback(tmp_path: Path) -> None:
    with pytest.raises(NNRCheckpointError):
        load_verified_nnr_checkpoint(str(tmp_path / "missing.pt"))


def test_corrupt_checkpoint_rejected(tmp_path: Path) -> None:
    ckpt = tmp_path / "corrupt.pt"
    ckpt.write_bytes(b"not a torch checkpoint")
    result = verify_nnr_checkpoint(str(ckpt))
    assert result.verified is False
    assert result.status == "checkpoint_corrupt"


def test_wrong_architecture_rejected(tmp_path: Path) -> None:
    ckpt = _write_verified_checkpoint(tmp_path)
    wrong = UtilityMLP(hidden=(8,))
    torch.save(wrong.state_dict(), ckpt)
    result = verify_nnr_checkpoint(str(ckpt))
    assert result.verified is False
    assert any("keys" in issue or "shape" in issue for issue in result.issues)


def test_wrong_feature_schema_and_missing_provenance_rejected(tmp_path: Path) -> None:
    ckpt = _write_verified_checkpoint(tmp_path)
    meta_path = ckpt.parent / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["feature_schema"]["features"] = ["wrong"] * len(FEATURE_NAMES)
    meta.pop("dataset_provenance")
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    result = verify_nnr_checkpoint(str(ckpt))
    assert result.verified is False
    assert any("feature schema" in issue for issue in result.issues)
    assert any("provenance" in issue for issue in result.issues)


def test_wrong_intervention_enum_version_rejected(tmp_path: Path) -> None:
    ckpt = _write_verified_checkpoint(tmp_path)
    meta_path = ckpt.parent / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["intervention_enum_version"] = "nnr_intervention_enum_v0_legacy"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    result = verify_nnr_checkpoint(str(ckpt))
    assert result.verified is False
    assert any("intervention enum version mismatch" in issue for issue in result.issues)


def test_synthetic_production_training_data_rejected(tmp_path: Path) -> None:
    ckpt = _write_verified_checkpoint(tmp_path)
    meta_path = ckpt.parent / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["dataset_provenance"]["sources"] = ["synthetic_unit_test"]
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    result = verify_nnr_checkpoint(str(ckpt))
    assert result.verified is False
    assert any("synthetic" in issue for issue in result.issues)


def test_missing_and_failed_split_manifest_rejected(tmp_path: Path) -> None:
    ckpt = _write_verified_checkpoint(tmp_path)
    meta_path = ckpt.parent / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    split_path = Path(meta["split_manifest_path"])

    # Failed split audit
    split_data = json.loads(split_path.read_text(encoding="utf-8"))
    split_data["passed"] = False
    split_path.write_text(json.dumps(split_data), encoding="utf-8")
    res_failed = verify_nnr_checkpoint(str(ckpt))
    assert res_failed.verified is False
    assert any("split manifest audit failed" in issue for issue in res_failed.issues)

    # Missing split manifest
    split_path.unlink()
    res_missing = verify_nnr_checkpoint(str(ckpt))
    assert res_missing.verified is False
    assert any("missing split manifest" in issue for issue in res_missing.issues)


def test_missing_stale_and_hash_mismatched_evaluation_report_rejected(tmp_path: Path) -> None:
    ckpt = _write_verified_checkpoint(tmp_path)
    meta_path = ckpt.parent / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    report_path = Path(meta["evaluation_report_path"])

    # Stale evaluation report (generated_at < saved_at)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["generated_at"] = "2026-12-04T10:00:00+00:00"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    res_stale = verify_nnr_checkpoint(str(ckpt))
    assert res_stale.verified is False
    assert any("stale" in issue for issue in res_stale.issues)

    # Evaluation report checkpoint hash mismatch
    report["generated_at"] = "2026-12-04T12:00:00+00:00"
    report["checkpoint_hash_sha256"] = "f" * 64
    report_path.write_text(json.dumps(report), encoding="utf-8")
    res_hash = verify_nnr_checkpoint(str(ckpt))
    assert res_hash.verified is False
    assert any("evaluation report checkpoint hash mismatch" in issue for issue in res_hash.issues)

    # Missing evaluation report
    report_path.unlink()
    res_missing = verify_nnr_checkpoint(str(ckpt))
    assert res_missing.verified is False
    assert any("missing evaluation report" in issue for issue in res_missing.issues)


def test_poor_ranking_performance_rejected(tmp_path: Path) -> None:
    ckpt = _write_verified_checkpoint(tmp_path)
    meta_path = ckpt.parent / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    report_path = Path(meta["evaluation_report_path"])
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["metrics"] = {
        "ndcg_at_1": 0.35,
        "ndcg_at_3": 0.42,
        "pairwise_accuracy": 0.48,
    }
    report_path.write_text(json.dumps(report), encoding="utf-8")
    result = verify_nnr_checkpoint(str(ckpt))
    assert result.verified is False
    assert any("below acceptance threshold" in issue for issue in result.issues)


def test_modified_checkpoint_weights_after_saving_rejected(tmp_path: Path) -> None:
    ckpt = _write_verified_checkpoint(tmp_path)
    assert verify_nnr_checkpoint(str(ckpt)).verified is True

    # Mutate weights after saving without updating metadata/evaluation hashes
    tampered = UtilityMLP()
    with torch.no_grad():
        for p in tampered.parameters():
            p.add_(0.1234)
    torch.save(tampered.state_dict(), ckpt)

    result = verify_nnr_checkpoint(str(ckpt))
    assert result.verified is False
    assert any("checkpoint hash mismatch" in issue for issue in result.issues)


def test_invalid_checkpoint_hash_and_unverified_report_rejected(tmp_path: Path) -> None:
    ckpt = _write_verified_checkpoint(tmp_path)
    meta_path = ckpt.parent / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["checkpoint_hash_sha256"] = "0" * 64
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    result = verify_nnr_checkpoint(str(ckpt))
    assert result.verified is False
    assert any("hash mismatch" in issue for issue in result.issues)

    # Restore hash, then make the evaluation report fail its gate.
    meta["checkpoint_hash_sha256"] = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    report_path = Path(meta["evaluation_report_path"])
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["status"] = "NOT_VERIFIED"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    result2 = verify_nnr_checkpoint(str(ckpt))
    assert result2.verified is False
    assert any("gate" in issue for issue in result2.issues)


def test_manual_eval_verified_flag_cannot_override_checks(tmp_path: Path) -> None:
    ckpt = _write_verified_checkpoint(tmp_path)
    meta_path = ckpt.parent / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["eval_verified"] = True
    meta["validation_passed"] = True
    meta["checkpoint_hash_sha256"] = "bad"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    result = verify_nnr_checkpoint(str(ckpt))
    assert result.eval_verified is False


def test_save_nnr_checkpoint_rejects_metrics_only_and_v1_overwrite(tmp_path: Path) -> None:
    from NNR.train import save_nnr_checkpoint

    model = UtilityMLP()
    with pytest.raises(NNRCheckpointError, match="metrics-only"):
        save_nnr_checkpoint(
            model,
            str(tmp_path / "causaltwin_nnr_v2" / "utility_mlp.pt"),
            metrics={"ndcg_at_3": 0.95},
        )
    with pytest.raises(NNRCheckpointError, match="causaltwin_nnr_v1"):
        save_nnr_checkpoint(
            model,
            str(tmp_path / "causaltwin_nnr_v1" / "utility_mlp.pt"),
        )


# --------------------------------------------------------------------------
# Data integrity
# --------------------------------------------------------------------------

def _records(n: int):
    return [
        {
            "episode_id": f"e{i}",
            "scenario_family": f"family_{i}",
            "pair_id": f"p{i}",
            "window": i,
        }
        for i in range(n)
    ]


def test_group_aware_split_keeps_episodes_together() -> None:
    manifest = group_aware_split(_records(12), seed=1)
    assert manifest.passed is True
    all_groups = [g for eps in manifest.splits.values() for g in eps]
    assert len(all_groups) == len(set(all_groups)) == 12
    assert detect_episode_leakage(manifest, _records(12)) == []
    require_sufficient_groups(manifest)


def test_treatment_control_pair_split_across_partitions_rejected() -> None:
    # Two arms sharing pair_id="shared_pair_0" but different episode_ids
    records = [
        {"episode_id": f"ep_{i}", "pair_id": "shared_pair_0" if i in (0, 5) else f"pair_{i}", "scenario_family": f"fam_{i}"}
        for i in range(10)
    ]
    manifest = group_aware_split(records, seed=1)
    assert manifest.passed is False
    assert any("treatment/control pair_id" in issue for issue in manifest.issues)


def test_scenario_family_leakage_across_partitions_rejected() -> None:
    records = [
        {"episode_id": f"ep_{i}", "pair_id": f"pair_{i}", "scenario_family": "shared_family"}
        for i in range(8)
    ]
    manifest = group_aware_split(records, seed=1)
    assert manifest.passed is False
    assert any("scenario_family" in issue for issue in manifest.issues)


def test_episode_leakage_detection() -> None:
    manifest = group_aware_split(_records(12), seed=2)
    splits = {k: list(v) for k, v in manifest.splits.items()}
    leaked = "e0"
    splits["test"].append(leaked)
    bad = type(manifest)(
        group_column=manifest.group_column,
        seed=manifest.seed,
        splits={k: tuple(v) for k, v in splits.items()},
        dataset_hash=manifest.dataset_hash,
        passed=True,
        n_independent_groups=12,
    )
    assert any("both" in issue for issue in detect_episode_leakage(bad, _records(12)))


def test_missing_and_duplicate_episode_ids_rejected() -> None:
    records = _records(6)
    records[0]["episode_id"] = ""
    result = group_aware_split(records)
    assert result.passed is False
    assert any("missing or blank" in issue for issue in result.issues)

    duplicate = _records(6)
    duplicate[1] = dict(duplicate[0])
    result2 = group_aware_split(duplicate)
    assert any("duplicate" in issue for issue in result2.issues)


def test_insufficient_independent_episodes_rejected() -> None:
    result = group_aware_split(_records(2))
    assert result.passed is False
    assert any(INSUFFICIENT_GROUPS_STATUS in issue for issue in result.issues)
    with pytest.raises(DataLeakageError):
        require_sufficient_groups(result)


def test_training_only_normalization() -> None:
    train = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    mu, sd = fit_training_only_normalizer(train)
    assert np.allclose(mu, [3.0, 4.0])
    assert np.allclose(sd, train.std(axis=0))
    with pytest.raises(DataLeakageError):
        fit_training_only_normalizer(np.array([]))


def test_training_eligibility_blocks_exploratory_pilots() -> None:
    report = inspect_intervention_datasets()
    assert report.status == TRAINING_BLOCKED_STATUS
    assert report.training_allowed is False
    assert any("stage9c_pilot_v1" in name for name, _ in report.ineligible_sources)
    with pytest.raises(NNRTrainingBlocked):
        train_ranker(UtilityMLP(), [])


def test_pair_level_dataset_eligibility_and_hash_verification(tmp_path: Path) -> None:
    from NNR.data_eligibility import (
        REQUIRED_INTERVENTION_CATEGORIES,
        validate_intervention_records_for_nnr,
    )

    records = []
    # 3 valid pairs for 4 categories, but only 1 pair for combined_cpu_replica
    for cat_idx, cat in enumerate(REQUIRED_INTERVENTION_CATEGORIES):
        count = 1 if cat == "combined_cpu_replica" else 3
        for p_idx in range(count):
            pid = f"pair_{cat}_{p_idx}"
            t_rec, c_rec, _ = _pair(
                pair_id=pid,
                intervention=cat,
                effect_scope="combined_intervention" if cat == "combined_cpu_replica" else "single_intervention",
            )
            t_rec["experiment_id"] = f"exp_t_{cat}_{p_idx}"
            t_rec["episode_id"] = t_rec["experiment_id"]
            c_rec["experiment_id"] = f"exp_c_{cat}_{p_idx}"
            c_rec["episode_id"] = c_rec["experiment_id"]
            c_rec["intervention"] = "no_action_control"
            c_rec["effect_scope"] = "single_intervention"
            records.extend([t_rec, c_rec])

    pair_report = validate_intervention_records_for_nnr(records, min_pairs_per_category=3)
    assert pair_report.valid_independent_pairs == 13
    assert pair_report.category_eligibility["replica_scaling"]["eligibility"] == "Pass"
    assert pair_report.category_eligibility["combined_cpu_replica"]["eligibility"] == "blocked"
    assert pair_report.passed is False

    # Write records + manifest with mismatched SHA-256 hash -> must be rejected
    ds_dir = tmp_path / "campaign_v2" / "processed"
    ds_dir.mkdir(parents=True)
    outcomes_file = ds_dir / "intervention_outcomes.json"
    outcomes_file.write_text(json.dumps(records), encoding="utf-8")
    (ds_dir / "experiment_manifest.json").write_text(
        json.dumps(
            {
                "training_eligible": True,
                "evidence_status": "validated_campaign",
                "paired_effects_count": 13,
                "file_hashes_sha256": {"intervention_outcomes.json": "0" * 64},
            }
        ),
        encoding="utf-8",
    )
    elig_bad_hash = inspect_intervention_datasets(tmp_path, min_episodes_per_category=3)
    assert elig_bad_hash.training_allowed is False
    assert any("SHA-256 mismatch" in r for r in elig_bad_hash.reasons)


def test_control_adjusted_utility_and_feature_leakage_safeguards() -> None:
    from NNR.data_builder import (
        build_measured_ranking_groups,
        compute_control_adjusted_utility,
        extract_recommendation_time_features_from_record,
    )

    t, c, _ = _pair()
    t["experiment_id"] = "exp_treat_1"
    c["experiment_id"] = "exp_ctrl_1"
    res = compute_control_adjusted_utility(t, c)
    assert res.available is True
    assert res.utility_score is not None
    assert res.control_adjusted_improvements["p50_ms"] == pytest.approx(45.0)

    # Missing measurement must not become zero
    t_missing = dict(t)
    t_missing.pop("post_p90_ms")
    res_missing = compute_control_adjusted_utility(t_missing, c)
    assert res_missing.available is False
    assert res_missing.utility_score is None

    # Infeasible intervention must never receive a positive utility label
    t_infeasible = dict(t, configuration_feasible=False)
    res_infeasible = compute_control_adjusted_utility(t_infeasible, c)
    assert res_infeasible.available is False
    assert res_infeasible.utility_score is None

    # Forecast-generated outcome must be rejected
    t_forecast = dict(t, is_forecast_outcome=True)
    res_forecast = compute_control_adjusted_utility(t_forecast, c)
    assert res_forecast.available is False
    assert res_forecast.utility_score is None

    # Post-intervention feature leakage must be rejected
    t_leaked = dict(t, uses_post_intervention_outcomes=True)
    with pytest.raises(ValueError, match="leakage"):
        extract_recommendation_time_features_from_record(t_leaked)

    # Synthetic record rejected in production group building
    t_syn = dict(t, is_synthetic=True)
    with pytest.raises(NNRTrainingBlocked, match="synthetic"):
        build_measured_ranking_groups([t_syn, c], allow_synthetic=False)


# --------------------------------------------------------------------------
# Recommendation safety
# --------------------------------------------------------------------------

LIMITS = {
    "max_replicas": 6,
    "min_replicas": 1,
    "max_cpu": 85.0,
    "max_memory": 85.0,
    "latency_slo": 250.0,
    "error_slo": 5.0,
    "max_cost": 25.0,
}
TELEMETRY = {
    "cpu": 0.6,
    "mem": 0.5,
    "latency_p99": 180.0,
    "error_rate": 1.0,
    "queue_depth": 20.0,
    "healthy": True,
}


def _candidate(**overrides):
    base = {
        "action_id": "a1",
        "intervention": "replica_scaling",
        "replicas_after": 4,
        "cost": 2.0,
        "applicable": True,
    }
    base.update(overrides)
    return base


def test_empty_candidate_list_returns_no_valid_recommendation() -> None:
    result = filter_feasible_actions([], limits=LIMITS, telemetry=TELEMETRY)
    rec = build_recommendation(result, [], model_eval_verified=True)
    assert rec["status"] == NO_VALID_RECOMMENDATION
    assert rec["auto_execute"] is False
    assert rec["human_approval_required"] is True


def test_all_candidates_infeasible() -> None:
    result = filter_feasible_actions(
        [_candidate(replicas_after=99)], limits=LIMITS, telemetry=TELEMETRY
    )
    assert result.empty
    assert any(
        "MAX_REPLICAS_EXCEEDED" in r["reasons"] for r in result.rejected
    )


def test_unknown_action_never_scored() -> None:
    result = filter_feasible_actions(
        [_candidate(intervention="unknown_action")],
        limits=LIMITS,
        telemetry=TELEMETRY,
    )
    assert result.empty
    assert "unknown" in str(result.rejected[0]["reasons"]).lower()


def test_invalid_resource_configuration_rejected() -> None:
    result = filter_feasible_actions(
        [_candidate(cpu=99.0)], limits=LIMITS, telemetry=TELEMETRY
    )
    assert result.empty


def test_missing_required_telemetry_rejected() -> None:
    result = filter_feasible_actions(
        [_candidate()], limits=LIMITS, telemetry={"cpu": 0.5}
    )
    assert result.empty
    assert any("TELEMETRY_UNAVAILABLE" in r["reasons"] for r in result.rejected)


def test_human_approval_required_and_no_auto_execution() -> None:
    feasible = filter_feasible_actions(
        [_candidate()], limits=LIMITS, telemetry=TELEMETRY
    )
    rec = build_recommendation(
        feasible, [{"action_id": "a1", "score": -0.5}], model_eval_verified=True
    )
    assert rec["execution_status"] == "pending_human_approval"
    assert_no_automatic_execution(rec)

    with pytest.raises(Exception):
        assert_no_automatic_execution(
            {**rec, "auto_execute": True}
        )

