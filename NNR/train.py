"""Training/evaluation entry points for the NNR pairwise ranker.

Training is disabled by default.  The historical synthetic scenario generator
remains available only as an explicitly requested unit-test fixture; it is
never a source of training labels or measured intervention effects.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from NNR.checkpoint import (
    CANDIDATE_V2_NNR_CHECKPOINT,
    DEFAULT_NNR_CHECKPOINT,
    NNRCheckpointError,
    load_nnr_checkpoint_for_tests,
    load_verified_nnr_checkpoint,
    resolve_production_nnr_checkpoint,
    save_verified_nnr_artifact_bundle,
    verify_nnr_checkpoint,
)
from NNR.data_builder import (
    build_measured_ranking_groups,
    compute_control_adjusted_utility,
)
from NNR.data_eligibility import (
    TRAINING_BLOCKED_STATUS,
    NNRTrainingBlocked,
    require_training_evidence,
    validate_intervention_records_for_nnr,
)
from NNR.enums import CanonicalIntervention
from NNR.model import UtilityMLP
from NNR.ranking import (
    RankingStatus,
    evaluate_held_out_ranking,
    evaluate_ranking_metrics,
    pairwise_softplus_loss,
)
from NNR.schema import FEATURE_NAMES
from NNR.splitting import (
    DataLeakageError,
    SplitManifest,
    detect_episode_leakage,
    group_aware_split,
    require_sufficient_groups,
)

__all__ = [
    "CANDIDATE_V2_NNR_CHECKPOINT",
    "DEFAULT_NNR_CHECKPOINT",
    "NNRCheckpointError",
    "NNRTrainingBlocked",
    "TRAINING_BLOCKED_STATUS",
    "build_intervention_training_groups",
    "build_measured_ranking_groups",
    "compute_control_adjusted_utility",
    "compute_measured_utility",
    "evaluate_ranking",
    "load_nnr_checkpoint",
    "load_nnr_checkpoint_for_tests",
    "load_verified_nnr_checkpoint",
    "pairwise_softplus_loss",
    "realized_utility",
    "resolve_production_nnr_checkpoint",
    "save_nnr_checkpoint",
    "save_verified_nnr_artifact_bundle",
    "train_and_package_verified_nnr_v2",
    "train_ranker",
    "train_ranker_for_tests",
    "verify_nnr_checkpoint",
]


DEFAULT_UTILITY_WEIGHTS: dict[str, float] = {
    "lat": 1.0,
    "err": 1.0,
    "q": 0.5,
    "cost": 0.1,
    "side": 2.0,
}


def compute_measured_utility(
    *,
    delta_latency: float,
    delta_error: float,
    delta_queue: float,
    cost: float,
    resource_penalty: float = 0.0,
    weights: dict[str, float] | None = None,
) -> float:
    """Compute U = w1*dLat + w2*dErr + w3*dQueue - w4*Cost - w5*ResourcePenalty.

    Inputs represent measured improvements (positive = improved) and penalties.
    Raises ``ValueError`` if any input or weight is non-finite.
    """

    w = {**DEFAULT_UTILITY_WEIGHTS, **(weights or {})}
    vals = [delta_latency, delta_error, delta_queue, cost, resource_penalty, *w.values()]
    if any(v is None or not np.isfinite(float(v)) for v in vals):
        raise ValueError("non-finite value in compute_measured_utility")
    score = (
        float(w["lat"]) * float(delta_latency)
        + float(w["err"]) * float(delta_error)
        + float(w["q"]) * float(delta_queue)
        - float(w["cost"]) * float(cost)
        - float(w["side"]) * float(resource_penalty)
    )
    if not np.isfinite(score):
        raise ValueError("non-finite utility score")
    return float(score)


def realized_utility(
    before: dict[str, float],
    after: dict[str, float],
    iv_cost: float,
    w: dict[str, float],
) -> float:
    """Compute measured post-action utility from real telemetry.

    Used by the feedback path only.  The result is a *relative* value; it is
    not evidence of a beneficial recommendation by itself and is never used
    to synthesize a training label.
    """

    required = ("latency_p99", "error_rate", "queue_depth")
    if any(k not in before or k not in after for k in required):
        raise ValueError("realized_utility requires before/after latency, error and queue telemetry")
    values = list(before.values()) + list(after.values()) + [iv_cost, *w.values()]
    if any(v is None or not np.isfinite(float(v)) for v in values):
        raise ValueError("non-finite telemetry/cost in realized_utility")

    lat = (before["latency_p99"] - after["latency_p99"]) / max(before["latency_p99"], 1e-6)
    err = (before["error_rate"] - after["error_rate"]) / max(before["error_rate"], 1e-6)
    qd = (before["queue_depth"] - after["queue_depth"]) / max(before["queue_depth"], 1e-6)
    side = max(0.0, after.get("cpu", 0.0) - 0.85) + max(0.0, after.get("mem", 0.0) - 0.85)
    result = (
        w["lat"] * lat
        + w["err"] * err
        + w["q"] * qd
        - w["cost"] * iv_cost
        - w["side"] * side
    )
    if not np.isfinite(result):
        raise ValueError("non-finite realized utility")
    return float(result)


def train_ranker(
    model: UtilityMLP,
    groups: Sequence[tuple[torch.Tensor, torch.Tensor]],
    *,
    val_groups: Sequence[tuple[torch.Tensor, torch.Tensor]] | None = None,
    records: Sequence[Mapping[str, Any]] | None = None,
    epochs: int = 200,
    lr: float = 1e-3,
    seed: int = 42,
    fit_norm: bool = True,
    training_authorized: bool = False,
    split_manifest: Any = None,
    data_root: str | Path = "data/interventions",
    min_episodes_per_category: int = 0,
) -> UtilityMLP:
    """Train UtilityMLP with the pairwise softplus ranking loss.

    Training is refused unless ``training_authorized=True``, an approved
    group-aware split manifest passes, and training-eligible intervention
    evidence is available.  Passing ``training_authorized=True`` never
    bypasses dataset eligibility or split-leakage validation.
    """

    if not training_authorized:
        raise NNRTrainingBlocked(
            "NNR training is not authorized; " + TRAINING_BLOCKED_STATUS
        )
    if split_manifest is None:
        raise NNRTrainingBlocked("missing group-aware split manifest")
    require_sufficient_groups(split_manifest)
    require_training_evidence(
        data_root,
        min_episodes_per_category=min_episodes_per_category,
    )

    if records is not None:
        pair_report = validate_intervention_records_for_nnr(
            records,
            min_pairs_per_category=min_episodes_per_category,
        )
        if not pair_report.passed or pair_report.valid_independent_pairs < 3:
            raise NNRTrainingBlocked(
                f"{TRAINING_BLOCKED_STATUS}: supplied training records failed pair validation: "
                + "; ".join(pair_report.issues)
            )
        if isinstance(split_manifest, SplitManifest):
            leak_issues = detect_episode_leakage(split_manifest, records)
            if leak_issues:
                raise DataLeakageError("split manifest leakage detected: " + "; ".join(leak_issues))

    if not groups:
        raise NNRTrainingBlocked(
            f"{TRAINING_BLOCKED_STATUS}: cannot train UtilityMLP on empty training groups"
        )

    return _fit_pairwise(
        model,
        groups,
        val_groups=val_groups,
        epochs=epochs,
        lr=lr,
        seed=seed,
        fit_norm=fit_norm,
    )


def _fit_pairwise(
    model: UtilityMLP,
    groups: Sequence[tuple[torch.Tensor, torch.Tensor]],
    *,
    val_groups: Sequence[tuple[torch.Tensor, torch.Tensor]] | None = None,
    epochs: int,
    lr: float,
    seed: int = 42,
    fit_norm: bool,
) -> UtilityMLP:
    """Numerical optimization loop shared by guarded and test-only entries."""

    torch.manual_seed(seed)
    for X, y in groups:
        if X.ndim != 2 or X.shape[1] != len(FEATURE_NAMES):
            raise ValueError(
                f"training group feature shape {tuple(X.shape)} does not match {len(FEATURE_NAMES)} FEATURE_NAMES"
            )
        if not bool(torch.isfinite(y).all()) or not bool(torch.isfinite(X).all()):
            raise ValueError("non-finite training group")

    # Fit normalization strictly on training groups only.
    if fit_norm and groups:
        all_x = torch.cat([x for x, _ in groups], dim=0)
        model.set_norm(all_x)

    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(epochs):
        for X, y in groups:
            if len(y) < 2:
                continue
            if not bool(torch.isfinite(y).all()) or not bool(torch.isfinite(X).all()):
                raise ValueError("non-finite training group")
            s = model(X)
            loss = pairwise_softplus_loss(s, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()

    val_loss: float | None = None
    if val_groups:
        losses: list[float] = []
        with torch.no_grad():
            for X_val, y_val in val_groups:
                if len(y_val) < 2:
                    continue
                if not bool(torch.isfinite(X_val).all()) or not bool(torch.isfinite(y_val).all()):
                    raise ValueError("non-finite validation group")
                s_val = model(X_val)
                losses.append(float(pairwise_softplus_loss(s_val, y_val).item()))
        if losses:
            val_loss = round(float(np.mean(losses)), 6)

    setattr(
        model,
        "training_config",
        {
            "n_in": len(FEATURE_NAMES),
            "hidden": [64, 32],
            "dropout": 0.1,
            "epochs": int(epochs),
            "lr": float(lr),
            "seed": int(seed),
            "validation_loss": val_loss,
        },
    )
    return model


def train_ranker_for_tests(
    model: UtilityMLP,
    groups: Sequence[tuple[torch.Tensor, torch.Tensor]],
    *,
    epochs: int = 10,
    lr: float = 1e-3,
    seed: int = 42,
) -> UtilityMLP:
    """Fit a throwaway model for offline unit tests only.

    This never reads or writes a production checkpoint and its outputs must
    never be reported as actual NNR performance.
    """

    fitted = _fit_pairwise(model, groups, epochs=epochs, lr=lr, seed=seed, fit_norm=True)
    setattr(fitted, "nnr_test_only", True)
    return fitted


@torch.inference_mode()
def evaluate_ranking(
    model: UtilityMLP,
    groups: Sequence[tuple[torch.Tensor, torch.Tensor]],
    *,
    k: int = 3,
    episodes: Sequence[dict[str, Any]] | None = None,
    relevance_threshold: float = 1.0,
) -> dict[str, Any]:
    """Evaluate ranking using explicit relevance grades.

    For backwards compatibility, when no ``episodes`` are supplied the
    measured utility labels are used as ordinal relevance grades.  No sign
    threshold is applied to scores: ranking quality is judged by relative
    order only.
    """

    if episodes is None:
        model.eval()
        episodes = []
        for idx, (X, y) in enumerate(groups):
            scores = model(X).cpu().numpy()
            episodes.append(
                {
                    "episode_id": f"group_{idx}",
                    "scores": scores,
                    "relevance": y.cpu().numpy(),
                }
            )
    result = evaluate_ranking_metrics(
        episodes,
        k_values=(1, 3, 5, k),
        relevance_threshold=relevance_threshold,
    )
    out: dict[str, Any] = {
        "status": result.status.value,
        "eval_verified": result.verified,
        "issues": list(result.issues),
        "n_independent_episodes": result.n_independent_episodes,
        "per_category": result.per_category,
        "categories_evaluated": list(result.categories_evaluated),
    }
    out.update({key: value for key, value in result.metrics.items() if value is not None})
    # Stable legacy keys used by existing callers.
    out["ndcg_at_3"] = result.metrics.get("ndcg_at_3")
    out["top1_accuracy"] = result.metrics.get("top1_success")
    out["mean_regret"] = result.metrics.get("mean_regret")
    return out


def save_nnr_checkpoint(
    model: UtilityMLP,
    path: str | None = None,
    *,
    dataset_provenance: dict[str, Any] | None = None,
    split_manifest: dict[str, Any] | None = None,
    evaluation_report: dict[str, Any] | None = None,
    model_config: dict[str, Any] | None = None,
    metrics: dict[str, float] | None = None,
    overwrite: bool = False,
) -> str:
    """Save a verified NNR checkpoint and complete metadata bundle.

    Refuses to write into ``models/causaltwin_nnr_v1``, refuses to overwrite an
    existing checkpoint unless ``overwrite=True``, and refuses to write a bare
    ``{"metrics": metrics}`` metadata file that would fail ``verify_nnr_checkpoint()``.
    """

    ckpt_path = Path(path or CANDIDATE_V2_NNR_CHECKPOINT)
    if ckpt_path.parent.name == "causaltwin_nnr_v1":
        raise NNRCheckpointError(
            "refusing to modify preserved checkpoint directory models/causaltwin_nnr_v1; "
            "write to a new versioned directory (e.g. models/causaltwin_nnr_v2/utility_mlp.pt)"
        )
    if ckpt_path.exists() and not overwrite:
        raise NNRCheckpointError(
            f"refusing to overwrite existing checkpoint: {ckpt_path}"
        )
    if dataset_provenance is None or split_manifest is None or evaluation_report is None:
        raise NNRCheckpointError(
            "refusing to save NNR checkpoint without complete dataset_provenance, "
            "split_manifest, and evaluation_report; writing bare metrics-only metadata is prohibited"
        )

    eval_payload = dict(evaluation_report)
    if metrics is not None and "metrics" not in eval_payload:
        eval_payload["metrics"] = dict(metrics)

    bundle = save_verified_nnr_artifact_bundle(
        model,
        ckpt_path.parent,
        dataset_provenance=dataset_provenance,
        split_manifest=split_manifest,
        evaluation_report=eval_payload,
        model_config=model_config,
        checkpoint_filename=ckpt_path.name,
        overwrite=overwrite,
    )
    return str(bundle["checkpoint_path"])


def train_and_package_verified_nnr_v2(
    records: Sequence[Mapping[str, Any]],
    *,
    output_dir: str | Path = "models/causaltwin_nnr_v2",
    data_root: str | Path = "data/interventions",
    sources: Sequence[str] = ("validated_campaign_v2",),
    group_column: str = "ranking_group_id",
    min_episodes_per_category: int = 3,
    epochs: int = 200,
    lr: float = 1e-3,
    seed: int = 42,
    training_authorized: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """End-to-end guarded pipeline to train, evaluate on held-out test groups, and save v2 bundle."""

    if not training_authorized:
        raise NNRTrainingBlocked(
            "NNR training is not authorized; " + TRAINING_BLOCKED_STATUS
        )

    require_training_evidence(
        data_root,
        min_episodes_per_category=min_episodes_per_category,
    )
    pair_report = validate_intervention_records_for_nnr(
        records,
        min_pairs_per_category=min_episodes_per_category,
    )
    if not pair_report.passed:
        raise NNRTrainingBlocked(
            f"{TRAINING_BLOCKED_STATUS}: pair-level validation failed: "
            + "; ".join(pair_report.issues)
        )

    dataset = build_measured_ranking_groups(
        records,
        group_column=group_column,
        allow_synthetic=False,
    )
    if dataset.n_groups < 3:
        raise NNRTrainingBlocked(
            f"{TRAINING_BLOCKED_STATUS}: need >= 3 measured ranking groups, found {dataset.n_groups}"
        )

    group_records_for_split = [
        {
            "ranking_group_id": g.group_id,
            "scenario_family": g.scenario_family,
            "pair_id": g.pair_ids[0] if g.pair_ids else g.group_id,
        }
        for g in dataset.group_metadata
    ]
    split_manifest = group_aware_split(
        group_records_for_split,
        group_column="ranking_group_id",
        family_column="scenario_family",
        pair_column="pair_id",
        seed=seed,
    )
    require_sufficient_groups(split_manifest)

    group_map = {
        meta.group_id: (grp, meta)
        for grp, meta in zip(dataset.groups, dataset.group_metadata)
    }
    train_ids = split_manifest.splits.get("train", ())
    val_ids = split_manifest.splits.get("validation", ())
    test_ids = split_manifest.splits.get("test", ())

    train_groups = [group_map[gid][0] for gid in train_ids if gid in group_map]
    val_groups = [group_map[gid][0] for gid in val_ids if gid in group_map]
    test_items = [group_map[gid] for gid in test_ids if gid in group_map]

    model = UtilityMLP()
    model = train_ranker(
        model,
        train_groups,
        val_groups=val_groups,
        records=records,
        epochs=epochs,
        lr=lr,
        seed=seed,
        training_authorized=True,
        split_manifest=split_manifest,
        data_root=data_root,
        min_episodes_per_category=min_episodes_per_category,
    )

    test_episodes: list[dict[str, Any]] = []
    model.eval()
    with torch.no_grad():
        for (X_test, y_test), meta in test_items:
            scores = model(X_test).cpu().numpy()
            rel = y_test.cpu().numpy()
            # Ensure positive shifted relevance for NDCG calculation while preserving exact utility order
            rel_shifted = rel - float(np.min(rel)) + 1.0
            test_episodes.append(
                {
                    "episode_id": meta.group_id,
                    "scores": scores,
                    "relevance": rel_shifted,
                    "measured_utility": rel,
                    "feasible_mask": list(meta.feasible_mask),
                    "category": meta.categories[0] if meta.categories else "replica_scaling",
                    "features": X_test.cpu().numpy(),
                }
            )

    eval_report = evaluate_held_out_ranking(
        test_episodes,
        train_episode_ids=train_ids,
        val_episode_ids=val_ids,
        require_all_categories=False,
        require_beats_baseline=True,
        seed=seed,
    )
    if eval_report["status"] != RankingStatus.VERIFIED.value:
        raise NNRCheckpointError(
            "held-out test ranking evaluation failed verification gate: "
            + "; ".join(eval_report["issues"])
        )

    split_dict = split_manifest.to_dict()
    split_dict["dataset_hash"] = dataset.data_hash
    provenance = {
        "training_eligible": True,
        "evidence_status": "validated_campaign",
        "sources": list(sources),
        "data_hash": dataset.data_hash,
        "valid_independent_pairs": pair_report.valid_independent_pairs,
        "category_pair_counts": pair_report.category_pair_counts,
        "min_pairs_per_category": min_episodes_per_category,
    }
    return save_verified_nnr_artifact_bundle(
        model,
        output_dir,
        dataset_provenance=provenance,
        split_manifest=split_dict,
        evaluation_report=eval_report,
        model_config=getattr(model, "training_config", None),
        overwrite=overwrite,
    )


def load_nnr_checkpoint(
    path: str | None = None,
    *,
    model_factory: Any = UtilityMLP,
) -> UtilityMLP:
    """Load a fully verified checkpoint; never fall back to random weights."""

    return load_verified_nnr_checkpoint(path, model_factory=model_factory)


def build_intervention_training_groups(
    n_scenarios: int = 80,
    seed: int = 42,
    *,
    allow_synthetic: bool = False,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], list[tuple[torch.Tensor, torch.Tensor]]]:
    """Historical synthetic scenario fixture.

    The original implementation generated outcomes from hardcoded multipliers
    and used legacy names (``scale_replicas`` / ``traffic_shift``) that never
    matched the canonical enum.  It is retained *only* as an explicitly
    requested offline unit-test fixture and is never training-eligible or a
    source of causal evidence.
    """

    if not allow_synthetic:
        raise NNRTrainingBlocked(
            "synthetic scenario groups are not training evidence; "
            "pass allow_synthetic=True only for offline unit tests; "
            + TRAINING_BLOCKED_STATUS
        )
    from NNR.candidates import generate_candidates
    from NNR.features import extract_features
    from NNR.schema import METRICS, TrajectoryBundle

    rng = np.random.default_rng(seed)
    limits = {"cpu_sat": 85.0, "mem_sat": 85.0, "latency_slo": 120.0, "error_slo": 2.0}
    weights = {"lat": 1.0, "err": 1.0, "q": 0.5, "cost": 0.1, "side": 2.0}
    horizon = 12
    levels = [0.1, 0.5, 0.9]
    groups: list[tuple[torch.Tensor, torch.Tensor]] = []

    for _ in range(n_scenarios):
        base_cpu = float(rng.uniform(45.0, 92.0))
        base_mem = float(rng.uniform(40.0, 88.0))
        base_lat = float(rng.uniform(70.0, 260.0))
        base_err = float(rng.uniform(0.3, 5.0))
        base_qd = float(rng.uniform(10.0, 120.0))

        base_q = np.zeros((len(METRICS), len(levels), horizon), dtype=float)
        for m_idx, val in enumerate([base_cpu, base_mem, base_lat, base_err, base_qd]):
            base_q[m_idx, 0, :] = val * 0.9
            base_q[m_idx, 1, :] = val
            base_q[m_idx, 2, :] = val * 1.1
        baseline = TrajectoryBundle(quantiles=base_q, quantile_levels=levels, intervention=None)

        state = {
            "replicas": int(rng.integers(2, 5)),
            "max_replicas": 10,
            "rate_limit_frac": 1.0,
            "traffic_shift_frac": 0.0,
            "pool_size": int(rng.integers(20, 60)),
            "cpu_pressure": base_cpu / 100.0,
            "mem_pressure": base_mem / 100.0,
        }
        cands = generate_candidates("payment-service", state, target_service="secondary")
        feats: list[np.ndarray] = []
        utils: list[float] = []
        before = {
            "latency_p99": base_lat,
            "error_rate": base_err,
            "queue_depth": base_qd,
        }
        for iv in cands:
            # Unit-test-only heuristic effects, keyed by canonical enum.
            if iv.type is CanonicalIntervention.REPLICA_SCALING:
                lat_mult, err_mult, qd_mult, cpu_mult = 0.72, 0.75, 0.70, 0.78
            elif iv.type is CanonicalIntervention.RATE_LIMITING:
                if iv.params.get("rate_limit_frac", 1.0) < 0.7:
                    lat_mult, err_mult, qd_mult, cpu_mult = 1.15, 1.45, 1.25, 1.0
                else:
                    lat_mult, err_mult, qd_mult, cpu_mult = 0.85, 0.90, 0.82, 0.88
            elif iv.type is CanonicalIntervention.TRAFFIC_SHIFTING:
                lat_mult, err_mult, qd_mult, cpu_mult = 0.82, 0.80, 0.78, 1.0
            elif iv.type is CanonicalIntervention.PARAMETER_TUNING:
                lat_mult, err_mult, qd_mult, cpu_mult = 0.86, 0.92, 0.85, 1.0
            else:
                lat_mult, err_mult, qd_mult, cpu_mult = 1.0, 1.0, 1.0, 1.0

            after_cpu = base_cpu * cpu_mult
            after_lat = base_lat * lat_mult
            after_err = base_err * err_mult
            after_qd = base_qd * qd_mult
            cq = np.zeros_like(base_q)
            for m_idx, val in enumerate([after_cpu, base_mem, after_lat, after_err, after_qd]):
                cq[m_idx, 0, :] = val * 0.92
                cq[m_idx, 1, :] = val
                cq[m_idx, 2, :] = val * 1.08
            bundle = TrajectoryBundle(quantiles=cq, quantile_levels=levels, intervention=iv)
            feats.append(extract_features(baseline, bundle, limits))
            after = {
                "latency_p99": after_lat,
                "error_rate": after_err,
                "queue_depth": after_qd,
                "cpu": after_cpu / 100.0,
                "mem": base_mem / 100.0,
            }
            utils.append(realized_utility(before, after, iv.cost, weights))

        groups.append(
            (
                torch.tensor(np.asarray(feats), dtype=torch.float32),
                torch.tensor(np.asarray(utils), dtype=torch.float32),
            )
        )

    split = int(0.75 * len(groups))
    return groups[:split], groups[split:]


if __name__ == "__main__":
    # Training is deliberately not performed. Run regression tests instead.
    print(TRAINING_BLOCKED_STATUS)
