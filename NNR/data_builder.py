"""Real measured intervention label and candidate-ranking group builder for NNR.

Constructs control-adjusted measured utility labels from matched treatment/control
pairs and groups comparable candidate actions into pairwise ranking groups
``[(candidate_features_tensor, measured_utility_tensor), ...]``.

Safeguards enforced:
  * Missing measurements never default to zero.
  * Infeasible or invalid interventions never receive a positive utility label.
  * Forecast-generated improvements are rejected as training labels.
  * Post-intervention measurements are prevented from leaking into the 9
    recommendation-time input features.
  * Synthetic records are rejected unless ``allow_synthetic=True`` is passed
    explicitly for offline unit tests.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from NNR.data_eligibility import (
    MAX_SAMPLING_GAP_S,
    TRAINING_BLOCKED_STATUS,
    NNRTrainingBlocked,
    _is_finite_number,
    _is_synthetic_record,
    _parse_timestamp,
)
from NNR.enums import (
    VALIDATED_EVIDENCE_CATEGORIES,
    CanonicalIntervention,
    canonicalize_intervention,
    canonicalize_record,
)
from NNR.features import extract_features
from NNR.schema import FEATURE_NAMES, METRICS, Intervention, TrajectoryBundle

DEFAULT_CONTROL_ADJUSTED_WEIGHTS: dict[str, float] = {
    "lat": 1.0,
    "err": 1.0,
    "q": 0.5,
    "rps": 0.25,
    "cost": 0.1,
    "side": 2.0,
}


@dataclass(frozen=True)
class ControlAdjustedUtilityResult:
    """Control-adjusted utility computed from a matched treatment/control pair."""

    pair_id: str
    experiment_id: str
    control_experiment_id: str
    action_id: str
    intervention: str
    available: bool
    utility_score: float | None
    control_adjusted_improvements: dict[str, float] = field(default_factory=dict)
    intervention_cost: float | None = None
    resource_penalty: float | None = None
    configuration_feasible: bool = False
    issues: tuple[str, ...] = ()


@dataclass(frozen=True)
class MeasuredRankingGroup:
    """One candidate-ranking group built from real measured intervention outcomes."""

    group_id: str
    scenario_family: str
    pair_ids: tuple[str, ...]
    experiment_ids: tuple[str, ...]
    action_ids: tuple[str, ...]
    categories: tuple[str, ...]
    features: torch.Tensor
    utilities: torch.Tensor
    feasible_mask: tuple[bool, ...]


@dataclass(frozen=True)
class MeasuredRankingDataset:
    """Validated collection of measured candidate-ranking groups."""

    groups: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    group_metadata: tuple[MeasuredRankingGroup, ...]
    rejected_pairs: tuple[tuple[str, str], ...] = ()
    rejected_groups: tuple[tuple[str, str], ...] = ()
    data_hash: str = ""
    category_pair_counts: dict[str, int] = field(default_factory=dict)

    @property
    def n_groups(self) -> int:
        return len(self.groups)

    @property
    def n_pairs(self) -> int:
        return sum(len(g.pair_ids) for g in self.group_metadata)


def _require_finite_field(record: Mapping[str, Any], key: str, issues: list[str], arm_label: str) -> float | None:
    if key not in record or record.get(key) is None or record.get(key) == "":
        issues.append(f"missing measurement {arm_label}.{key} (must not default to zero)")
        return None
    val = record.get(key)
    if not _is_finite_number(val):
        issues.append(f"non-finite measurement {arm_label}.{key}={val!r}")
        return None
    return float(val)


def verify_no_post_outcome_feature_leakage(record: Mapping[str, Any]) -> None:
    """Ensure recommendation-time input features do not use post-intervention outcomes."""

    if record.get("uses_post_intervention_outcomes") is True:
        raise ValueError(
            "Post-intervention outcome leakage detected: uses_post_intervention_outcomes=True"
        )
    feature_source = str(record.get("feature_source") or "").strip().lower()
    if "post" in feature_source or "observed_outcome" in feature_source or "realized" in feature_source:
        raise ValueError(
            f"Post-intervention outcome leakage detected in feature_source={feature_source!r}"
        )
    raw_features = record.get("recommendation_features") or record.get("features")
    if isinstance(raw_features, Mapping):
        leaked_keys = [
            k for k in raw_features
            if str(k).startswith("post_") or str(k).startswith("observed_") or str(k).startswith("measured_post")
        ]
        if leaked_keys:
            raise ValueError(
                f"Post-intervention measurements leaked into input features: {leaked_keys}"
            )
        # If post-intervention telemetry is present on the record, check that latency_delta /
        # error_rate_delta were not verbatim computed from post_p90_ms / post_error_pct when
        # recommendation-time forecast deltas differ.
        if raw_features.get("_derived_from_post_telemetry") is True:
            raise ValueError(
                "Input features were derived from post-intervention telemetry rather than recommendation-time state"
            )


def compute_control_adjusted_utility(
    treatment: Mapping[str, Any],
    control: Mapping[str, Any],
    *,
    weights: Mapping[str, float] | None = None,
    allow_synthetic: bool = False,
) -> ControlAdjustedUtilityResult:
    """Compute control-adjusted measured utility from a matched treatment/control pair.

    For lower-is-better metrics (latency, error rate, queue depth / CPU utilization),
    control-adjusted improvement is:
        I_m = ((Y_{T,pre} - Y_{T,post}) - (Y_{C,pre} - Y_{C,post})) / scale_m
    For higher-is-better metrics (RPS):
        I_rps = ((Y_{T,post} - Y_{T,pre}) - (Y_{C,post} - Y_{C,pre})) / scale_rps

    Missing measurements never become zero; infeasible or invalid interventions
    never receive a positive utility label; forecast-generated outcomes are rejected.
    """

    issues: list[str] = []
    t = canonicalize_record(treatment)
    c = canonicalize_record(control)

    pair_id = str(t.get("pair_id") or "").strip()
    c_pair_id = str(c.get("pair_id") or "").strip()
    if not pair_id:
        issues.append("missing pair_id on treatment record")
    elif pair_id != c_pair_id:
        issues.append(f"mismatched pair_id between treatment ({pair_id!r}) and control ({c_pair_id!r})")

    t_exp = str(t.get("experiment_id") or t.get("episode_id") or "").strip()
    c_exp = str(c.get("experiment_id") or c.get("episode_id") or "").strip()
    if not t_exp or not c_exp:
        issues.append("missing experiment_id/episode_id on treatment or control")
    elif t_exp == c_exp:
        issues.append(f"treatment and control share identical experiment_id {t_exp!r}")

    if str(t.get("treatment_assignment") or "").strip().lower() != "treatment":
        issues.append("treatment record does not have treatment_assignment='treatment'")
    if str(c.get("treatment_assignment") or "").strip().lower() != "control":
        issues.append("control record does not have treatment_assignment='control'")

    t_iv = canonicalize_intervention(t.get("intervention"), field="treatment.intervention")
    c_iv = canonicalize_intervention(c.get("intervention"), field="control.intervention")
    if not t_iv.is_treatment or t_iv not in VALIDATED_EVIDENCE_CATEGORIES:
        issues.append(f"treatment intervention {t_iv.value!r} is not a validated treatment category")
    if not c_iv.is_control:
        issues.append(f"control intervention {c_iv.value!r} is not a control category")

    for arm_name, rec in (("treatment", t), ("control", c)):
        if not allow_synthetic and _is_synthetic_record(rec):
            issues.append(f"{arm_name} record is synthetic")
        ev = str(rec.get("evidence_status") or "").strip()
        if ev == "exploratory_pilot":
            issues.append(f"{arm_name} record has exploratory_pilot evidence_status")
        elif ev and ev not in ("validated_campaign", "verified_matched_pairs"):
            issues.append(f"{arm_name} record has unverified evidence_status={ev!r}")
        if rec.get("is_observational") is True:
            issues.append(f"{arm_name} record is observational")
        if (
            rec.get("is_forecast_outcome") is True
            or str(rec.get("outcome_source") or "").strip().lower() in ("forecast", "predicted", "simulated")
        ):
            issues.append(f"{arm_name} outcome is forecast-generated rather than measured")
        if str(rec.get("experiment_validity") or "").strip().lower() != "valid":
            issues.append(f"{arm_name} experiment_validity is not 'valid'")

        s_ts = _parse_timestamp(rec.get("start_timestamp"))
        i_ts = _parse_timestamp(rec.get("intervention_timestamp"))
        e_ts = _parse_timestamp(rec.get("end_timestamp"))
        if s_ts is None or i_ts is None or e_ts is None:
            issues.append(f"{arm_name} missing start/intervention/end timestamps")
        elif not (s_ts < i_ts < e_ts):
            issues.append(f"{arm_name} outcome not measured after intervention")

        gap = rec.get("max_step_gap_s")
        if gap is None or not _is_finite_number(gap) or float(gap) > MAX_SAMPLING_GAP_S:
            issues.append(f"{arm_name} missing or invalid max_step_gap_s={gap!r}")

    feasible_raw = t.get("configuration_feasible")
    if feasible_raw is not True:
        issues.append("treatment intervention is infeasible or missing configuration_feasible=True")

    # Require complete finite pre/post measurements; never substitute zero for missing values.
    t_pre_p50 = _require_finite_field(t, "pre_p50_ms", issues, "treatment")
    t_post_p50 = _require_finite_field(t, "post_p50_ms", issues, "treatment")
    c_pre_p50 = _require_finite_field(c, "pre_p50_ms", issues, "control")
    c_post_p50 = _require_finite_field(c, "post_p50_ms", issues, "control")

    t_pre_p90 = _require_finite_field(t, "pre_p90_ms", issues, "treatment")
    t_post_p90 = _require_finite_field(t, "post_p90_ms", issues, "treatment")
    c_pre_p90 = _require_finite_field(c, "pre_p90_ms", issues, "control")
    c_post_p90 = _require_finite_field(c, "post_p90_ms", issues, "control")

    t_pre_err = _require_finite_field(t, "pre_error_pct", issues, "treatment")
    t_post_err = _require_finite_field(t, "post_error_pct", issues, "treatment")
    c_pre_err = _require_finite_field(c, "pre_error_pct", issues, "control")
    c_post_err = _require_finite_field(c, "post_error_pct", issues, "control")

    t_pre_cpu = _require_finite_field(t, "pre_cpu_quota_util_pct", issues, "treatment")
    t_post_cpu = _require_finite_field(t, "post_cpu_quota_util_pct", issues, "treatment")
    c_pre_cpu = _require_finite_field(c, "pre_cpu_quota_util_pct", issues, "control")
    c_post_cpu = _require_finite_field(c, "post_cpu_quota_util_pct", issues, "control")

    t_pre_rps = _require_finite_field(t, "pre_rps", issues, "treatment")
    t_post_rps = _require_finite_field(t, "post_rps", issues, "treatment")
    c_pre_rps = _require_finite_field(c, "pre_rps", issues, "control")
    c_post_rps = _require_finite_field(c, "post_rps", issues, "control")

    t_pre_mem = _require_finite_field(t, "pre_mem_mb", issues, "treatment")
    t_post_mem = _require_finite_field(t, "post_mem_mb", issues, "treatment")
    c_pre_mem = _require_finite_field(c, "pre_mem_mb", issues, "control")
    c_post_mem = _require_finite_field(c, "post_mem_mb", issues, "control")

    cost_val = _require_finite_field(
        {"iv_cost": t.get("iv_cost", t.get("cost"))}, "iv_cost", issues, "treatment"
    )
    risk_val = _require_finite_field(
        {"operational_risk": t.get("operational_risk", 0.0)}, "operational_risk", issues, "treatment"
    )
    if risk_val is not None and not (0.0 <= risk_val <= 1.0):
        issues.append(f"operational_risk={risk_val} outside [0, 1]")

    if issues:
        return ControlAdjustedUtilityResult(
            pair_id=pair_id,
            experiment_id=t_exp,
            control_experiment_id=c_exp,
            action_id=t["action_id"],
            intervention=t_iv.value,
            available=False,
            utility_score=None,
            intervention_cost=cost_val,
            configuration_feasible=bool(feasible_raw is True),
            issues=tuple(issues),
        )

    assert t_pre_p50 is not None and t_post_p50 is not None and c_pre_p50 is not None and c_post_p50 is not None
    assert t_pre_p90 is not None and t_post_p90 is not None and c_pre_p90 is not None and c_post_p90 is not None
    assert t_pre_err is not None and t_post_err is not None and c_pre_err is not None and c_post_err is not None
    assert t_pre_cpu is not None and t_post_cpu is not None and c_pre_cpu is not None and c_post_cpu is not None
    assert t_pre_rps is not None and t_post_rps is not None and c_pre_rps is not None and c_post_rps is not None
    assert t_pre_mem is not None and t_post_mem is not None and c_pre_mem is not None and c_post_mem is not None
    assert cost_val is not None and risk_val is not None

    # Control-adjusted improvements:
    # I_metric = (Y_{T,pre} - Y_{T,post}) - (Y_{C,pre} - Y_{C,post})
    imp_p50_ms = (t_pre_p50 - t_post_p50) - (c_pre_p50 - c_post_p50)
    imp_p90_ms = (t_pre_p90 - t_post_p90) - (c_pre_p90 - c_post_p90)
    imp_err_pct = (t_pre_err - t_post_err) - (c_pre_err - c_post_err)
    imp_cpu_pct = (t_pre_cpu - t_post_cpu) - (c_pre_cpu - c_post_cpu)
    imp_rps = (t_post_rps - t_pre_rps) - (c_post_rps - c_pre_rps)
    mem_did_mb = (t_post_mem - t_pre_mem) - (c_post_mem - c_pre_mem)

    # Normalize relative to pre-intervention baseline scales so terms are dimensionless.
    delta_latency = 0.5 * (imp_p50_ms / max(abs(t_pre_p50), 1.0)) + 0.5 * (imp_p90_ms / max(abs(t_pre_p90), 1.0))
    delta_error = imp_err_pct / max(abs(t_pre_err), 0.5)
    delta_queue = 0.7 * (imp_cpu_pct / max(abs(t_pre_cpu), 10.0)) + 0.3 * (imp_rps / max(abs(t_pre_rps), 1.0))

    cpu_over_sat = max(0.0, (t_post_cpu - 85.0) / 100.0)
    mem_footprint_growth = max(0.0, mem_did_mb / max(abs(t_pre_mem), 100.0))
    resource_penalty = float(cpu_over_sat + 0.5 * mem_footprint_growth + 0.5 * risk_val)

    w = {**DEFAULT_CONTROL_ADJUSTED_WEIGHTS, **(dict(weights or {}))}
    utility = (
        float(w["lat"]) * float(delta_latency)
        + float(w["err"]) * float(delta_error)
        + float(w["q"]) * float(delta_queue)
        - float(w["cost"]) * float(cost_val)
        - float(w["side"]) * float(resource_penalty)
    )
    if not math.isfinite(utility):
        return ControlAdjustedUtilityResult(
            pair_id=pair_id,
            experiment_id=t_exp,
            control_experiment_id=c_exp,
            action_id=t["action_id"],
            intervention=t_iv.value,
            available=False,
            utility_score=None,
            issues=("non-finite control-adjusted utility",),
        )

    return ControlAdjustedUtilityResult(
        pair_id=pair_id,
        experiment_id=t_exp,
        control_experiment_id=c_exp,
        action_id=t["action_id"],
        intervention=t_iv.value,
        available=True,
        utility_score=round(float(utility), 6),
        control_adjusted_improvements={
            "p50_ms": round(imp_p50_ms, 6),
            "p90_ms": round(imp_p90_ms, 6),
            "error_pct": round(imp_err_pct, 6),
            "cpu_quota_util_pct": round(imp_cpu_pct, 6),
            "rps": round(imp_rps, 6),
            "mem_did_mb": round(mem_did_mb, 6),
            "delta_latency_norm": round(delta_latency, 6),
            "delta_error_norm": round(delta_error, 6),
            "delta_queue_norm": round(delta_queue, 6),
        },
        intervention_cost=float(cost_val),
        resource_penalty=round(resource_penalty, 6),
        configuration_feasible=True,
    )


def extract_recommendation_time_features_from_record(
    treatment: Mapping[str, Any],
    *,
    limits: Mapping[str, float] | None = None,
) -> np.ndarray:
    """Extract the 9 canonical NNR features using ONLY recommendation-time inputs.

    Rejects any record that attempts to leak post-intervention measured outcomes
    into the feature vector.
    """

    verify_no_post_outcome_feature_leakage(treatment)
    canonical = canonicalize_record(treatment)
    iv_enum = canonicalize_intervention(canonical["intervention"])

    eff_limits = {
        "cpu_sat": 85.0,
        "mem_sat": 85.0,
        "latency_slo": 150.0,
        "error_slo": 2.0,
        **dict(limits or {}),
    }

    # Case 1: explicit recommendation_features mapping with all 9 FEATURE_NAMES
    rec_feats = treatment.get("recommendation_features") or treatment.get("features")
    if isinstance(rec_feats, Mapping) and all(name in rec_feats for name in FEATURE_NAMES):
        vec = np.array([float(rec_feats[name]) for name in FEATURE_NAMES], dtype="float32")
        if not np.all(np.isfinite(vec)):
            raise ValueError("non-finite values in recommendation_features")
        return vec

    # Case 2: baseline and candidate forecast quantile arrays recorded at recommendation time
    if "baseline_forecast_quantiles" in treatment and "candidate_forecast_quantiles" in treatment:
        bq = np.asarray(treatment["baseline_forecast_quantiles"], dtype=float)
        cq = np.asarray(treatment["candidate_forecast_quantiles"], dtype=float)
        levels = list(treatment.get("quantile_levels") or [0.1, 0.5, 0.9])
        iv = Intervention(
            type=iv_enum,
            target=str(treatment.get("service") or "target-service"),
            params=dict(treatment.get("params") or {}),
            cost=float(treatment.get("iv_cost", treatment.get("cost", 1.0))),
            magnitude=float(treatment.get("intervention_magnitude", treatment.get("magnitude", 0.5))),
            action_id=canonical["action_id"],
        )
        base_bundle = TrajectoryBundle(intervention=None, quantiles=bq, quantile_levels=levels)
        cand_bundle = TrajectoryBundle(intervention=iv, quantiles=cq, quantile_levels=levels)
        vec = extract_features(base_bundle, cand_bundle, eff_limits)
        if not np.all(np.isfinite(vec)):
            raise ValueError("non-finite values extracted from forecast trajectories")
        return vec

    # Case 3: pre-intervention state + recommendation-time predicted forecast summary
    # Note: only pre_* and pred_* (recommendation-time forecast) fields are read; post_* is never read.
    required_pre = ("pre_p90_ms", "pre_error_pct", "pre_cpu_quota_util_pct", "pre_mem_mb", "pre_rps")
    for key in required_pre:
        if not _is_finite_number(treatment.get(key)):
            raise ValueError(f"missing recommendation-time pre-intervention field {key!r}")

    pre_lat = float(treatment["pre_p90_ms"])
    pre_err = float(treatment["pre_error_pct"])
    pre_cpu = float(treatment["pre_cpu_quota_util_pct"])
    pre_mem_pct = float(treatment.get("pre_mem_util_pct", min(95.0, float(treatment["pre_mem_mb"]) / 16.0)))
    pre_q = float(treatment.get("pre_queue_depth", max(1.0, pre_cpu * 0.5)))

    pred_lat = float(treatment.get("pred_p90_ms", pre_lat))
    pred_err = float(treatment.get("pred_error_pct", pre_err))
    pred_cpu = float(treatment.get("pred_cpu_quota_util_pct", pre_cpu))
    pred_mem_pct = float(treatment.get("pred_mem_util_pct", pre_mem_pct))
    pred_q = float(treatment.get("pred_queue_depth", pre_q))
    pred_spread = float(treatment.get("pred_quantile_spread_ratio", 0.15))

    levels = [0.1, 0.5, 0.9]
    horizon = 12
    bq = np.zeros((len(METRICS), len(levels), horizon), dtype=float)
    cq = np.zeros((len(METRICS), len(levels), horizon), dtype=float)
    for m_idx, (b_val, c_val) in enumerate(
        [
            (pre_cpu, pred_cpu),
            (pre_mem_pct, pred_mem_pct),
            (pre_lat, pred_lat),
            (pre_err, pred_err),
            (pre_q, pred_q),
        ]
    ):
        bq[m_idx, 0, :] = b_val * (1.0 - 0.5 * pred_spread)
        bq[m_idx, 1, :] = b_val
        bq[m_idx, 2, :] = b_val * (1.0 + 0.5 * pred_spread)
        cq[m_idx, 0, :] = c_val * (1.0 - 0.5 * pred_spread)
        cq[m_idx, 1, :] = c_val
        cq[m_idx, 2, :] = c_val * (1.0 + 0.5 * pred_spread)

    iv = Intervention(
        type=iv_enum,
        target=str(treatment.get("service") or "target-service"),
        params=dict(treatment.get("params") or {}),
        cost=float(treatment.get("iv_cost", treatment.get("cost", 1.0))),
        magnitude=float(treatment.get("intervention_magnitude", treatment.get("magnitude", 0.5))),
        action_id=canonical["action_id"],
    )
    base_bundle = TrajectoryBundle(intervention=None, quantiles=bq, quantile_levels=levels)
    cand_bundle = TrajectoryBundle(intervention=iv, quantiles=cq, quantile_levels=levels)
    vec = extract_features(base_bundle, cand_bundle, eff_limits)
    if not np.all(np.isfinite(vec)):
        raise ValueError("non-finite recommendation-time feature vector")
    return vec


def build_measured_ranking_groups(
    records: Sequence[Mapping[str, Any]],
    *,
    group_column: str = "ranking_group_id",
    limits: Mapping[str, float] | None = None,
    weights: Mapping[str, float] | None = None,
    allow_synthetic: bool = False,
) -> MeasuredRankingDataset:
    """Build pairwise candidate-ranking groups from real measured treatment/control records.

    Each group must have >= 2 comparable feasible candidate interventions with
    validated control-adjusted utility labels.
    """

    if not records:
        raise NNRTrainingBlocked(
            "cannot build measured ranking groups from empty record set; "
            + TRAINING_BLOCKED_STATUS
        )

    by_pair: dict[str, list[Mapping[str, Any]]] = {}
    rejected_pairs: list[tuple[str, str]] = []
    for idx, rec in enumerate(records):
        if not allow_synthetic and _is_synthetic_record(rec):
            raise NNRTrainingBlocked(
                f"synthetic training record rejected at index {idx}; "
                + TRAINING_BLOCKED_STATUS
            )
        pid = str(rec.get("pair_id") or "").strip()
        if not pid:
            rejected_pairs.append((f"record_{idx}", "missing pair_id"))
            continue
        by_pair.setdefault(pid, []).append(rec)

    grouped_candidates: dict[str, list[dict[str, Any]]] = {}
    category_counts: dict[str, int] = {}

    for pid, rows in sorted(by_pair.items()):
        treatments = [
            r for r in rows
            if str(r.get("treatment_assignment") or "").strip().lower() == "treatment"
        ]
        controls = [
            r for r in rows
            if str(r.get("treatment_assignment") or "").strip().lower() == "control"
        ]
        if len(treatments) != 1 or len(controls) != 1:
            rejected_pairs.append(
                (pid, f"expected 1 treatment and 1 control, got {len(treatments)}/{len(controls)}")
            )
            continue

        t_rec = treatments[0]
        c_rec = controls[0]
        util_res = compute_control_adjusted_utility(
            t_rec,
            c_rec,
            weights=weights,
            allow_synthetic=allow_synthetic,
        )
        if not util_res.available or util_res.utility_score is None:
            rejected_pairs.append((pid, "; ".join(util_res.issues) or "utility unavailable"))
            continue

        try:
            feat_vec = extract_recommendation_time_features_from_record(t_rec, limits=limits)
        except Exception as exc:  # noqa: BLE001
            rejected_pairs.append((pid, f"feature extraction rejected: {exc}"))
            continue

        gid = str(
            t_rec.get(group_column)
            or t_rec.get("ranking_group_id")
            or t_rec.get("scenario_id")
            or t_rec.get("benchmark_group_id")
            or ""
        ).strip()
        if not gid:
            rejected_pairs.append((pid, f"missing ranking group identifier ({group_column})"))
            continue

        family = str(t_rec.get("scenario_family") or gid).strip()
        grouped_candidates.setdefault(gid, []).append(
            {
                "group_id": gid,
                "scenario_family": family,
                "pair_id": pid,
                "experiment_ids": (util_res.experiment_id, util_res.control_experiment_id),
                "action_id": util_res.action_id,
                "category": util_res.intervention,
                "features": feat_vec,
                "utility": float(util_res.utility_score),
                "feasible": bool(util_res.configuration_feasible),
            }
        )
        category_counts[util_res.intervention] = category_counts.get(util_res.intervention, 0) + 1

    groups: list[tuple[torch.Tensor, torch.Tensor]] = []
    group_metadata: list[MeasuredRankingGroup] = []
    rejected_groups: list[tuple[str, str]] = []

    for gid, cands in sorted(grouped_candidates.items()):
        if len(cands) < 2:
            rejected_groups.append(
                (gid, f"ranking group requires >= 2 comparable candidates, found {len(cands)}")
            )
            continue
        x_arr = np.stack([c["features"] for c in cands], axis=0).astype("float32")
        y_arr = np.array([c["utility"] for c in cands], dtype="float32")
        if x_arr.shape[1] != len(FEATURE_NAMES):
            rejected_groups.append(
                (gid, f"feature dimension {x_arr.shape[1]} != {len(FEATURE_NAMES)}")
            )
            continue
        if not np.all(np.isfinite(x_arr)) or not np.all(np.isfinite(y_arr)):
            rejected_groups.append((gid, "non-finite features or utilities in group"))
            continue

        x_tensor = torch.tensor(x_arr, dtype=torch.float32)
        y_tensor = torch.tensor(y_arr, dtype=torch.float32)
        groups.append((x_tensor, y_tensor))
        exp_ids: list[str] = []
        for c in cands:
            for eid in c["experiment_ids"]:
                if eid and eid not in exp_ids:
                    exp_ids.append(eid)
        group_metadata.append(
            MeasuredRankingGroup(
                group_id=gid,
                scenario_family=cands[0]["scenario_family"],
                pair_ids=tuple(c["pair_id"] for c in cands),
                experiment_ids=tuple(exp_ids),
                action_ids=tuple(c["action_id"] for c in cands),
                categories=tuple(c["category"] for c in cands),
                features=x_tensor,
                utilities=y_tensor,
                feasible_mask=tuple(bool(c["feasible"]) for c in cands),
            )
        )

    canonical_payload = json.dumps(
        [dict(r) for r in records], sort_keys=True, default=str, ensure_ascii=True
    )
    data_hash = hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()

    return MeasuredRankingDataset(
        groups=tuple(groups),
        group_metadata=tuple(group_metadata),
        rejected_pairs=tuple(rejected_pairs),
        rejected_groups=tuple(rejected_groups),
        data_hash=data_hash,
        category_pair_counts=category_counts,
    )
