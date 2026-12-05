"""Step 7: Held-out evaluation comparing Baseline-only, Mechanistic-only, and Hybrid residual models."""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

import numpy as np

from chronous.counterfactual_dataset import CANONICAL_PAIR_METRICS, InterventionPairObservation
from chronous.counterfactual_targets import compute_residual_training_targets


def validate_grouped_pair_splits(
    train_pairs: Sequence[InterventionPairObservation | Mapping[str, Any]],
    val_pairs: Sequence[InterventionPairObservation | Mapping[str, Any]],
    test_pairs: Sequence[InterventionPairObservation | Mapping[str, Any]],
) -> dict[str, Any]:
    """Verify group-based train, validation, and test splits keep entire intervention pairs disjoint."""
    tr = [InterventionPairObservation.from_mapping(p) for p in train_pairs]
    va = [InterventionPairObservation.from_mapping(p) for p in val_pairs]
    te = [InterventionPairObservation.from_mapping(p) for p in test_pairs]

    issues: list[str] = []
    if len(tr) == 0:
        issues.append("empty_train_split")
    if len(te) == 0:
        issues.append("empty_test_split")

    def _ids(items: Sequence[InterventionPairObservation]) -> tuple[set[str], set[str], set[str]]:
        p_ids = {p.pair_id for p in items if p.pair_id}
        ep_ids = {p.treatment_episode_id for p in items if p.treatment_episode_id} | {
            p.control_episode_id for p in items if p.control_episode_id
        }
        base_ids = {p.base_experiment_id for p in items if p.base_experiment_id}
        return p_ids, ep_ids, base_ids

    # Also check within-split duplicates
    for split_name, items in (("train", tr), ("val", va), ("test", te)):
        seen_p: set[str] = set()
        for p in items:
            if p.pair_id in seen_p:
                issues.append(f"duplicate_pair_id_within_{split_name}:{p.pair_id}")
            seen_p.add(p.pair_id)

    tr_p, tr_ep, tr_base = _ids(tr)
    va_p, va_ep, va_base = _ids(va)
    te_p, te_ep, te_base = _ids(te)

    overlap_tr_te_p = sorted(tr_p & te_p)
    overlap_tr_va_p = sorted(tr_p & va_p)
    overlap_va_te_p = sorted(va_p & te_p)
    if overlap_tr_te_p:
        issues.append(f"pair_id_leakage_train_test:{','.join(overlap_tr_te_p)}")
    if overlap_tr_va_p:
        issues.append(f"pair_id_leakage_train_val:{','.join(overlap_tr_va_p)}")
    if overlap_va_te_p:
        issues.append(f"pair_id_leakage_val_test:{','.join(overlap_va_te_p)}")

    overlap_tr_te_ep = sorted(tr_ep & te_ep)
    overlap_tr_va_ep = sorted(tr_ep & va_ep)
    overlap_va_te_ep = sorted(va_ep & te_ep)
    if overlap_tr_te_ep:
        issues.append(f"episode_id_leakage_train_test:{','.join(overlap_tr_te_ep)}")
    if overlap_tr_va_ep:
        issues.append(f"episode_id_leakage_train_val:{','.join(overlap_tr_va_ep)}")
    if overlap_va_te_ep:
        issues.append(f"episode_id_leakage_val_test:{','.join(overlap_va_te_ep)}")

    overlap_base = sorted((tr_base & te_base) | (tr_base & va_base) | (va_base & te_base))
    if overlap_base:
        issues.append(f"base_experiment_leakage_across_splits:{','.join(overlap_base)}")

    return {
        "passed": len(issues) == 0,
        "issues": issues,
        "train_pair_ids": sorted(tr_p),
        "val_pair_ids": sorted(va_p),
        "test_pair_ids": sorted(te_p),
        "counts": {"train": len(tr), "val": len(va), "test": len(te)},
    }


def split_intervention_pairs_grouped(
    pairs: Sequence[InterventionPairObservation | Mapping[str, Any]],
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Split independent intervention pairs into disjoint train, validation, and test sets.

    Stratifies across intervention_type when possible so held-out evaluation covers all
    supported intervention categories without leaking observations from the same pair.
    """
    parsed = [InterventionPairObservation.from_mapping(p) for p in pairs]
    rng = np.random.default_rng(seed)

    by_cat: dict[str, list[InterventionPairObservation]] = {}
    for p in parsed:
        by_cat.setdefault(p.intervention_type, []).append(p)

    train_list: list[InterventionPairObservation] = []
    val_list: list[InterventionPairObservation] = []
    test_list: list[InterventionPairObservation] = []

    for cat in sorted(by_cat.keys()):
        items = list(by_cat[cat])
        order = rng.permutation(len(items))
        shuffled = [items[int(i)] for i in order]
        n = len(shuffled)
        if n >= 3:
            test_list.append(shuffled[0])
            val_list.append(shuffled[1])
            train_list.extend(shuffled[2:])
        elif n == 2:
            test_list.append(shuffled[0])
            train_list.append(shuffled[1])
        elif n == 1:
            train_list.append(shuffled[0])

    # Ensure at least 2 training pairs if total >= 3
    if len(train_list) < 2 and len(val_list) > 1:
        train_list.append(val_list.pop())

    audit = validate_grouped_pair_splits(train_list, val_list, test_list)
    return {
        "train_pairs": train_list,
        "val_pairs": val_list,
        "test_pairs": test_list,
        "split_audit": audit,
    }


def _sign_with_deadband(val: float, deadband: float = 1e-4) -> int:
    if val > deadband:
        return 1
    if val < -deadband:
        return -1
    return 0


def evaluate_counterfactual_residual_models(
    test_pairs: Sequence[InterventionPairObservation | Mapping[str, Any]],
    residual_model: Any,
    *,
    mem_effect_fn: Callable[..., float] | None = None,
    error_effect_fn: Callable[..., float] | None = None,
    service_name: str | None = None,
    metrics: Sequence[str] = CANONICAL_PAIR_METRICS,
) -> dict[str, Any]:
    """Compare Baseline-only, Mechanistic-only, and Hybrid models on held-out independent pairs.

    Approaches compared:
    1. Baseline only: Y^(0) (predicted intervention effect = 0.0)
    2. Mechanistic only: Y^(0) + Delta_Y_mechanistic
    3. Hybrid: Y^(0) + Delta_Y_mechanistic + tau_hat_residual
    """
    parsed = [InterventionPairObservation.from_mapping(p) for p in test_pairs]
    if not parsed:
        return {
            "evaluated_pair_count": 0,
            "beats_mechanistic_only": False,
            "eligible_for_activation": False,
            "issues": ["no_held_out_test_pairs"],
        }

    records = [
        compute_residual_training_targets(
            p,
            mem_effect_fn=mem_effect_fn,
            error_effect_fn=error_effect_fn,
            service_name=service_name,
            metrics=metrics,
        )
        for p in parsed
    ]

    per_metric_report: dict[str, dict[str, Any]] = {}
    per_category_accum: dict[str, dict[str, list[float]]] = {}

    all_base_abs_err: list[float] = []
    all_base_sq_err: list[float] = []
    all_base_dir: list[float] = []

    all_mech_abs_err: list[float] = []
    all_mech_sq_err: list[float] = []
    all_mech_dir: list[float] = []

    all_hyb_abs_err: list[float] = []
    all_hyb_sq_err: list[float] = []
    all_hyb_dir: list[float] = []

    all_res_abs_err: list[float] = []
    all_res_sq_err: list[float] = []
    all_cov_hits: list[float] = []

    for metric in metrics:
        m_base_abs: list[float] = []
        m_base_sq: list[float] = []
        m_base_dir: list[float] = []

        m_mech_abs: list[float] = []
        m_mech_sq: list[float] = []
        m_mech_dir: list[float] = []

        m_hyb_abs: list[float] = []
        m_hyb_sq: list[float] = []
        m_hyb_dir: list[float] = []

        m_res_abs: list[float] = []
        m_res_sq: list[float] = []
        m_cov: list[float] = []

        for pair, rec in zip(parsed, records):
            tau_act = rec["tau_actual"].get(metric)
            mech_d = rec["mechanistic_delta"].get(metric)
            res_target = rec["tau_residual_target"].get(metric)

            if tau_act is None or mech_d is None or res_target is None:
                continue

            if hasattr(residual_model, "predict_residual_with_status"):
                res_status = residual_model.predict_residual_with_status(rec["features"])
                if res_status["metric_status"].get(metric) == "unavailable_unsupported_target_metric":
                    continue
                pred_res = float(res_status["residual"].get(metric, 0.0))
                q10_res = res_status["interval_q10"].get(metric)
                q90_res = res_status["interval_q90"].get(metric)
            else:
                pred_res = float(residual_model.predict_residual(rec["features"]).get(metric, 0.0))
                q10_res = pred_res - 2.0
                q90_res = pred_res + 2.0

            act_eff = float(tau_act)
            mech_eff = float(mech_d)
            hyb_eff = mech_eff + pred_res
            true_res = float(res_target)

            # 1. Baseline-only (effect = 0.0)
            b_err = abs(act_eff - 0.0)
            m_base_abs.append(b_err)
            m_base_sq.append(b_err ** 2)
            m_base_dir.append(1.0 if _sign_with_deadband(act_eff) == 0 else 0.0)

            # 2. Mechanistic-only (effect = mech_eff)
            me_err = abs(act_eff - mech_eff)
            m_mech_abs.append(me_err)
            m_mech_sq.append(me_err ** 2)
            m_mech_dir.append(1.0 if _sign_with_deadband(act_eff) == _sign_with_deadband(mech_eff) else 0.0)

            # 3. Hybrid (effect = mech_eff + pred_res)
            hy_err = abs(act_eff - hyb_eff)
            m_hyb_abs.append(hy_err)
            m_hyb_sq.append(hy_err ** 2)
            m_hyb_dir.append(1.0 if _sign_with_deadband(act_eff) == _sign_with_deadband(hyb_eff) else 0.0)

            # Residual error (true_res - pred_res == act_eff - hyb_eff)
            r_err = abs(true_res - pred_res)
            m_res_abs.append(r_err)
            m_res_sq.append(r_err ** 2)

            if q10_res is not None and q90_res is not None:
                lo = min(float(q10_res), float(q90_res))
                hi = max(float(q10_res), float(q90_res))
                m_cov.append(1.0 if (lo <= true_res <= hi) else 0.0)

            cat_bucket = per_category_accum.setdefault(
                pair.intervention_type,
                {"base_abs": [], "mech_abs": [], "hyb_abs": [], "mech_dir": [], "hyb_dir": [], "pairs": set()},  # type: ignore[dict-item]
            )
            cat_bucket["base_abs"].append(b_err)
            cat_bucket["mech_abs"].append(me_err)
            cat_bucket["hyb_abs"].append(hy_err)
            cat_bucket["mech_dir"].append(m_mech_dir[-1])
            cat_bucket["hyb_dir"].append(m_hyb_dir[-1])
            cat_bucket["pairs"].add(pair.pair_id)  # type: ignore[attr-defined]

        if not m_hyb_abs:
            per_metric_report[metric] = {
                "status": "unavailable",
                "sample_count": 0,
            }
            continue

        all_base_abs_err.extend(m_base_abs)
        all_base_sq_err.extend(m_base_sq)
        all_base_dir.extend(m_base_dir)

        all_mech_abs_err.extend(m_mech_abs)
        all_mech_sq_err.extend(m_mech_sq)
        all_mech_dir.extend(m_mech_dir)

        all_hyb_abs_err.extend(m_hyb_abs)
        all_hyb_sq_err.extend(m_hyb_sq)
        all_hyb_dir.extend(m_hyb_dir)

        all_res_abs_err.extend(m_res_abs)
        all_res_sq_err.extend(m_res_sq)
        all_cov_hits.extend(m_cov)

        mech_mae_m = float(np.mean(m_mech_abs))
        hyb_mae_m = float(np.mean(m_hyb_abs))
        cov_m = float(np.mean(m_cov)) if m_cov else 0.0
        per_metric_report[metric] = {
            "status": "evaluated",
            "sample_count": len(m_hyb_abs),
            "baseline_only_mae": round(float(np.mean(m_base_abs)), 6),
            "mechanistic_only_mae": round(mech_mae_m, 6),
            "mechanistic_only_rmse": round(float(np.sqrt(np.mean(m_mech_sq))), 6),
            "hybrid_mae": round(hyb_mae_m, 6),
            "hybrid_rmse": round(float(np.sqrt(np.mean(m_hyb_sq))), 6),
            "residual_mae": round(float(np.mean(m_res_abs)), 6),
            "residual_rmse": round(float(np.sqrt(np.mean(m_res_sq))), 6),
            "mechanistic_direction_accuracy": round(float(np.mean(m_mech_dir)), 6),
            "hybrid_direction_accuracy": round(float(np.mean(m_hyb_dir)), 6),
            "interval_coverage_80": round(cov_m, 6),
            "calibration_error_80": round(abs(cov_m - 0.80), 6),
            "hybrid_improves_over_mechanistic": bool(hyb_mae_m < mech_mae_m),
        }

    per_category_report: dict[str, dict[str, Any]] = {}
    for cat, bucket in sorted(per_category_accum.items()):
        c_mech_mae = float(np.mean(bucket["mech_abs"]))
        c_hyb_mae = float(np.mean(bucket["hyb_abs"]))
        per_category_report[cat] = {
            "independent_pair_count": len(bucket["pairs"]),
            "baseline_only_mae": round(float(np.mean(bucket["base_abs"])), 6),
            "mechanistic_only_mae": round(c_mech_mae, 6),
            "hybrid_mae": round(c_hyb_mae, 6),
            "mechanistic_direction_accuracy": round(float(np.mean(bucket["mech_dir"])), 6),
            "hybrid_direction_accuracy": round(float(np.mean(bucket["hyb_dir"])), 6),
            "hybrid_improves_over_mechanistic": bool(c_hyb_mae < c_mech_mae),
        }

    if not all_hyb_abs_err:
        return {
            "evaluated_pair_count": len(parsed),
            "beats_mechanistic_only": False,
            "eligible_for_activation": False,
            "issues": ["no_supported_metrics_evaluated"],
        }

    base_mae = float(np.mean(all_base_abs_err))
    base_rmse = float(np.sqrt(np.mean(all_base_sq_err)))
    mech_mae = float(np.mean(all_mech_abs_err))
    mech_rmse = float(np.sqrt(np.mean(all_mech_sq_err)))
    hyb_mae = float(np.mean(all_hyb_abs_err))
    hyb_rmse = float(np.sqrt(np.mean(all_hyb_sq_err)))
    res_mae = float(np.mean(all_res_abs_err))
    res_rmse = float(np.sqrt(np.mean(all_res_sq_err)))

    mech_dir = float(np.mean(all_mech_dir))
    hyb_dir = float(np.mean(all_hyb_dir))
    cov_80 = float(np.mean(all_cov_hits)) if all_cov_hits else 0.0

    beats_mechanistic = bool(hyb_mae < mech_mae and hyb_rmse < mech_rmse and hyb_dir >= mech_dir)
    return {
        "evaluated_pair_count": len(parsed),
        "evaluated_pair_ids": sorted(p.pair_id for p in parsed),
        "residual_mae": round(res_mae, 6),
        "residual_rmse": round(res_rmse, 6),
        "mechanistic_only_mae": round(mech_mae, 6),
        "hybrid_with_residual_mae": round(hyb_mae, 6),
        "approaches": {
            "baseline_only": {
                "prediction_formula": "Y^(0)",
                "effect_mae": round(base_mae, 6),
                "effect_rmse": round(base_rmse, 6),
                "direction_accuracy": round(float(np.mean(all_base_dir)), 6),
            },
            "mechanistic_only": {
                "prediction_formula": "Y^(0) + Delta_Y_mechanistic",
                "effect_mae": round(mech_mae, 6),
                "effect_rmse": round(mech_rmse, 6),
                "direction_accuracy": round(mech_dir, 6),
            },
            "hybrid": {
                "prediction_formula": "Y^(0) + Delta_Y_mechanistic + tau_hat_residual",
                "effect_mae": round(hyb_mae, 6),
                "effect_rmse": round(hyb_rmse, 6),
                "direction_accuracy": round(hyb_dir, 6),
            },
        },
        "per_category": per_category_report,
        "per_metric": per_metric_report,
        "interval_coverage_80": round(cov_80, 6),
        "calibration_error_80": round(abs(cov_80 - 0.80), 6),
        "beats_mechanistic_only": beats_mechanistic,
        "eligible_for_activation": beats_mechanistic,
    }
