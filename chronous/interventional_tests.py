"""Interventional Step-Response Test Suite (Tests A, B, C) & Chronos-2 Audit Reporting."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from chronous.evaluate import (
    compute_per_metric_normalized_errors,
    evaluate_naive_persistence,
    verify_chronos_model_artifact,
)
from chronous.schemas import ACTIONS, CTX_LEN, PRED_LEN, QUANTILES, TARGETS

_T_CRIT_95: dict[int, float] = {
    1: 12.7062047364,
    2: 4.3026527299,
    3: 3.1824463053,
    4: 2.7764451052,
    5: 2.5705818366,
    6: 2.4469118488,
    7: 2.3646242510,
    8: 2.3060041350,
    9: 2.2621571627,
    10: 2.2281388520,
}


def _t_crit_95(df: int) -> float:
    return _T_CRIT_95.get(df, 1.9599639845) if df >= 1 else math.nan


def _episode_summary_stats(values: list[float]) -> dict[str, Any]:
    n = len(values)
    if n == 0:
        return {"n_episodes": 0, "mean": None, "std": None, "ci_95": None}
    arr = np.asarray(values, dtype=float)
    mean_v = float(np.mean(arr))
    if n < 2:
        return {"n_episodes": n, "mean": round(mean_v, 6), "std": None, "ci_95": None}
    std_v = float(np.std(arr, ddof=1))
    half = _t_crit_95(n - 1) * (std_v / math.sqrt(n))
    return {
        "n_episodes": n,
        "mean": round(mean_v, 6),
        "std": round(std_v, 6),
        "ci_95": (round(mean_v - half, 6), round(mean_v + half, 6)),
    }


def _assert_held_out_only(
    episodes: Sequence[str],
    excluded_episodes: set[str] | None,
) -> list[str]:
    if not excluded_episodes:
        return []
    return sorted(set(str(e) for e in episodes) & {str(e) for e in excluded_episodes})


def run_test_a_replica_scaleup(
    pipe: Any,
    episodes: Sequence[dict[str, Any]],
    *,
    excluded_train_val_episodes: set[str] | None = None,
    targets: Sequence[str] = TARGETS,
    quantiles: Sequence[float] = QUANTILES,
    pred_len: int = PRED_LEN,
    min_episodes: int = 3,
) -> dict[str, Any]:
    """Test A: Replica scale-up (2 -> 4) at constant arrival rate on held-out episodes."""
    if not episodes:
        return {
            "test_name": "test_a_replica_scaleup",
            "status": "NOT_VERIFIED",
            "reason": "no_held_out_intervention_episodes",
            "n_episodes": 0,
        }

    leak = _assert_held_out_only([e["episode_id"] for e in episodes], excluded_train_val_episodes)
    if leak:
        return {
            "test_name": "test_a_replica_scaleup",
            "status": "FAIL",
            "reason": f"held_out_leakage_detected:{leak}",
            "n_episodes": 0,
        }

    q_list = list(quantiles)
    med_idx = q_list.index(0.5) if 0.5 in q_list else len(q_list) // 2
    t_list = list(targets)
    lat_channel = next((c for c in ("latency_p90", "latency_p50", "latency_p95") if c in t_list), None)
    if lat_channel is None:
        raise ValueError(f"No canonical latency target found in {t_list}")
    lat_idx = t_list.index(lat_channel)
    cpu_idx = t_list.index("cpu")
    rps_idx = t_list.index("rps")

    ep_records: list[dict[str, Any]] = []
    ineffective_cases: list[dict[str, Any]] = []

    for ep in episodes:
        ep_id = str(ep["episode_id"])
        inp = ep["input"]
        fut_cov = inp.get("future_covariates", {})
        past_cov = inp.get("past_covariates", {})
        if "replicas" not in fut_cov or "replicas" not in past_cov:
            return {
                "test_name": "test_a_replica_scaleup",
                "status": "FAIL",
                "reason": f"missing_replicas_covariate_in:{ep_id}",
                "n_episodes": 0,
            }

        pre_rep = float(np.mean(past_cov["replicas"]))
        post_rep = float(np.mean(fut_cov["replicas"]))
        if not (abs(pre_rep - 2.0) <= 0.1 and abs(post_rep - 4.0) <= 0.1):
            continue

        y_hist = np.asarray(inp["target"], dtype=float)
        y_true = np.asarray(ep["truth"], dtype=float)
        pre_rps = float(np.mean(y_hist[rps_idx]))
        post_rps = float(np.mean(y_true[rps_idx]))
        if pre_rps > 1e-6 and abs(post_rps - pre_rps) / pre_rps > 0.15:
            continue

        pred = pipe.predict([inp], prediction_length=pred_len)[0]
        q_pred = pred.float().cpu().numpy() if hasattr(pred, "cpu") else np.asarray(pred, dtype=float)
        pred_med = q_pred[:, med_idx, :]

        pre_lat = float(np.mean(y_hist[lat_idx]))
        meas_post_lat = float(np.mean(y_true[lat_idx]))
        pred_post_lat = float(np.mean(pred_med[lat_idx]))

        pre_cpu_per_pod = float(np.mean(y_hist[cpu_idx])) / max(pre_rep, 1.0)
        meas_post_cpu_per_pod = float(np.mean(y_true[cpu_idx])) / max(post_rep, 1.0)
        pred_post_cpu_per_pod = float(np.mean(pred_med[cpu_idx])) / max(post_rep, 1.0)

        meas_d_lat = meas_post_lat - pre_lat
        pred_d_lat = pred_post_lat - pre_lat
        meas_d_cpu = meas_post_cpu_per_pod - pre_cpu_per_pod
        pred_d_cpu = pred_post_cpu_per_pod - pre_cpu_per_pod

        dir_match_lat = (meas_d_lat < 0 and pred_d_lat < 0) or (meas_d_lat >= 0 and pred_d_lat >= 0)
        if meas_d_lat >= 0:
            ineffective_cases.append({"episode_id": ep_id, "measured_delta_latency": round(meas_d_lat, 4), "note": "scaling_ineffective_or_non_cpu_bottleneck"})

        ep_records.append(
            {
                "episode_id": ep_id,
                "measured_delta_latency": round(meas_d_lat, 6),
                "predicted_delta_latency": round(pred_d_lat, 6),
                "measured_delta_cpu_per_pod": round(meas_d_cpu, 6),
                "predicted_delta_cpu_per_pod": round(pred_d_cpu, 6),
                "latency_direction_match": bool(dir_match_lat),
            }
        )

    n_ep = len(ep_records)
    if n_ep == 0:
        return {
            "test_name": "test_a_replica_scaleup",
            "status": "NOT_VERIFIED",
            "reason": "no_matching_2_to_4_constant_arrival_episodes",
            "n_episodes": 0,
        }

    meas_lat_stats = _episode_summary_stats([r["measured_delta_latency"] for r in ep_records])
    pred_lat_stats = _episode_summary_stats([r["predicted_delta_latency"] for r in ep_records])
    meas_cpu_stats = _episode_summary_stats([r["measured_delta_cpu_per_pod"] for r in ep_records])
    pred_cpu_stats = _episode_summary_stats([r["predicted_delta_cpu_per_pod"] for r in ep_records])
    dir_acc = float(np.mean([1.0 if r["latency_direction_match"] else 0.0 for r in ep_records]))

    insufficient = n_ep < min_episodes
    supported_decrease = (
        (meas_lat_stats["mean"] is not None and meas_lat_stats["mean"] < 0)
        and (pred_lat_stats["mean"] is not None and pred_lat_stats["mean"] < 0)
        and dir_acc >= 0.75
    )
    status = "FAIL" if (insufficient or not supported_decrease) else "PASS"
    reason = (
        f"insufficient_independent_episodes:{n_ep}<{min_episodes}"
        if insufficient
        else ("pass" if status == "PASS" else "predicted_decrease_not_supported_by_held_out_observations")
    )
    return {
        "test_name": "test_a_replica_scaleup",
        "latency_channel": lat_channel,
        "status": status,
        "reason": reason,
        "n_episodes": n_ep,
        "min_episodes_required": min_episodes,
        "latency_directional_consistency": round(dir_acc, 4),
        "measured_delta_latency": meas_lat_stats,
        "predicted_delta_latency": pred_lat_stats,
        "measured_delta_cpu_per_pod": meas_cpu_stats,
        "predicted_delta_cpu_per_pod": pred_cpu_stats,
        "ineffective_or_bottlenecked_episodes": ineffective_cases,
        "episodes": ep_records,
    }


def run_test_b_traffic_shedding(
    pipe: Any,
    episodes: Sequence[dict[str, Any]],
    *,
    excluded_train_val_episodes: set[str] | None = None,
    targets: Sequence[str] = TARGETS,
    quantiles: Sequence[float] = QUANTILES,
    pred_len: int = PRED_LEN,
    min_episodes: int = 3,
) -> dict[str, Any]:
    """Test B: Traffic shedding (~30% arrival reduction) on held-out episodes without inventing queue_depth."""
    if not episodes:
        return {
            "test_name": "test_b_traffic_shedding",
            "status": "NOT_VERIFIED",
            "reason": "no_held_out_intervention_episodes",
            "n_episodes": 0,
            "queue_depth_status": "NOT_INSTRUMENTED",
        }

    leak = _assert_held_out_only([e["episode_id"] for e in episodes], excluded_train_val_episodes)
    if leak:
        return {
            "test_name": "test_b_traffic_shedding",
            "status": "FAIL",
            "reason": f"held_out_leakage_detected:{leak}",
            "n_episodes": 0,
            "queue_depth_status": "NOT_INSTRUMENTED",
        }

    q_list = list(quantiles)
    med_idx = q_list.index(0.5) if 0.5 in q_list else len(q_list) // 2
    t_list = list(targets)
    lat_channel = next((c for c in ("latency_p90", "latency_p50", "latency_p95") if c in t_list), None)
    if lat_channel is None:
        raise ValueError(f"No canonical latency target found in {t_list}")
    lat_idx = t_list.index(lat_channel)
    rps_idx = t_list.index("rps")
    has_queue = "queue_depth" in t_list
    q_idx = t_list.index("queue_depth") if has_queue else None

    ep_records: list[dict[str, Any]] = []
    for ep in episodes:
        ep_id = str(ep["episode_id"])
        inp = ep["input"]
        y_hist = np.asarray(inp["target"], dtype=float)
        y_true = np.asarray(ep["truth"], dtype=float)

        pre_rps = float(np.mean(y_hist[rps_idx]))
        meas_post_rps = float(np.mean(y_true[rps_idx]))
        if pre_rps <= 1e-6:
            continue
        rel_drop = (meas_post_rps - pre_rps) / pre_rps
        # ~30% shedding (-0.45 .. -0.15)
        if not (-0.45 <= rel_drop <= -0.15):
            continue

        pred = pipe.predict([inp], prediction_length=pred_len)[0]
        q_pred = pred.float().cpu().numpy() if hasattr(pred, "cpu") else np.asarray(pred, dtype=float)
        pred_med = q_pred[:, med_idx, :]

        pre_lat = float(np.mean(y_hist[lat_idx]))
        meas_d_lat = float(np.mean(y_true[lat_idx])) - pre_lat
        pred_d_lat = float(np.mean(pred_med[lat_idx])) - pre_lat
        meas_d_rps = meas_post_rps - pre_rps
        pred_d_rps = float(np.mean(pred_med[rps_idx])) - pre_rps

        rec: dict[str, Any] = {
            "episode_id": ep_id,
            "measured_delta_rps": round(meas_d_rps, 6),
            "predicted_delta_rps": round(pred_d_rps, 6),
            "measured_delta_latency": round(meas_d_lat, 6),
            "predicted_delta_latency": round(pred_d_lat, 6),
            "rps_direction_match": bool(meas_d_rps < 0 and pred_d_rps < 0),
            "latency_direction_match": bool((meas_d_lat < 0 and pred_d_lat < 0) or (meas_d_lat >= 0 and pred_d_lat >= 0)),
        }
        if has_queue and q_idx is not None and ep.get("queue_instrumented", True):
            pre_q = float(np.mean(y_hist[q_idx]))
            rec["measured_delta_queue_depth"] = round(float(np.mean(y_true[q_idx])) - pre_q, 6)
            rec["predicted_delta_queue_depth"] = round(float(np.mean(pred_med[q_idx])) - pre_q, 6)
        ep_records.append(rec)

    n_ep = len(ep_records)
    if n_ep == 0:
        return {
            "test_name": "test_b_traffic_shedding",
            "status": "NOT_VERIFIED",
            "reason": "no_matching_30pct_traffic_shedding_episodes",
            "n_episodes": 0,
            "queue_depth_status": "INSTRUMENTED" if has_queue else "NOT_INSTRUMENTED",
        }

    insufficient = n_ep < min_episodes
    rps_dir = float(np.mean([1.0 if r["rps_direction_match"] else 0.0 for r in ep_records]))
    lat_dir = float(np.mean([1.0 if r["latency_direction_match"] else 0.0 for r in ep_records]))
    status = "FAIL" if (insufficient or rps_dir < 0.75 or lat_dir < 0.75) else "PASS"
    return {
        "test_name": "test_b_traffic_shedding",
        "latency_channel": lat_channel,
        "status": status,
        "reason": f"insufficient_independent_episodes:{n_ep}<{min_episodes}" if insufficient else ("pass" if status == "PASS" else "directional_mismatch"),
        "n_episodes": n_ep,
        "min_episodes_required": min_episodes,
        "queue_depth_status": "INSTRUMENTED" if has_queue else "NOT_INSTRUMENTED",
        "rps_directional_consistency": round(rps_dir, 4),
        "latency_directional_consistency": round(lat_dir, 4),
        "measured_delta_rps": _episode_summary_stats([r["measured_delta_rps"] for r in ep_records]),
        "predicted_delta_rps": _episode_summary_stats([r["predicted_delta_rps"] for r in ep_records]),
        "measured_delta_latency": _episode_summary_stats([r["measured_delta_latency"] for r in ep_records]),
        "predicted_delta_latency": _episode_summary_stats([r["predicted_delta_latency"] for r in ep_records]),
        "episodes": ep_records,
    }


def run_test_c_zero_action_baseline(
    *,
    finetuned_pipe: Any,
    pretrained_pipe: Any,
    post_action_windows: Sequence[dict[str, Any]],
    train_stats: dict[str, dict[str, float | bool]],
    excluded_train_val_episodes: set[str] | None = None,
    targets: Sequence[str] = TARGETS,
    quantiles: Sequence[float] = QUANTILES,
    pred_len: int = PRED_LEN,
    min_episodes: int = 3,
) -> dict[str, Any]:
    """Test C: Compare Fine-tuned Chronos-2, Pretrained Chronos-2, and Naive Persistence on identical post-action windows."""
    if not post_action_windows:
        return {
            "test_name": "test_c_zero_action_baseline",
            "status": "NOT_VERIFIED",
            "reason": "no_held_out_post_intervention_windows",
            "n_episodes": 0,
            "n_windows": 0,
        }

    # Filter strictly to post-intervention windows (exclude calm steady-state windows)
    valid_windows = [w for w in post_action_windows if w.get("is_post_action", True)]
    if not valid_windows:
        return {
            "test_name": "test_c_zero_action_baseline",
            "status": "NOT_VERIFIED",
            "reason": "no_post_intervention_windows_after_excluding_steady_state",
            "n_episodes": 0,
            "n_windows": 0,
        }

    leak = _assert_held_out_only([w["episode_id"] for w in valid_windows], excluded_train_val_episodes)
    if leak:
        return {
            "test_name": "test_c_zero_action_baseline",
            "status": "FAIL",
            "reason": f"held_out_leakage_detected:{leak}",
            "n_episodes": 0,
            "n_windows": 0,
        }

    inputs = [w["input"] for w in valid_windows]
    truths = [np.asarray(w["truth"], dtype=float) for w in valid_windows]
    ep_ids = [str(w["episode_id"]) for w in valid_windows]
    unique_eps = sorted(set(ep_ids))

    q_list = list(quantiles)
    med_idx = q_list.index(0.5) if 0.5 in q_list else len(q_list) // 2

    def _eval_model(pipe_obj: Any) -> tuple[dict[str, Any], dict[str, float]]:
        preds = pipe_obj.predict(inputs, prediction_length=pred_len)
        meds = np.stack(
            [
                (p.float().cpu().numpy() if hasattr(p, "cpu") else np.asarray(p, dtype=float))[:, med_idx, :]
                for p in preds
            ],
            axis=0,
        )
        y_true_all = np.stack(truths, axis=0)
        overall_norm = compute_per_metric_normalized_errors(y_true_all, meds, train_stats, targets=targets)
        # Episode-level macro NMAE so one long incident cannot dominate
        ep_macro: dict[str, float] = {}
        for ep in unique_eps:
            idx_mask = [i for i, e in enumerate(ep_ids) if e == ep]
            ep_res = compute_per_metric_normalized_errors(
                y_true_all[idx_mask], meds[idx_mask], train_stats, targets=targets
            )
            if ep_res["macro_nmae_std"] is not None:
                ep_macro[ep] = ep_res["macro_nmae_std"]
        return overall_norm, ep_macro

    ft_res, ft_ep_macro = _eval_model(finetuned_pipe)
    pt_res, pt_ep_macro = _eval_model(pretrained_pipe)
    naive_res = evaluate_naive_persistence(inputs, truths, train_stats, prediction_length=pred_len, targets=targets)

    # Episode-level naive persistence macro
    naive_ep_macro: dict[str, float] = {}
    for ep in unique_eps:
        idx_mask = [i for i, e in enumerate(ep_ids) if e == ep]
        ep_naive = evaluate_naive_persistence(
            [inputs[i] for i in idx_mask], [truths[i] for i in idx_mask], train_stats, prediction_length=pred_len, targets=targets
        )
        if ep_naive["macro_nmae_std"] is not None:
            naive_ep_macro[ep] = ep_naive["macro_nmae_std"]

    ft_ep_mean = float(np.mean(list(ft_ep_macro.values()))) if ft_ep_macro else math.inf
    pt_ep_mean = float(np.mean(list(pt_ep_macro.values()))) if pt_ep_macro else math.inf
    naive_ep_mean = float(np.mean(list(naive_ep_macro.values()))) if naive_ep_macro else math.inf

    insufficient = len(unique_eps) < min_episodes
    beats_baselines = ft_ep_mean <= pt_ep_mean and ft_ep_mean <= naive_ep_mean
    status = "FAIL" if (insufficient or not beats_baselines) else "PASS"

    return {
        "test_name": "test_c_zero_action_baseline",
        "status": status,
        "reason": f"insufficient_independent_episodes:{len(unique_eps)}<{min_episodes}" if insufficient else ("pass" if status == "PASS" else "finetuned_did_not_beat_pretrained_and_naive_persistence"),
        "n_episodes": len(unique_eps),
        "n_windows": len(valid_windows),
        "min_episodes_required": min_episodes,
        "fine_tuned_chronos2": ft_res,
        "pretrained_chronos2": pt_res,
        "naive_persistence": naive_res,
        "episode_level_macro_nmae_std": {
            "fine_tuned_chronos2": ft_ep_macro,
            "pretrained_chronos2": pt_ep_macro,
            "naive_persistence": naive_ep_macro,
            "mean_across_episodes": {
                "fine_tuned_chronos2": round(ft_ep_mean, 6) if math.isfinite(ft_ep_mean) else None,
                "pretrained_chronos2": round(pt_ep_mean, 6) if math.isfinite(pt_ep_mean) else None,
                "naive_persistence": round(naive_ep_mean, 6) if math.isfinite(naive_ep_mean) else None,
            },
        },
    }


def generate_chronos2_verification_reports(
    *,
    report_dir: Path = Path("reports/chronos2"),
    metadata_path: Path = Path("models/causaltwin_chronos2_lora_v1/model_metadata.json"),
    split_manifest_path: Path | None = None,
    interventional_results: dict[str, Any] | None = None,
) -> list[Path]:
    """Generate the 4 required Chronos-2 verification and audit reports without fabricating data."""
    report_dir.mkdir(parents=True, exist_ok=True)
    gate = verify_chronos_model_artifact(str(metadata_path))
    meta = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    metrics = meta.get("metrics", {})

    # 1. Group split leakage audit
    r1 = report_dir / "group_split_leakage_audit.md"
    sm = json.loads(split_manifest_path.read_text(encoding="utf-8")) if (split_manifest_path and split_manifest_path.exists()) else None
    r1_lines = [
        "# Chronos-2 Group-Aware Split & Leakage Audit",
        "",
        f"**Metadata Path:** `{metadata_path.as_posix()}`  ",
        f"**Data Hash:** `{meta.get('data_hash', 'N/A')}`  ",
        f"**Split Audit Status:** **{'PASS' if (sm and sm.get('passed')) else 'FAIL / NOT VERIFIED (no persisted split manifest)'}**",
        "",
        "## Findings & Fixes Applied",
        "",
        "- Removed single-episode `item_id` fallback split in `chronous/pipeline.py` (now fails closed if `< 3` independent episodes).",
        "- Removed `val_ep = test_ep` overlap fallback in `chronous/dataset.py` (requires disjoint train/val/test groups).",
        "- Added `audit_group_split()` and `persist_split_manifest()` checking episode/group/scenario-family disjointness.",
        "- Moved normalization statistics (`compute_training_normalization_stats()`) strictly to `train_df` only.",
        "",
        "## Split Counts",
        "",
    ]
    if sm:
        r1_lines.append(f"- Seed: `{sm.get('seed')}`")
        r1_lines.append(f"- Unique incidents per split: `{sm.get('unique_incidents_per_split')}`")
        r1_lines.append(f"- Window counts per split: `{sm.get('window_counts_per_split')}`")
        r1_lines.append(f"- Episode overlaps: `{sm.get('episode_overlaps')}`")
        r1_lines.append(f"- Scenario-family overlaps: `{sm.get('scenario_family_overlaps')}`")
    else:
        r1_lines.append("- Current checkpoint metadata (`models/causaltwin_chronos2_lora_v1/model_metadata.json`) predates `split_manifest.json` -> **NOT VERIFIED**.")
    r1.write_text("\n".join(r1_lines) + "\n", encoding="utf-8")

    # 2. Per-metric normalized evaluation
    r2 = report_dir / "per_metric_normalized_evaluation.md"
    norm_eval = metrics.get("per_metric_normalized_eval")
    r2_lines = [
        "# Chronos-2 Per-Metric Normalized Evaluation",
        "",
        f"**Status:** **{'VERIFIED' if norm_eval else 'NOT VERIFIED (existing checkpoint lacks training-only normalized eval & naive persistence)'}**",
        "",
        "## Methodology",
        "",
        "- Normalization stats (`std`, `iqr`) are computed exclusively from the training split via `compute_training_normalization_stats()`.",
        "- Reports per-target `MAE`, `RMSE`, `NMAE (std)`, `NMAE (IQR)`, `sMAPE` (with explicit near-zero handling), and `n_samples`.",
        "- Macro-averages (`macro_nmae_std`, `macro_nmae_iqr`, `macro_smape`) prevent large-unit metrics like `rps` from dominating.",
        "- Constant/near-constant targets (e.g. `error_rate` with `std <= 1e-9` or `mae = 0.0`) are documented rather than divided by zero.",
        "- Compares directly against `naive_persistence` on identical windows.",
        "",
    ]
    if not norm_eval and metrics.get("lora_with_covariates"):
        r2_lines.append("## Legacy Checkpoint Unnormalized Metrics (Reference Only — Fails New Gate)")
        r2_lines.append("")
        r2_lines.append("| Target | Legacy MAE | Legacy RMSE | Legacy All-Split Std |")
        r2_lines.append("|---|---:|---:|---:|")
        for t, vals in (metrics.get("lora_with_covariates", {}).get("per_target") or {}).items():
            std_v = (metrics.get("target_stds") or {}).get(t, "N/A")
            r2_lines.append(f"| {t} | {vals.get('mae')} | {vals.get('rmse')} | {std_v} |")
    r2.write_text("\n".join(r2_lines) + "\n", encoding="utf-8")

    # 3. Interventional step-response validation
    r3 = report_dir / "interventional_step_response_validation.md"
    iv = interventional_results or {}
    r3_lines = [
        "# Chronos-2 Interventional Step-Response Validation",
        "",
        "| Test | Status | Details |",
        "|---|---|---|",
    ]
    for key, label in (
        ("test_a_replica_scaleup", "Test A — Replica scale-up (2 -> 4, constant arrival)"),
        ("test_b_traffic_shedding", "Test B — Traffic shedding (-30% arrival rate)"),
        ("test_c_zero_action_baseline", "Test C — Post-intervention baseline comparison"),
    ):
        res = iv.get(key)
        st = res.get("status", "NOT_VERIFIED") if isinstance(res, dict) else "NOT_VERIFIED"
        reason = res.get("reason", "no_held_out_intervention_dataset_available") if isinstance(res, dict) else "no_held_out_intervention_dataset_available"
        r3_lines.append(f"| {label} | **{st}** | {reason} |")
    r3_lines.extend(
        [
            "",
            "> [!NOTE]",
            "> Held-out measured intervention episodes (excluded from training/selection) are required. Sliding windows are never treated as independent statistical repetitions.",
        ]
    )
    r3.write_text("\n".join(r3_lines) + "\n", encoding="utf-8")

    # 4. Checkpoint verification gate
    r4 = report_dir / "checkpoint_verification_gate.md"
    r4_lines = [
        "# Chronos-2 Checkpoint Verification Gate",
        "",
        f"**Checkpoint:** `{metadata_path.as_posix()}`  ",
        f"**`eval_verified`:** `{gate['eval_verified']}`  ",
        f"**Status:** `{gate['status']}`",
        "",
        "## Gate Issues (Fail-Closed)",
        "",
        *[f"- {iss}" for iss in gate["issues"]],
        "",
        "## Hardcoded Bypass Removal",
        "",
        "- Removed `inverse_scaling_verified=True` hardcoded bypass in `chronous/evaluate.py:verify_chronos_model_artifact()`.",
        "- Gate now fails closed unless group split audit, training-only normalization, per-metric normalized eval vs. naive persistence, interventional Tests A/B/C, and dataset provenance/eligibility all pass.",
        "",
    ]
    r4.write_text("\n".join(r4_lines) + "\n", encoding="utf-8")

    return [r1, r2, r3, r4]
