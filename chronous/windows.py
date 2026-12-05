"""Window builder for Chronos-2 with action-change oversampling, cadence validation, and padding guards."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

from chronous.schemas import (
    ACTIONS,
    CTX_LEN,
    FREQ,
    PRED_LEN,
    TARGETS,
    ModelingTask,
    compute_window_durations,
    parse_sampling_frequency_seconds,
)


def _find_action_change_indices(
    g: pd.DataFrame,
    actions: Sequence[str],
) -> np.ndarray:
    """Return row indices where any measured action/fault covariate changes value."""
    present = [a for a in actions if a in g.columns and g[a].notna().any()]
    if not present:
        return np.array([], dtype=int)
    action_arr = g[present].to_numpy(dtype=np.float32)
    if len(action_arr) < 2:
        return np.array([], dtype=int)
    raw_diff = np.abs(np.diff(action_arr, axis=0))
    valid_diff = np.isfinite(raw_diff) & (raw_diff > 1e-6)
    diffs = np.any(valid_diff, axis=1)
    return np.where(diffs)[0] + 1


def validate_intervention_horizon_sufficiency(
    *,
    pre_intervention_steps: int,
    post_intervention_steps: int,
    required_ctx_len: int = CTX_LEN,
    required_pred_len: int = PRED_LEN,
    freq: str = FREQ,
) -> dict[str, Any]:
    """Verify pre- and post-intervention measurements meet required context and prediction lengths.

    Explicitly prevents padding short pilot windows (such as 4 pre-intervention and 8 post-intervention
    observations in Stage 9C) into a 192-step context / 24-step prediction window.
    """
    durations = compute_window_durations(ctx_len=required_ctx_len, pred_len=required_pred_len, freq=freq)
    step_s = durations["sampling_interval_seconds"]
    issues: list[str] = []
    if pre_intervention_steps < required_ctx_len:
        issues.append(
            f"insufficient_pre_intervention_steps:{pre_intervention_steps}<{required_ctx_len} "
            "(padding short pre-intervention history into context window is prohibited)"
        )
    if post_intervention_steps < required_pred_len:
        issues.append(
            f"insufficient_post_intervention_steps:{post_intervention_steps}<{required_pred_len}"
        )
    return {
        "passed": len(issues) == 0,
        "issues": issues,
        "pre_intervention_steps": int(pre_intervention_steps),
        "post_intervention_steps": int(post_intervention_steps),
        "required_ctx_len": int(required_ctx_len),
        "required_pred_len": int(required_pred_len),
        "observed_pre_duration_seconds": round(float(pre_intervention_steps) * step_s, 3),
        "observed_post_duration_seconds": round(float(post_intervention_steps) * step_s, 3),
        **durations,
    }


def validate_window_configuration(
    df: pd.DataFrame,
    *,
    ctx_len: int = CTX_LEN,
    pred_len: int = PRED_LEN,
    freq: str = FREQ,
) -> dict[str, Any]:
    """Validate series lengths, timestamp cadence, and absence of synthetic timestamp padding."""
    durations = compute_window_durations(ctx_len=ctx_len, pred_len=pred_len, freq=freq)
    expected_step_s = durations["sampling_interval_seconds"]
    min_required = ctx_len + pred_len
    issues: list[str] = []
    eligible_series = 0
    short_series = 0
    cadence_mismatches = 0

    group_col = "item_id" if "item_id" in df.columns else ("episode_id" if "episode_id" in df.columns else None)
    groups = df.groupby(group_col, sort=False) if (group_col and not df.empty) else ([("all", df)] if not df.empty else [])

    for gid, g in groups:
        if len(g) < min_required:
            short_series += 1
            continue
        if "timestamp" in g.columns:
            ts = pd.to_datetime(g["timestamp"], utc=True, errors="coerce").dropna()
            if len(ts) >= 2:
                deltas = ts.diff().dropna().dt.total_seconds().to_numpy(dtype=float)
                if np.any(deltas <= 0.0):
                    issues.append(f"non_monotonic_or_duplicate_padded_timestamps:{gid}")
                    continue
                median_dt = float(np.median(deltas))
                if abs(median_dt - expected_step_s) > max(1.0, 0.25 * expected_step_s):
                    cadence_mismatches += 1
                    issues.append(
                        f"sampling_cadence_mismatch:{gid}:observed_{median_dt}s!=configured_{expected_step_s}s"
                    )
                    continue
        eligible_series += 1

    if eligible_series == 0:
        issues.append(
            f"no_series_meets_required_window_length:{min_required} (short_series={short_series})"
        )

    return {
        "passed": len(issues) == 0 and eligible_series > 0,
        "issues": issues,
        "eligible_series_count": eligible_series,
        "short_series_count": short_series,
        "cadence_mismatch_count": cadence_mismatches,
        **durations,
    }


def build_chronos_inputs(
    df: pd.DataFrame,
    *,
    targets: Sequence[str] = TARGETS,
    actions: Sequence[str] = ACTIONS,
    ctx_len: int = CTX_LEN,
    pred_len: int = PRED_LEN,
    freq: str = FREQ,
    windows_per_series: int = 20,
    stride: int = 8,
    oversample_action_ratio: float = 0.5,
    seed: int = 0,
    include_truths: bool = False,
    include_metadata: bool = False,
    require_real_action_changes: bool = False,
    modeling_task: str | None = None,
) -> (
    list[dict[str, Any]]
    | tuple[list[dict[str, Any]], list[np.ndarray]]
    | tuple[list[dict[str, Any]], list[np.ndarray], list[dict[str, Any]]]
):
    """Convert cleaned DataFrame into Chronos-2 training/eval window dicts.

    - Enforces series length >= ctx_len + pred_len (never pads short observations into context).
    - Separates observational forecasting windows from intervention-effect windows.
    - Never fabricates artificial action changes when covariates are constant or unmeasured.
    """
    durations = compute_window_durations(ctx_len=ctx_len, pred_len=pred_len, freq=freq)
    rng = np.random.default_rng(seed)
    items: list[dict[str, Any]] = []
    truths: list[np.ndarray] = []
    metadata: list[dict[str, Any]] = []
    total_action_changes = 0

    is_intervention_task = (
        require_real_action_changes
        or modeling_task == ModelingTask.INTERVENTION_EFFECT_PREDICTION.value
    )
    is_observational_only = modeling_task == ModelingTask.OBSERVATIONAL_FORECASTING.value

    group_col = "item_id" if "item_id" in df.columns else "episode_id"
    for item_id, g in df.groupby(group_col, sort=False):
        T = len(g)
        if T < ctx_len + pred_len:
            # Never pad a short series (e.g. 4 pre-intervention steps) into ctx_len
            continue
        all_starts = list(range(ctx_len, T - pred_len + 1, stride))
        if not all_starts:
            continue

        change_pts = _find_action_change_indices(g, actions)
        total_action_changes += int(len(change_pts))
        action_starts = [
            s
            for s in all_starts
            if len(change_pts) > 0 and np.any(np.abs(change_pts - s) <= pred_len)
        ]
        flat_starts = [s for s in all_starts if s not in set(action_starts)]

        n_action = min(len(action_starts), int(round(windows_per_series * oversample_action_ratio)))
        chosen_action = (
            rng.choice(action_starts, size=n_action, replace=False).tolist()
            if n_action > 0
            else []
        )
        remaining = windows_per_series - len(chosen_action)
        other_pool = flat_starts if len(flat_starts) >= remaining else [
            s for s in all_starts if s not in set(chosen_action)
        ]
        n_other = min(len(other_pool), remaining)
        chosen_other = (
            rng.choice(other_pool, size=n_other, replace=False).tolist()
            if n_other > 0
            else []
        )

        ep_id = str(g["episode_id"].iloc[0]) if "episode_id" in g.columns else str(item_id)
        svc = str(g["service"].iloc[0]) if "service" in g.columns else ""
        purpose = str(g["dataset_purpose"].iloc[0]) if "dataset_purpose" in g.columns else "unspecified"
        measured_actions = [
            a for a in actions if a in g.columns and g[a].notna().all()
        ]

        for s in chosen_action + chosen_other:
            hist = g.iloc[s - ctx_len : s]
            fut = g.iloc[s : s + pred_len]
            window_item: dict[str, Any] = {
                "target": hist[list(targets)].to_numpy().T.astype("float32"),
            }
            if not is_observational_only:
                window_item["past_covariates"] = {
                    a: hist[a].to_numpy(dtype="float32") for a in measured_actions
                }
                window_item["future_covariates"] = {
                    a: fut[a].to_numpy(dtype="float32") for a in measured_actions
                }
            items.append(window_item)
            if include_truths:
                truths.append(fut[list(targets)].to_numpy().T.astype("float32"))
            if include_metadata:
                has_action = bool(len(change_pts) > 0 and np.any((change_pts >= s) & (change_pts < s + pred_len)))
                metadata.append(
                    {
                        "episode_id": ep_id,
                        "item_id": str(item_id),
                        "service": svc,
                        "dataset_purpose": purpose,
                        "modeling_task": modeling_task or (
                            ModelingTask.INTERVENTION_EFFECT_PREDICTION.value
                            if is_intervention_task
                            else ModelingTask.OBSERVATIONAL_FORECASTING.value
                        ),
                        "start_idx": int(s),
                        "has_action_in_horizon": has_action,
                        "series_action_change_count": int(len(change_pts)),
                        "freq": freq,
                        "context_duration_seconds": durations["context_duration_seconds"],
                        "prediction_duration_seconds": durations["prediction_duration_seconds"],
                    }
                )

    if is_intervention_task and total_action_changes == 0:
        raise ValueError(
            "No real action changes found across series; observational/constant-action data "
            "cannot be used to build intervention-learning windows."
        )

    if include_truths and include_metadata:
        return items, truths, metadata
    if include_truths:
        return items, truths
    return items
