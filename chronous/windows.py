"""Window builder for Chronos-2 with action-change oversampling and held-out targets."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

from chronous.schemas import ACTIONS, CTX_LEN, PRED_LEN, TARGETS


def _find_action_change_indices(
    g: pd.DataFrame,
    actions: Sequence[str],
) -> np.ndarray:
    """Return row indices where any action/fault covariate changes value."""
    action_arr = g[list(actions)].to_numpy(dtype=np.float32)
    if len(action_arr) < 2:
        return np.array([], dtype=int)
    diffs = np.any(np.abs(np.diff(action_arr, axis=0)) > 1e-6, axis=1)
    return np.where(diffs)[0] + 1


def build_chronos_inputs(
    df: pd.DataFrame,
    *,
    targets: Sequence[str] = TARGETS,
    actions: Sequence[str] = ACTIONS,
    ctx_len: int = CTX_LEN,
    pred_len: int = PRED_LEN,
    windows_per_series: int = 20,
    stride: int = 8,
    oversample_action_ratio: float = 0.5,
    seed: int = 0,
    include_truths: bool = False,
    include_metadata: bool = False,
    require_real_action_changes: bool = False,
) -> (
    list[dict[str, Any]]
    | tuple[list[dict[str, Any]], list[np.ndarray]]
    | tuple[list[dict[str, Any]], list[np.ndarray], list[dict[str, Any]]]
):
    """Convert cleaned DataFrame into Chronos-2 training/eval window dicts.

    Oversamples windows within +/- pred_len of a real action change so the model
    learns causal covariate response instead of ignoring flat actions.
    Never fabricates artificial action changes when covariates are constant.
    """
    rng = np.random.default_rng(seed)
    items: list[dict[str, Any]] = []
    truths: list[np.ndarray] = []
    metadata: list[dict[str, Any]] = []
    total_action_changes = 0

    for item_id, g in df.groupby("item_id", sort=False):
        T = len(g)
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
        for s in chosen_action + chosen_other:
            hist = g.iloc[s - ctx_len : s]
            fut = g.iloc[s : s + pred_len]
            items.append(
                {
                    "target": hist[list(targets)].to_numpy().T.astype("float32"),
                    "past_covariates": {
                        a: hist[a].to_numpy(dtype="float32") for a in actions
                    },
                    "future_covariates": {
                        a: fut[a].to_numpy(dtype="float32") for a in actions
                    },
                }
            )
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
                        "start_idx": int(s),
                        "has_action_in_horizon": has_action,
                        "series_action_change_count": int(len(change_pts)),
                    }
                )

    if require_real_action_changes and total_action_changes == 0:
        raise ValueError(
            "No real action changes found across series; observational/constant-action data "
            "cannot be used to build intervention-learning windows."
        )

    if include_truths and include_metadata:
        return items, truths, metadata
    if include_truths:
        return items, truths
    return items
