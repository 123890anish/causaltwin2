"""Window generation strictly within single episodes (never crossing episode boundaries)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class EpisodeSeries:
    episode_id: str
    service_id: str
    timestamps: list[str]
    values: np.ndarray  # shape: (T, F)
    obs_mask: np.ndarray  # shape: (T, F)
    feature_names: tuple[str, ...]


def generate_episode_windows(
    episodes: Sequence[EpisodeSeries],
    *,
    context_length: int = 256,
    prediction_horizon: int = 12,
    stride: int = 12,
    target_indices: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Build (X, Y, X_mask, Y_mask, metadata) strictly within each episode boundary."""
    if context_length < 1 or prediction_horizon < 1 or stride < 1:
        raise ValueError("context_length, prediction_horizon, and stride must be >= 1.")

    x_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    xm_list: list[np.ndarray] = []
    ym_list: list[np.ndarray] = []
    meta_list: list[dict[str, Any]] = []

    total_len = context_length + prediction_horizon
    for ep in episodes:
        t_len, n_feat = ep.values.shape
        t_idx = list(target_indices) if target_indices is not None else list(range(n_feat))
        if t_len < total_len:
            continue
        for start in range(0, t_len - total_len + 1, stride):
            ctx_end = start + context_length
            fut_end = ctx_end + prediction_horizon

            x_win = ep.values[start:ctx_end, :]
            xm_win = ep.obs_mask[start:ctx_end, :]
            y_win = ep.values[ctx_end:fut_end, :][:, t_idx]
            ym_win = ep.obs_mask[ctx_end:fut_end, :][:, t_idx]

            # Skip windows where either context or target is completely missing
            if float(np.sum(xm_win)) == 0.0 or float(np.sum(ym_win)) == 0.0:
                continue

            x_list.append(x_win.astype(np.float32))
            xm_list.append(xm_win.astype(np.float32))
            y_list.append(y_win.astype(np.float32))
            ym_list.append(ym_win.astype(np.float32))
            meta_list.append(
                {
                    "episode_id": ep.episode_id,
                    "service_id": ep.service_id,
                    "start_timestamp": ep.timestamps[start] if start < len(ep.timestamps) else "",
                    "end_timestamp": ep.timestamps[fut_end - 1] if (fut_end - 1) < len(ep.timestamps) else "",
                    "context_length": context_length,
                    "prediction_horizon": prediction_horizon,
                    "target_features": [ep.feature_names[i] for i in t_idx],
                }
            )

    if not x_list:
        n_in = len(episodes[0].feature_names) if episodes else 0
        n_tgt = len(target_indices) if target_indices is not None else n_in
        return (
            np.zeros((0, context_length, n_in), dtype=np.float32),
            np.zeros((0, prediction_horizon, n_tgt), dtype=np.float32),
            np.zeros((0, context_length, n_in), dtype=np.float32),
            np.zeros((0, prediction_horizon, n_tgt), dtype=np.float32),
            [],
        )

    return (
        np.stack(x_list, axis=0),
        np.stack(y_list, axis=0),
        np.stack(xm_list, axis=0),
        np.stack(ym_list, axis=0),
        meta_list,
    )
