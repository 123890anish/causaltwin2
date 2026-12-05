"""Timestamp validation, sampling-gap detection, and masked missing-value handling."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def validate_timestamps_and_sampling(
    df: pd.DataFrame,
    *,
    timestamp_col: str = "timestamp",
    max_gap_s: float = 5.0,
) -> dict[str, Any]:
    """Parse, sort, detect duplicates/non-monotonicity, and flag sampling gaps without fabricating timestamps."""
    if df.empty:
        raise ValueError("Cannot validate timestamps on an empty DataFrame.")

    ts = pd.to_datetime(df[timestamp_col], utc=True, errors="coerce")
    invalid_ts = int(ts.isna().sum())
    if invalid_ts > 0:
        raise ValueError(f"Found {invalid_ts} unparseable timestamps.")

    is_monotonic = bool(ts.is_monotonic_increasing)
    duplicate_count = int(ts.duplicated().sum())
    sorted_ts = ts.sort_values().drop_duplicates()
    diffs = sorted_ts.diff().dt.total_seconds().dropna()
    gap_indices = diffs[diffs > max_gap_s].index.tolist()
    median_interval_s = float(diffs.median()) if not diffs.empty else 0.0

    return {
        "row_count": len(df),
        "unique_timestamps": len(sorted_ts),
        "is_monotonic_increasing": is_monotonic,
        "duplicate_count": duplicate_count,
        "median_interval_s": median_interval_s,
        "max_gap_s": float(diffs.max()) if not diffs.empty else 0.0,
        "gap_count": len(gap_indices),
    }


def handle_missing_values(
    values: np.ndarray,
    *,
    allow_within_window_ffill: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Convert non-finite entries to NaN + obs_mask=0; optionally forward-fill short past-only gaps."""
    arr = np.asarray(values, dtype=np.float32).copy()
    obs_mask = np.isfinite(arr).astype(np.float32)

    if allow_within_window_ffill > 0 and arr.ndim == 2:
        t_len, n_feat = arr.shape
        for f_idx in range(n_feat):
            consec = 0
            last_valid: float | None = None
            for t in range(t_len):
                if obs_mask[t, f_idx] == 1.0:
                    last_valid = float(arr[t, f_idx])
                    consec = 0
                elif last_valid is not None and consec < allow_within_window_ffill:
                    arr[t, f_idx] = last_valid
                    obs_mask[t, f_idx] = 1.0
                    consec += 1

    # Zero-out masked NaN positions in tensor ONLY AFTER obs_mask is recorded
    missing_total = int(np.sum(obs_mask == 0.0))
    arr[obs_mask == 0.0] = 0.0
    if missing_total == arr.size:
        raise ValueError("Entire episode/array is missing; refusing to impute an entire missing episode.")

    return arr, obs_mask, {"masked_missing_count": missing_total, "valid_count": int(np.sum(obs_mask == 1.0))}
