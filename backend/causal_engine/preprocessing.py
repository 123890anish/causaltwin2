"""Telemetry data preparation, missing-data masking, and suitability validation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class PreprocessedTelemetry:
    dataframe: pd.DataFrame
    data_matrix: np.ndarray
    data_mask: np.ndarray
    variable_names: list[str]
    preprocessing_summary: dict[str, Any]
    suitable: bool
    missing_requirements: list[str]


def preprocess_telemetry(
    records: list[dict[str, Any]],
    expected_variables: list[str] | tuple[str, ...],
    *,
    sampling_interval_seconds: int | None = None,
    cutoff_timestamp: datetime | None = None,
    min_observations: int = 30,
) -> PreprocessedTelemetry:
    """Validate, order, mask, and check suitability without fabricating missing values."""
    operations: list[str] = []
    missing_requirements: list[str] = []

    if not records:
        return PreprocessedTelemetry(
            dataframe=pd.DataFrame(),
            data_matrix=np.empty((0, 0)),
            data_mask=np.empty((0, 0), dtype=int),
            variable_names=[],
            preprocessing_summary={"operations": ["empty_input"], "raw_count": 0},
            suitable=False,
            missing_requirements=["At least 30 telemetry records are required."],
        )

    df = pd.DataFrame([dict(r) for r in records])
    raw_count = len(df)

    # 1. Timestamp validation & ordering
    if "timestamp" not in df.columns:
        missing_requirements.append("Missing required 'timestamp' column.")
        return PreprocessedTelemetry(
            dataframe=df,
            data_matrix=np.empty((0, 0)),
            data_mask=np.empty((0, 0), dtype=int),
            variable_names=[],
            preprocessing_summary={"operations": operations, "raw_count": raw_count},
            suitable=False,
            missing_requirements=missing_requirements,
        )

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    invalid_ts = int(df["timestamp"].isna().sum())
    if invalid_ts > 0:
        df = df.dropna(subset=["timestamp"])
        operations.append(f"dropped_{invalid_ts}_invalid_timestamps")

    # Prevent future data leakage
    if cutoff_timestamp is not None:
        cutoff_ts = pd.Timestamp(cutoff_timestamp)
        if cutoff_ts.tzinfo is None:
            cutoff_ts = cutoff_ts.tz_localize("UTC")
        before_leak = len(df)
        df = df[df["timestamp"] <= cutoff_ts]
        dropped_future = before_leak - len(df)
        if dropped_future > 0:
            operations.append(f"filtered_{dropped_future}_future_records_after_cutoff")

    df = df.sort_values("timestamp").reset_index(drop=True)
    operations.append("sorted_by_timestamp_ascending")

    # 2. Duplicate timestamps
    dup_count = int(df["timestamp"].duplicated().sum())
    if dup_count > 0:
        df = df.drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)
        operations.append(f"deduplicated_{dup_count}_timestamps_keep_last")

    # 3. Check irregular intervals & optional resampling (no silent fabrication: NaNs preserved)
    if len(df) >= 3:
        diffs = df["timestamp"].diff().dropna().dt.total_seconds()
        unique_diffs = diffs.round(2).nunique()
        if unique_diffs > 1:
            operations.append("detected_irregular_sampling_intervals")

    if sampling_interval_seconds is not None and len(df) >= 2:
        df = (
            df.set_index("timestamp")
            .resample(f"{sampling_interval_seconds}s")
            .mean(numeric_only=True)
            .reset_index()
        )
        operations.append(f"resampled_to_{sampling_interval_seconds}s_preserving_nans")

    # 4. Coerce expected metric columns to numeric & detect missing/constant columns
    present_vars = [v for v in expected_variables if v in df.columns]
    missing_vars = [v for v in expected_variables if v not in df.columns]
    if missing_vars:
        missing_requirements.append(f"Missing expected variables: {', '.join(missing_vars)}")

    constant_vars: list[str] = []
    usable_vars: list[str] = []
    for var in present_vars:
        df[var] = pd.to_numeric(df[var], errors="coerce")
        non_null = df[var].dropna()
        if len(non_null) == 0 or non_null.nunique() <= 1 or float(non_null.std(ddof=0)) < 1e-9:
            constant_vars.append(var)
        else:
            usable_vars.append(var)

    if constant_vars:
        operations.append(f"excluded_constant_variables:{','.join(constant_vars)}")
        missing_requirements.append(
            f"Constant or all-missing variables excluded: {', '.join(constant_vars)}"
        )

    # Build numeric matrix + Tigramite mask (1 = missing, 0 = observed)
    if usable_vars:
        raw_matrix = df[usable_vars].to_numpy(dtype=float)
        data_mask = np.isnan(raw_matrix).astype(int)
        # Keep original df untouched with NaNs; Tigramite receives mask + 0.0 placeholder at masked positions
        tigramite_matrix = np.where(np.isnan(raw_matrix), 0.0, raw_matrix)
        missing_cell_count = int(data_mask.sum())
        if missing_cell_count > 0:
            operations.append(f"masked_{missing_cell_count}_missing_cells_without_fabrication")
    else:
        tigramite_matrix = np.empty((len(df), 0), dtype=float)
        data_mask = np.empty((len(df), 0), dtype=int)
        missing_cell_count = 0

    complete_rows = int(df[usable_vars].dropna().shape[0]) if usable_vars else 0
    if len(usable_vars) < 2:
        missing_requirements.append("At least 2 non-constant numeric variables are required.")
    if complete_rows < min_observations:
        missing_requirements.append(
            f"Insufficient complete observations: {complete_rows} < {min_observations} required."
        )

    suitable = len(usable_vars) >= 2 and complete_rows >= min_observations
    summary = {
        "raw_count": raw_count,
        "processed_rows": len(df),
        "complete_rows": complete_rows,
        "usable_variables": usable_vars,
        "constant_variables_excluded": constant_vars,
        "missing_variables": missing_vars,
        "missing_cells_masked": missing_cell_count,
        "operations": operations,
    }

    return PreprocessedTelemetry(
        dataframe=df,
        data_matrix=tigramite_matrix,
        data_mask=data_mask,
        variable_names=usable_vars,
        preprocessing_summary=summary,
        suitable=suitable,
        missing_requirements=missing_requirements,
    )
