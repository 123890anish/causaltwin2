"""Dataset loaders for processed RCAEval Parquet partitions (read-only, leakage-free)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from causaltwin.cloudlstm.preprocessing import handle_missing_values
from causaltwin.cloudlstm.schema import RCAEVAL_TARGET_FEATURES, build_feature_schema
from causaltwin.cloudlstm.windows import EpisodeSeries


def compute_file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_rcaeval_multivariate_series(
    parquet_path: str | Path,
    *,
    features: Sequence[str] = RCAEVAL_TARGET_FEATURES,
    max_series: int | None = None,
    min_length: int = 268,
) -> list[EpisodeSeries]:
    """Load and pivot long-format RCAEval parquet into multivariate EpisodeSeries per (scenario_id, service_id)."""
    schema = build_feature_schema(features, features)
    path = Path(parquet_path)
    if not path.exists():
        raise FileNotFoundError(f"RCAEval parquet not found: {path}")

    df = pd.read_parquet(
        path,
        columns=["timestamp", "target", "scenario_id", "service_id", "metric_name"],
    )
    df = df[df["metric_name"].isin(schema.input_features)].copy()
    if df.empty:
        return []

    # Filter to (scenario_id, service_id) pairs that have all requested features, then unstack vectorized
    req_set = set(schema.input_features)
    df = df.dropna(subset=["timestamp", "target"])
    svc_metrics = df.groupby(["scenario_id", "service_id"], sort=False)["metric_name"].nunique()
    valid_pairs = svc_metrics[svc_metrics == len(req_set)].index
    if len(valid_pairs) == 0:
        return []

    df = df.set_index(["scenario_id", "service_id"]).loc[valid_pairs].reset_index()
    piv_all = (
        df.groupby(["scenario_id", "service_id", "timestamp", "metric_name"], sort=False)["target"]
        .mean()
        .unstack("metric_name")
        .reindex(columns=list(schema.input_features))
        .sort_index()
    )

    series_list: list[EpisodeSeries] = []
    for (scenario_id, service_id), piv in piv_all.groupby(level=[0, 1], sort=True):
        if len(piv) < min_length:
            continue

        raw_vals = piv.to_numpy(dtype=np.float32)
        try:
            clean_vals, obs_mask, _ = handle_missing_values(raw_vals, allow_within_window_ffill=0)
        except ValueError:
            continue

        ts_strs = [str(t) for t in piv.index.get_level_values(2).tolist()]
        series_list.append(
            EpisodeSeries(
                episode_id=str(scenario_id),
                service_id=str(service_id),
                timestamps=ts_strs,
                values=clean_vals,
                obs_mask=obs_mask,
                feature_names=schema.input_features,
            )
        )
        if max_series is not None and len(series_list) >= max_series:
            break

    return series_list
