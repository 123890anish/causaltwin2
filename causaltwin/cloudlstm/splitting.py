"""Deterministic group-aware episode splitting with disjointness and family-leakage checks."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def split_episodes_disjoint(
    df: pd.DataFrame,
    *,
    group_col: str = "episode_id",
    family_col: str | None = None,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Split strictly by complete episode/family group; fail closed if < 3 independent groups."""
    if df.empty:
        raise ValueError("Cannot split an empty DataFrame.")
    split_key = family_col if (family_col and family_col in df.columns) else group_col
    if split_key not in df.columns or df[split_key].isna().any():
        raise ValueError(f"Missing or null '{split_key}' column; failing closed.")

    unique_groups = df[split_key].astype(str).nunique()
    if unique_groups < 3:
        raise ValueError(f"Insufficient independent groups ({unique_groups} < 3) for train/val/test split.")

    groups = df[split_key].astype(str).values
    gss1 = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_val_idx, test_idx = next(gss1.split(df, groups=groups))

    tv_df = df.iloc[train_val_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    rel_val = val_size / max(1e-6, 1.0 - test_size)
    tv_groups = tv_df[split_key].astype(str).values
    if tv_df[split_key].astype(str).nunique() < 2:
        raise ValueError("Insufficient groups remaining for train/validation split.")

    gss2 = GroupShuffleSplit(n_splits=1, test_size=rel_val, random_state=seed + 1)
    tr_idx, val_idx = next(gss2.split(tv_df, groups=tv_groups))
    train_df = tv_df.iloc[tr_idx].reset_index(drop=True)
    val_df = tv_df.iloc[val_idx].reset_index(drop=True)

    tr_g = set(train_df[split_key].astype(str))
    va_g = set(val_df[split_key].astype(str))
    te_g = set(test_df[split_key].astype(str))
    if (tr_g & va_g) or (tr_g & te_g) or (va_g & te_g):
        raise AssertionError("Group leakage detected across train/val/test splits!")

    manifest = {
        "split_key": split_key,
        "seed": seed,
        "train_groups": sorted(tr_g),
        "val_groups": sorted(va_g),
        "test_groups": sorted(te_g),
        "disjoint_verified": True,
        "manifest_sha256": hashlib.sha256(
            json.dumps({"tr": sorted(tr_g), "va": sorted(va_g), "te": sorted(te_g)}, sort_keys=True).encode("utf-8")
        ).hexdigest(),
    }
    return train_df, val_df, test_df, manifest
