"""Step 2B automated verification tests for RCAEval preprocessing."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from chronous.rcaeval_preprocess import (
    CTX_LEN,
    MIN_SEG_LEN,
    PRED_LEN,
    run_rcaeval_preprocessing,
)


def test_step2b_outputs_exist_and_zero_group_leakage() -> None:
    out_root = Path("data/processed/rcaeval")
    manifest_path = out_root / "preprocessing_manifest.json"
    split_path = out_root / "split_manifest.csv"
    assert manifest_path.exists()
    assert split_path.exists()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["total_incidents_discovered"] == 735
    assert manifest["usable_incidents"] > 0

    split_df = pd.read_csv(split_path)
    tr_fams = set(split_df[split_df["partition"] == "train"]["family_key"])
    va_fams = set(split_df[split_df["partition"] == "validation"]["family_key"])
    te_fams = set(split_df[split_df["partition"] == "test"]["family_key"])
    assert len(tr_fams & va_fams) == 0
    assert len(tr_fams & te_fams) == 0
    assert len(va_fams & te_fams) == 0


def test_step2b_processed_parquets_clean_sorted_units_and_no_leakage_cols() -> None:
    expected_units = {"cpu": "%", "mem": "MB", "latency_p50": "ms", "latency_p90": "ms"}
    forbidden_cols = {"fault_active", "inject_time", "fault_type", "root_cause_service"}

    for part in ("train", "validation", "test"):
        pq = Path(f"data/processed/rcaeval/{part}/{part}_timeseries.parquet")
        assert pq.exists()
        df = pd.read_parquet(pq)
        assert not df.empty
        assert forbidden_cols.isdisjoint(set(df.columns))

        # No NaN or inf in target
        vals = df["target"].to_numpy(dtype=float)
        assert not np.isnan(vals).any()
        assert not np.isinf(vals).any()

        # Documented units
        for m_name, unit in df.groupby("metric_name")["metric_unit"].first().items():
            assert expected_units[str(m_name)] == str(unit)

        # Sample check across items: sorted timestamps, unique timestamps, len >= 268, non-constant
        for _, g in list(df.groupby("item_id", sort=False))[:50]:
            assert len(g) >= MIN_SEG_LEN
            assert g["timestamp"].is_monotonic_increasing
            assert not g["timestamp"].duplicated().any()
            assert float(g["target"].std(ddof=0)) > 1e-9


def test_step2b_preprocessing_is_reproducible_and_preserves_input(tmp_path: Path) -> None:
    out1 = tmp_path / "run1"
    rep1 = tmp_path / "rep1"
    out2 = tmp_path / "run2"
    rep2 = tmp_path / "rep2"

    m1 = run_rcaeval_preprocessing(
        input_dir="data/RCAEval",
        output_dir=out1,
        reports_dir=rep1,
        max_incidents=15,
        seed=42,
    )
    m2 = run_rcaeval_preprocessing(
        input_dir="data/RCAEval",
        output_dir=out2,
        reports_dir=rep2,
        max_incidents=15,
        seed=42,
    )
    assert m1["usable_segments_per_partition"] == m2["usable_segments_per_partition"]
    assert m1["usable_windows_per_partition"] == m2["usable_windows_per_partition"]
    assert m1["source_hashes"] == m2["source_hashes"]
    assert CTX_LEN == 256 and PRED_LEN == 12
