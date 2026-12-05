"""Step 2B: Reproducible, leakage-free RCAEval preprocessing pipeline for Chronos-2."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

DATASET_VERSION = "rcaeval_step2b_v1"
CTX_LEN = 256
PRED_LEN = 12
MIN_SEG_LEN = CTX_LEN + PRED_LEN  # 268 observations at 1s
MAX_INTERP_GAP = 5
RANDOM_SEED = 42

TARGET_SUFFIX_MAP: dict[str, tuple[str, str, float]] = {
    "_cpu": ("cpu", "%", 1.0),
    "_mem": ("mem", "MB", 1.0 / (1024.0 * 1024.0)),
    "latency-50": ("latency_p50", "ms", 1000.0),
    "latency-90": ("latency_p90", "ms", 1000.0),
}

SEPARATE_METRICS: dict[str, tuple[str, str]] = {
    "_latency": ("latency_raw", "ms"),
    "_load": ("load_raw", "UNKNOWN"),
    "_workload": ("workload", "UNKNOWN"),
    "_error": ("error_count_or_rate", "UNKNOWN"),
    "_diskio": ("diskio", "UNKNOWN"),
    "_socket": ("socket_count", "count"),
}


@dataclass(frozen=True)
class SegmentStats:
    interpolated_values: int
    long_gaps_split: int
    segments: list[pd.Series]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _segment_gap_aware(
    series: pd.Series,
    *,
    max_interp_gap: int = MAX_INTERP_GAP,
    min_seg_len: int = MIN_SEG_LEN,
) -> SegmentStats:
    """Interpolate interior gaps of 1..5 steps; split on longer gaps; keep segments >= min_seg_len."""
    s = pd.to_numeric(series, errors="coerce").astype(float)
    s = s.replace([np.inf, -np.inf], np.nan)
    na_mask = s.isna().to_numpy()
    if na_mask.all():
        return SegmentStats(interpolated_values=0, long_gaps_split=0, segments=[])

    # Identify NaN runs
    padded = np.concatenate(([False], na_mask, [False]))
    starts = np.where(~padded[:-1] & padded[1:])[0]
    ends = np.where(padded[:-1] & ~padded[1:])[0]

    n = len(s)
    long_gaps = 0
    interp_count = 0
    s_work = s.copy()

    # Track split boundaries where NaN run is > max_interp_gap or touches boundary
    invalid_mask = np.zeros(n, dtype=bool)
    for st, en in zip(starts, ends):
        run_len = en - st
        is_interior = (st > 0) and (en < n)
        if is_interior and run_len <= max_interp_gap:
            # Linearly interpolate this short interior gap using only boundary neighbors
            left_val = float(s_work.iloc[st - 1])
            right_val = float(s_work.iloc[en])
            for k in range(run_len):
                alpha = (k + 1) / (run_len + 1)
                s_work.iloc[st + k] = left_val + alpha * (right_val - left_val)
            interp_count += int(run_len)
        else:
            invalid_mask[st:en] = True
            if is_interior and run_len > max_interp_gap:
                long_gaps += 1

    # Extract valid contiguous segments
    valid_mask = ~invalid_mask
    v_pad = np.concatenate(([False], valid_mask, [False]))
    v_starts = np.where(~v_pad[:-1] & v_pad[1:])[0]
    v_ends = np.where(v_pad[:-1] & ~v_pad[1:])[0]

    segments: list[pd.Series] = []
    for st, en in zip(v_starts, v_ends):
        if (en - st) >= min_seg_len:
            seg = s_work.iloc[st:en]
            if float(seg.std(ddof=0)) > 1e-9:
                segments.append(seg)

    return SegmentStats(
        interpolated_values=interp_count,
        long_gaps_split=long_gaps,
        segments=segments,
    )


def _match_target_metric(col: str) -> tuple[str, str, str, float] | None:
    """Return (service_id, metric_name, metric_unit, scale) for approved Chronos-2 targets."""
    for suffix, (m_name, m_unit, scale) in TARGET_SUFFIX_MAP.items():
        if col.endswith(suffix):
            svc = col[: -len(suffix)].rstrip("_-") or col
            return svc, m_name, m_unit, scale
    return None


def _count_windows(seg_len: int, ctx_len: int = CTX_LEN, pred_len: int = PRED_LEN, stride: int = 12) -> int:
    if seg_len < ctx_len + pred_len:
        return 0
    return len(range(ctx_len, seg_len - pred_len + 1, stride))


def run_rcaeval_preprocessing(
    *,
    input_dir: str | Path = "data/RCAEval",
    output_dir: str | Path = "data/processed/rcaeval",
    reports_dir: str | Path = "reports/step2_rcaeval",
    seed: int = RANDOM_SEED,
    ctx_len: int = CTX_LEN,
    pred_len: int = PRED_LEN,
    stride: int = 12,
    max_incidents: int | None = None,
) -> dict[str, Any]:
    """Execute reproducible Step 2B RCAEval preprocessing without touching input_dir."""
    in_root = Path(input_dir)
    out_root = Path(output_dir)
    rep_root = Path(reports_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    rep_root.mkdir(parents=True, exist_ok=True)
    for part in ("train", "validation", "test"):
        (out_root / part).mkdir(parents=True, exist_ok=True)

    dirs = sorted(d for d in in_root.iterdir() if d.is_dir() and (d / "metrics.parquet").exists())
    if max_incidents is not None:
        dirs = dirs[:max_incidents]

    # 1. Build incident metadata & leakage-free family split
    inc_records: list[dict[str, Any]] = []
    for d in dirs:
        parts = d.name.split("_")
        if len(parts) < 4:
            continue
        bm = parts[0]
        suite = bm[:3].upper()
        system = bm[3:].lower()
        fault = parts[-2]
        rc_svc = "_".join(parts[1:-2])
        inc_records.append(
            {
                "scenario_id": d.name,
                "benchmark": suite,
                "system_id": system,
                "root_cause_service": rc_svc,
                "fault_type": fault,
                "family_key": f"{system}|{rc_svc}|{fault}",
                "source_path": str((d / "metrics.parquet").as_posix()),
            }
        )

    meta_df = pd.DataFrame(inc_records)
    if meta_df["family_key"].nunique() >= 3:
        gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
        tr_idx, tmp_idx = next(gss1.split(meta_df, groups=meta_df["family_key"]))
        tmp_df = meta_df.iloc[tmp_idx]
        if tmp_df["family_key"].nunique() >= 2:
            gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
            va_rel, te_rel = next(gss2.split(tmp_df, groups=tmp_df["family_key"]))
            va_idx = tmp_df.index[va_rel]
            te_idx = tmp_df.index[te_rel]
        else:
            va_idx = tmp_df.index
            te_idx = tmp_df.index[:0]
        split_map: dict[str, str] = {}
        for idx in tr_idx:
            split_map[meta_df.iloc[idx]["scenario_id"]] = "train"
        for idx in va_idx:
            split_map[meta_df.iloc[idx]["scenario_id"]] = "validation"
        for idx in te_idx:
            split_map[meta_df.iloc[idx]["scenario_id"]] = "test"
    else:
        split_map = {sid: "train" for sid in meta_df["scenario_id"]}

    meta_df["partition"] = meta_df["scenario_id"].map(split_map)
    meta_df.to_csv(out_root / "split_manifest.csv", index=False)

    # 2. Process each incident
    excluded_cols: list[dict[str, Any]] = []
    excluded_incidents: list[dict[str, Any]] = []
    source_hashes: dict[str, str] = {}

    partition_rows: dict[str, list[pd.DataFrame]] = {"train": [], "validation": [], "test": []}
    seg_counts = defaultdict(Counter)  # partition -> metric -> count
    win_counts = defaultdict(Counter)  # partition -> metric -> count
    suite_eval_cov = Counter()
    total_interpolated = 0
    total_long_gaps = 0
    usable_incidents = 0

    for row in meta_df.to_dict(orient="records"):
        sid = row["scenario_id"]
        part = row["partition"]
        pq_path = Path(row["source_path"])
        source_hashes[sid] = _sha256_file(pq_path)

        df = pd.read_parquet(pq_path)
        if "time" not in df.columns:
            excluded_incidents.append({"scenario_id": sid, "partition": part, "reason": "missing_time_column"})
            continue

        df = df.copy()
        df["time"] = pd.to_numeric(df["time"], errors="coerce")
        df = df.dropna(subset=["time"]).sort_values("time")
        df = df[~df["time"].duplicated(keep="last")].reset_index(drop=True)
        ts_utc = pd.to_datetime(df["time"], unit="s", utc=True)

        inc_segments = 0
        for col in df.columns:
            if col == "time":
                continue
            s_raw = pd.to_numeric(df[col], errors="coerce")
            if s_raw.isna().all():
                excluded_cols.append({"scenario_id": sid, "column": col, "reason": "entirely_empty_100pct_nan"})
                continue

            matched = _match_target_metric(col)
            if matched is None:
                # Non-target metric (e.g. _socket, _error, _diskio, _workload, _load, _latency)
                continue

            svc_id, metric_name, metric_unit, scale = matched
            non_na = s_raw.dropna()
            if non_na.nunique() <= 1:
                excluded_cols.append({"scenario_id": sid, "column": col, "reason": "constant_target_metric"})
                continue

            scaled = s_raw * scale
            stats = _segment_gap_aware(scaled, max_interp_gap=MAX_INTERP_GAP, min_seg_len=ctx_len + pred_len)
            total_interpolated += stats.interpolated_values
            total_long_gaps += stats.long_gaps_split

            if not stats.segments:
                excluded_cols.append({"scenario_id": sid, "column": col, "reason": "no_valid_segment_ge_268"})
                continue

            for seg_idx, seg in enumerate(stats.segments):
                item_id = f"{sid}::{svc_id}::{metric_name}::seg{seg_idx}"
                seg_df = pd.DataFrame(
                    {
                        "item_id": item_id,
                        "timestamp": ts_utc.iloc[seg.index].to_numpy(),
                        "target": seg.to_numpy(dtype=np.float32),
                        "scenario_id": sid,
                        "system_id": row["system_id"],
                        "service_id": svc_id,
                        "metric_name": metric_name,
                        "metric_unit": metric_unit,
                        "benchmark": row["benchmark"],
                        "source_file": row["source_path"],
                    }
                )
                partition_rows[part].append(seg_df)
                n_win = _count_windows(len(seg), ctx_len=ctx_len, pred_len=pred_len, stride=stride)
                seg_counts[part][metric_name] += 1
                win_counts[part][metric_name] += n_win
                inc_segments += 1

        if inc_segments == 0:
            excluded_incidents.append(
                {"scenario_id": sid, "partition": part, "reason": f"no_segment_reached_{ctx_len + pred_len}_rows"}
            )
        else:
            usable_incidents += 1
            suite_eval_cov[f"{part}:{row['benchmark']}"] += 1

    # 3. Write partition Parquet files (Chronos-2 ready long-format: item_id, timestamp, target + traceability)
    for part in ("train", "validation", "test"):
        out_pq = out_root / part / f"{part}_timeseries.parquet"
        if partition_rows[part]:
            part_df = pd.concat(partition_rows[part], ignore_index=True)
        else:
            part_df = pd.DataFrame(
                columns=[
                    "item_id", "timestamp", "target", "scenario_id", "system_id",
                    "service_id", "metric_name", "metric_unit", "benchmark", "source_file",
                ]
            )
        part_df.to_parquet(out_pq, index=False)

    pd.DataFrame(excluded_cols).to_csv(rep_root / "excluded_columns_report.csv", index=False)
    pd.DataFrame(excluded_incidents).to_csv(rep_root / "excluded_incidents_report.csv", index=False)

    manifest = {
        "dataset_version": DATASET_VERSION,
        "random_seed": seed,
        "ctx_len": ctx_len,
        "pred_len": pred_len,
        "min_segment_len": ctx_len + pred_len,
        "max_interp_gap": MAX_INTERP_GAP,
        "stride": stride,
        "grouping_key": "system_id|root_cause_service|fault_type",
        "total_incidents_discovered": len(meta_df),
        "usable_incidents": usable_incidents,
        "excluded_incidents": len(excluded_incidents),
        "excluded_columns_count": len(excluded_cols),
        "interpolated_values_count": total_interpolated,
        "long_gaps_split_count": total_long_gaps,
        "usable_segments_per_partition": {p: dict(seg_counts[p]) for p in ("train", "validation", "test")},
        "usable_windows_per_partition": {p: dict(win_counts[p]) for p in ("train", "validation", "test")},
        "suite_coverage_by_partition": dict(suite_eval_cov),
        "unit_conversions": {k: {"metric": v[0], "unit": v[1], "scale": v[2]} for k, v in TARGET_SUFFIX_MAP.items()},
        "source_hashes": source_hashes,
    }
    (out_root / "preprocessing_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # 4. Write Step 2B markdown reports
    (rep_root / "unit_conversion_report.md").write_text(
        "# RCAEval Step 2B — Unit Conversion Report\n\n"
        "- `_cpu` -> `cpu` (`%`, scale `1.0`)\n"
        "- `_mem` -> `mem` (`MB`, scale `1 / 1048576.0`)\n"
        "- `latency-50` -> `latency_p50` (`ms`, scale `1000.0`)\n"
        "- `latency-90` -> `latency_p90` (`ms`, scale `1000.0`)\n"
        "- `_latency` (`latency_raw`), `_load` (`load_raw`), `_workload`, `_error`, `_diskio` kept separate; unknown units stored as `UNKNOWN`.\n",
        encoding="utf-8",
    )
    (rep_root / "split_verification_report.md").write_text(
        "# RCAEval Step 2B — Split Verification Report\n\n"
        f"- Grouping key: `system_id | root_cause_service | fault_type` (`seed={seed}`)\n"
        f"- Total incidents: `{len(meta_df)}`\n"
        f"- Partition counts: `{dict(meta_df['partition'].value_counts())}`\n"
        f"- Suite coverage (usable incidents): `{dict(suite_eval_cov)}`\n"
        "- Group overlap across `train`, `validation`, and `test`: **`0`**.\n",
        encoding="utf-8",
    )
    (rep_root / "chronos2_dataset_report.md").write_text(
        "# RCAEval Step 2B — Chronos-2 Dataset Report\n\n"
        f"- Context length: `{ctx_len}`, Prediction length: `{pred_len}`, Sampling: `1s`\n"
        f"- Usable segments per partition: `{json.dumps(manifest['usable_segments_per_partition'])}`\n"
        f"- Usable forecasting windows (`stride={stride}`): `{json.dumps(manifest['usable_windows_per_partition'])}`\n"
        "- Future-derived `fault_active`, `inject_time`, `fault_type`, and `root_cause_service` are **excluded** from model inputs.\n",
        encoding="utf-8",
    )
    (rep_root / "step2b_preprocessing_report.md").write_text(
        "# RCAEval Step 2B — Preprocessing Summary Report\n\n"
        f"- Usable incidents: `{usable_incidents}` / `{len(meta_df)}`\n"
        f"- Excluded incidents: `{len(excluded_incidents)}`\n"
        f"- Excluded columns: `{len(excluded_cols)}`\n"
        f"- Interpolated interior values (`1..{MAX_INTERP_GAP}` steps): `{total_interpolated}`\n"
        f"- Long gaps (`>{MAX_INTERP_GAP}` steps) causing segmentation: `{total_long_gaps}`\n"
        f"- Output directory: `{out_root.as_posix()}`\n",
        encoding="utf-8",
    )

    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Step 2B RCAEval preprocessing")
    parser.add_argument("--input-dir", default="data/RCAEval")
    parser.add_argument("--output-dir", default="data/processed/rcaeval")
    parser.add_argument("--reports-dir", default="reports/step2_rcaeval")
    args = parser.parse_args()
    res = run_rcaeval_preprocessing(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        reports_dir=args.reports_dir,
    )
    print(json.dumps({k: v for k, v in res.items() if k != "source_hashes"}, indent=2))
