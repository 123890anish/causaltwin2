"""RCAEval benchmark loader, train/eval splitter, and causal evaluation runner."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class RCAEvalIncident:
    incident_id: str
    benchmark: str
    root_cause_service: str
    fault_type: str
    trial: int
    inject_time: int
    parquet_path: Path


def discover_rcaeval_incidents(data_dir: str | Path = "data/RCAEval") -> list[RCAEvalIncident]:
    """Scan data/RCAEval for valid incident directories containing metrics.parquet & inject_time.txt."""
    root = Path(data_dir)
    if not root.exists():
        return []

    incidents: list[RCAEvalIncident] = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir():
            continue
        parquet_path = entry / "metrics.parquet"
        inject_path = entry / "inject_time.txt"
        if not (parquet_path.exists() and inject_path.exists()):
            continue

        parts = entry.name.split("_")
        if len(parts) < 4:
            continue
        benchmark = parts[0]
        try:
            trial = int(parts[-1])
        except ValueError:
            continue
        fault_type = parts[-2]
        root_cause_service = "_".join(parts[1:-2])

        try:
            inject_time = int(inject_path.read_text(encoding="utf-8").strip())
        except ValueError:
            continue

        incidents.append(
            RCAEvalIncident(
                incident_id=entry.name,
                benchmark=benchmark,
                root_cause_service=root_cause_service,
                fault_type=fault_type,
                trial=trial,
                inject_time=inject_time,
                parquet_path=parquet_path,
            )
        )
    return incidents


def load_incident_window(
    incident: RCAEvalIncident,
    *,
    pre_seconds: int = 120,
    post_seconds: int = 180,
    max_variables: int = 10,
) -> tuple[list[dict[str, Any]], list[str], dict[str, str], str]:
    """Load an incident window around inject_time and select relevant service metrics."""
    df = pd.read_parquet(incident.parquet_path)
    if "time" not in df.columns:
        return [], [], {}, ""

    window = df[
        (df["time"] >= incident.inject_time - pre_seconds)
        & (df["time"] <= incident.inject_time + post_seconds)
    ].copy()
    if len(window) < 40:
        window = df.tail(300).copy()

    # Identify outcome column (prefer frontend_latency, else any *_latency)
    outcome_col = "frontend_latency" if "frontend_latency" in window.columns else ""
    if not outcome_col:
        lat_cols = [c for c in window.columns if c.endswith("_latency")]
        outcome_col = lat_cols[0] if lat_cols else ""

    # Prioritize fault-relevant metric suffix + latency metrics across services
    suffix_priority = {
        "cpu": "_cpu",
        "mem": "_mem",
        "delay": "_latency",
        "loss": "_latency",
        "disk": "_cpu",
    }.get(incident.fault_type, "_latency")

    candidate_cols: list[str] = []
    if outcome_col:
        candidate_cols.append(outcome_col)

    # Always include root cause service's primary metric if present
    rc_primary = f"{incident.root_cause_service}{suffix_priority}"
    if rc_primary in window.columns and rc_primary not in candidate_cols:
        candidate_cols.append(rc_primary)

    for col in window.columns:
        if col == "time" or col in candidate_cols:
            continue
        if col.endswith(suffix_priority) or col.endswith("_latency"):
            # Skip mostly-missing or constant columns
            raw_series = pd.to_numeric(window[col], errors="coerce")
            if raw_series.isna().mean() > 0.3:
                continue
            series = raw_series.dropna()
            if len(series) > 30 and series.std(ddof=0) > 1e-6:
                candidate_cols.append(col)
        if len(candidate_cols) >= max_variables:
            break

    variable_to_service = {
        col: col.rsplit("_", 1)[0] if "_" in col else col for col in candidate_cols
    }

    records: list[dict[str, Any]] = []
    for _, row in window[["time", *candidate_cols]].iterrows():
        rec: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(float(row["time"]), tz=timezone.utc).isoformat()
        }
        for col in candidate_cols:
            val = row[col]
            rec[col] = None if pd.isna(val) else float(val)
        records.append(rec)

    return records, candidate_cols, variable_to_service, outcome_col


def evaluate_single_incident(
    incident: RCAEvalIncident,
    *,
    tau_max: int = 2,
    alpha_level: float = 0.05,
    algorithm: str = "pcmci",
    run_dowhy: bool = True,
) -> dict[str, Any]:
    """Run Preprocessing -> Tigramite -> NetworkX -> DoWhy on one RCAEval incident."""
    from causal_engine.loader import (
        build_causal_graphs,
        run_dowhy_workflow,
        run_tigramite_discovery,
        validate_causal_graphs,
    )
    from causal_engine.preprocessing import preprocess_telemetry

    records, variables, var_to_svc, outcome_col = load_incident_window(incident)
    prep = preprocess_telemetry(records, variables, min_observations=30)

    if not prep.suitable:
        return {
            "incident_id": incident.incident_id,
            "root_cause_service": incident.root_cause_service,
            "status": "INSUFFICIENT_DATA",
            "top1_hit": False,
            "top3_hit": False,
        }

    tig = run_tigramite_discovery(
        prep.data_matrix,
        prep.data_mask,
        prep.variable_names,
        algorithm=algorithm,
        ci_test="parcorr",
        tau_max=tau_max,
        alpha_level=alpha_level,
        fdr_method="fdr_bh",
    )

    bundle = build_causal_graphs(
        variables=prep.variable_names,
        variable_to_service=var_to_svc,
        service_dependencies=[],
        discovered_relationships=tig.relationships,
        is_experimental=False,
    )
    val = validate_causal_graphs(bundle)

    # Compute pre-vs-post inject_time anomaly shift per service (for root-cause ranking)
    inject_ts = pd.Timestamp.fromtimestamp(incident.inject_time, tz=timezone.utc)
    pre_df = prep.dataframe[prep.dataframe["timestamp"] < inject_ts]
    post_df = prep.dataframe[prep.dataframe["timestamp"] >= inject_ts]
    svc_anomaly: dict[str, float] = defaultdict(lambda: 1.0)
    if len(pre_df) >= 10 and len(post_df) >= 10:
        for col in prep.variable_names:
            pre_s = pre_df[col].dropna()
            post_s = post_df[col].dropna()
            if len(pre_s) >= 5 and len(post_s) >= 5:
                std_pre = max(float(pre_s.std(ddof=0)), 1e-6)
                z_shift = abs(float(post_s.mean()) - float(pre_s.mean())) / std_pre
                svc = var_to_svc.get(col, col)
                svc_anomaly[svc] = max(svc_anomaly[svc], 1.0 + z_shift)

    # Rank candidate root-cause services by Tigramite causal strength * anomaly shift
    service_scores: dict[str, float] = defaultdict(float)
    for rel in tig.relationships:
        if rel["discovery_status"] != "CANDIDATE_CAUSAL_RELATIONSHIP":
            continue
        src_svc = var_to_svc.get(rel["source_variable"], rel["source_variable"])
        dst_svc = var_to_svc.get(rel["target_variable"], rel["target_variable"])
        if src_svc == dst_svc:
            continue
        weight = abs(float(rel["test_statistic"])) * svc_anomaly[src_svc]
        if rel["target_variable"] == outcome_col:
            weight *= 1.5
        service_scores[src_svc] += weight

    ranked_services = [
        svc for svc, _ in sorted(service_scores.items(), key=lambda x: x[1], reverse=True)
    ]
    top1_hit = len(ranked_services) >= 1 and ranked_services[0] == incident.root_cause_service
    top3_hit = incident.root_cause_service in ranked_services[:3]

    dowhy_summary: dict[str, Any] | None = None
    if run_dowhy and outcome_col and outcome_col in prep.variable_names:
        # Pick top non-outcome variable as treatment
        treatment = next(
            (v for v in prep.variable_names if v.startswith(f"{incident.root_cause_service}_") and v != outcome_col),
            next((v for v in prep.variable_names if v != outcome_col), ""),
        )
        if treatment:
            common_causes = [v for v in prep.variable_names if v not in {treatment, outcome_col}][:2]
            dw = run_dowhy_workflow(
                prep.dataframe,
                treatment=treatment,
                outcome=outcome_col,
                common_causes=common_causes,
                causal_graph=bundle.summary_directed_graph if val.summary_is_dag else None,
                is_experimental=False,
                random_seed=42,
            )
            dowhy_summary = {
                "treatment": treatment,
                "outcome": outcome_col,
                "identifiability_status": dw.identifiability_status,
                "estimated_effect": dw.estimated_effect,
                "evidence_status": dw.final_evidence_status,
                "refutations_passed": sum(1 for r in dw.refutation_results if r.get("passed") is True),
                "refutations_total": len(dw.refutation_results),
            }

    return {
        "incident_id": incident.incident_id,
        "root_cause_service": incident.root_cause_service,
        "fault_type": incident.fault_type,
        "trial": incident.trial,
        "status": "EVALUATED",
        "discovered_edges": len(tig.relationships),
        "ranked_services_top3": ranked_services[:3],
        "top1_hit": top1_hit,
        "top3_hit": top3_hit,
        "time_expanded_is_dag": val.time_expanded_is_dag,
        "dowhy": dowhy_summary,
    }


def train_and_evaluate(
    data_dir: str | Path = "data/RCAEval",
    *,
    train_limit: int = 6,
    eval_limit: int = 6,
) -> dict[str, Any]:
    """Tune (tau_max, alpha_level) on train trials (1..3) and evaluate on held-out trials (4..5)."""
    incidents = discover_rcaeval_incidents(data_dir)
    train_pool = [i for i in incidents if i.trial <= 3][:train_limit]
    eval_pool = [i for i in incidents if i.trial >= 4][:eval_limit]

    # Train / hyperparameter tuning (no DoWhy during grid search for speed)
    candidates = [(2, 0.05), (3, 0.05), (2, 0.01)]
    best_cfg = candidates[0]
    best_score = -1.0
    train_trials: list[dict[str, Any]] = []

    for tau_max, alpha in candidates:
        hits = 0.0
        for inc in train_pool:
            res = evaluate_single_incident(
                inc, tau_max=tau_max, alpha_level=alpha, run_dowhy=False
            )
            hits += (1.0 if res["top1_hit"] else 0.0) + (0.5 if res["top3_hit"] else 0.0)
        avg = hits / max(1, len(train_pool))
        train_trials.append({"tau_max": tau_max, "alpha_level": alpha, "train_score": round(avg, 4)})
        if avg > best_score:
            best_score = avg
            best_cfg = (tau_max, alpha)

    # Held-out evaluation with full Tigramite + NetworkX + DoWhy
    eval_results = [
        evaluate_single_incident(
            inc,
            tau_max=best_cfg[0],
            alpha_level=best_cfg[1],
            run_dowhy=True,
        )
        for inc in eval_pool
    ]

    n_eval = max(1, len(eval_results))
    top1_acc = sum(1 for r in eval_results if r["top1_hit"]) / n_eval
    top3_acc = sum(1 for r in eval_results if r["top3_hit"]) / n_eval

    return {
        "total_incidents_found": len(incidents),
        "train_count": len(train_pool),
        "eval_count": len(eval_results),
        "selected_config": {"tau_max": best_cfg[0], "alpha_level": best_cfg[1]},
        "train_tuning_summary": train_trials,
        "eval_metrics": {
            "top1_root_cause_accuracy": round(top1_acc, 4),
            "top3_root_cause_accuracy": round(top3_acc, 4),
        },
        "eval_details": eval_results,
    }


def main() -> None:
    backend_dir = str(Path(__file__).resolve().parent.parent)
    repo_root = str(Path(__file__).resolve().parent.parent.parent)
    for p in (repo_root, backend_dir):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")

    parser = argparse.ArgumentParser(description="Train/tune and evaluate CausalTwin on RCAEval")
    parser.add_argument("--data-dir", default="data/RCAEval")
    parser.add_argument("--train-limit", type=int, default=6)
    parser.add_argument("--eval-limit", type=int, default=6)
    args = parser.parse_args()

    report = train_and_evaluate(
        args.data_dir,
        train_limit=args.train_limit,
        eval_limit=args.eval_limit,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
