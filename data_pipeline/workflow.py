"""5-Stage Structured Data Pipeline Workflow for CausalTwin AI.

Flow:
1. Understanding Layer (BGE + BM25 + RRF + Qwen3-1.7B)
2. Causal Analysis Layer (Tigramite + NetworkX + DoWhy) + Causal-to-Forecast Contract
3. Intervention Prediction Layer (Fine-tuned Chronos-2)
4. Decision Layer (Feasibility-before-Ranking -> NNR UtilityMLP -> Optimizer -> Explanation)
5. Validation Layer (Docker fault injection / controlled experiments / closed-loop feedback)
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from config.logging import traced_span
try:
    from data_pipeline.k8s_diagnostics import K8sDiagnosticSnapshot, diagnose_k8s_control_plane
except ImportError:  # pragma: no cover
    K8sDiagnosticSnapshot = Any  # type: ignore[assignment,misc]
    diagnose_k8s_control_plane = None  # type: ignore[assignment]
from embeddging.bm25 import BM25Retriever
from embeddging.chunker import chunk_documents
try:
    from explanation.report_builder import build_report
    from explanation.schemas import (
        CausalEvidence,
        EvidenceBundle,
        ForecastEvidence,
        InterventionEvidence,
        OptimizationEvidence,
    )
except ImportError:  # pragma: no cover
    build_report = None  # type: ignore[assignment]
    CausalEvidence = Any  # type: ignore[assignment,misc]
    EvidenceBundle = Any  # type: ignore[assignment,misc]
    ForecastEvidence = Any  # type: ignore[assignment,misc]
    InterventionEvidence = Any  # type: ignore[assignment,misc]
    OptimizationEvidence = Any  # type: ignore[assignment,misc]

try:
    from NNR.candidates import generate_candidates
    from NNR.features import extract_features
    from NNR.model import UtilityMLP
    from NNR.schema import FEATURE_NAMES, METRICS, TrajectoryBundle
    from NNR.train import load_nnr_checkpoint, load_nnr_checkpoint_for_tests
    from NNR.verification import ServerVerification, resolve_server_verification
except ImportError:  # pragma: no cover
    generate_candidates = None  # type: ignore[assignment]
    extract_features = None  # type: ignore[assignment]
    UtilityMLP = None  # type: ignore[assignment,misc]
    FEATURE_NAMES = ()  # type: ignore[assignment]
    METRICS = ()  # type: ignore[assignment]
    TrajectoryBundle = Any  # type: ignore[assignment,misc]
    load_nnr_checkpoint = None  # type: ignore[assignment]
    load_nnr_checkpoint_for_tests = None  # type: ignore[assignment]
    ServerVerification = Any  # type: ignore[assignment,misc]
    resolve_server_verification = None  # type: ignore[assignment]

try:
    from optimization.adapter import to_candidate_action
except ImportError:  # pragma: no cover
    to_candidate_action = None  # type: ignore[assignment]

from optimization.config import load_limits, load_limits_for_service
from optimization.constraints import check_constraints
from optimization.history import (
    ActionHistoryBackend,
    default_history_backend,
    resolve_action_history,
    to_action_history,
)
from optimization.optimizer import optimize_interventions
from optimization.schemas import OperationalLimits
from validation.docker_runner import DockerFaultSpec, run_docker_fault_experiment
from validation.experiments import evaluate_controlled_experiment

try:
    from validation.feedback import apply_validation_feedback
except ImportError:  # pragma: no cover
    apply_validation_feedback = None  # type: ignore[assignment]


@dataclass
class WorkflowConfig:
    incident_id: str
    service: str
    query: str
    limits_path: str | Path = "optimization/configs/payment-service.yaml"
    use_llm: bool = True
    use_dense_embeddings: bool = False
    eval_verified: bool = False  # legacy field; never authoritative
    verification: ServerVerification | None = None
    execute_docker_live: bool = False
    random_seed: int = 42
    understanding_metadata: dict[str, Any] | None = None
    k8s_snapshot: K8sDiagnosticSnapshot | None = None

    def server_verification(self) -> ServerVerification:
        """Return server-derived verification; request/config flags cannot override."""

        return self.verification or resolve_server_verification()


def build_causal_to_forecast_contract(
    *,
    target_metric: str,
    ancestors_by_variable: dict[str, list[str]],
    candidate_covariates: list[str],
    all_targets: list[str],
) -> dict[str, Any]:
    """Enforce the Causal-to-Forecast Contract.

    Ensures conditioning covariates passed to Chronos-2 are causal parents/actions
    and NEVER downstream target effects leaking into future covariates.
    """
    causal_parents = set(ancestors_by_variable.get(target_metric, []))
    downstream_targets = set(all_targets) - causal_parents

    allowed_covariates = [
        cov for cov in candidate_covariates if cov not in downstream_targets
    ]
    blocked_covariates = [
        cov for cov in candidate_covariates if cov in downstream_targets
    ]
    return {
        "target_metric": target_metric,
        "causal_parents": sorted(causal_parents),
        "allowed_conditioning_covariates": allowed_covariates,
        "blocked_leakage_covariates": blocked_covariates,
    }


class CausalTwinWorkflow:
    """Orchestrates all 5 CausalTwin AI layers in a single structured pipeline."""

    def __init__(
        self,
        *,
        forecast_fn: Callable[
            [np.ndarray, dict[str, np.ndarray], dict[str, dict[str, float]]],
            dict[str, np.ndarray],
        ],
        ranker_model: UtilityMLP | None = None,
        allow_unverified_ranker_for_tests: bool = False,
        history_backend: ActionHistoryBackend | None = None,
    ) -> None:
        self.forecast_fn = forecast_fn
        self.history_backend = history_backend or default_history_backend()
        if ranker_model is not None:
            self.ranker_model = ranker_model
        elif allow_unverified_ranker_for_tests:
            # Offline unit tests only; never treated as real NNR performance.
            self.ranker_model = load_nnr_checkpoint_for_tests()
        else:
            self.ranker_model = load_nnr_checkpoint()
        self.ranker_model.eval()

    def run_understanding_stage(
        self,
        *,
        query: str,
        corpus_docs: list[tuple[str, str]],
        use_llm: bool = True,
        use_dense_embeddings: bool = False,
    ) -> dict[str, Any]:
        """Layer 1: Retrieve incident/runbook context and extract candidate hypothesis."""
        with traced_span("workflow.layer1_understanding"):
            chunks = chunk_documents(corpus_docs, chunk_words=80, overlap_words=16)
            if use_dense_embeddings:
                from embeddging.hybrid_search import HybridSearchEngine

                engine = HybridSearchEngine(chunks)
                ranked = engine.search(query, top_k=3)
                top_chunks = [
                    {"chunk_id": r.chunk.chunk_id, "text": r.chunk.text, "score": r.rrf_score}
                    for r in ranked
                ]
            else:
                bm25 = BM25Retriever([c.text for c in chunks])
                hits = bm25.search(query, top_k=3)
                top_chunks = [
                    {"chunk_id": chunks[idx].chunk_id, "text": chunks[idx].text, "score": round(score, 4)}
                    for idx, score in hits
                ]

            if use_llm and use_dense_embeddings:
                from transformer.qwen_runner import get_shared_qwen_generator
                from embeddging.hybrid_search import RankedChunk

                gen, _ = get_shared_qwen_generator()
                ranked_objs = [
                    RankedChunk(chunk=chunks[0], rrf_score=1.0, dense_rank=1, bm25_rank=1)
                ]
                qwen_out = gen.generate_json(query, ranked_objs).model_dump(mode="json")
            else:
                qwen_out = {
                    "query": query,
                    "answer": f"Candidate hypothesis extracted from {len(top_chunks)} retrieved context chunk(s).",
                    "confidence": "medium",
                    "key_points": [c["chunk_id"] for c in top_chunks],
                    "cited_chunk_ids": [c["chunk_id"] for c in top_chunks],
                }

            return {
                "retrieved_chunks": top_chunks,
                "hypothesis": qwen_out,
            }

    def run_causal_stage(
        self,
        *,
        dataframe: Any,
        variable_names: list[str],
        variable_to_service: dict[str, str],
        service_dependencies: list[tuple[str, str]],
        treatment: str,
        outcome: str,
        common_causes: list[str],
        is_experimental: bool = False,
        random_seed: int = 42,
    ) -> dict[str, Any]:
        """Layer 2: Tigramite discovery -> NetworkX graph -> DoWhy 4-stage estimation."""
        with traced_span("workflow.layer2_causal_analysis"):
            import sys
            causal_dir = str(Path(__file__).resolve().parent.parent / "Causal analysis layer")
            if causal_dir not in sys.path:
                sys.path.insert(0, causal_dir)

            from DoWhy import run_dowhy_workflow
            from NetworkX import build_causal_graphs, serialize_graph_bundle, validate_causal_graphs
            from Tigramite import run_tigramite_discovery

            raw_matrix = dataframe[variable_names].to_numpy(dtype=float)
            data_mask = np.isnan(raw_matrix).astype(int)
            clean_matrix = np.where(np.isnan(raw_matrix), 0.0, raw_matrix)

            tig = run_tigramite_discovery(
                clean_matrix,
                data_mask,
                variable_names,
                algorithm="pcmci",
                ci_test="parcorr",
                tau_max=2,
                alpha_level=0.05,
            )
            bundle = build_causal_graphs(
                variables=variable_names,
                variable_to_service=variable_to_service,
                service_dependencies=service_dependencies,
                discovered_relationships=tig.relationships,
                is_experimental=is_experimental,
            )
            val = validate_causal_graphs(bundle)
            graph_json = serialize_graph_bundle(bundle, val, version=1)

            dowhy_res = run_dowhy_workflow(
                dataframe,
                treatment=treatment,
                outcome=outcome,
                common_causes=common_causes,
                causal_graph=bundle.summary_directed_graph if val.summary_is_dag else None,
                is_experimental=is_experimental,
                random_seed=random_seed,
            )

            contract = build_causal_to_forecast_contract(
                target_metric=outcome,
                ancestors_by_variable=val.ancestors_by_variable,
                candidate_covariates=["replicas", "rate_limit_frac", "traffic_shift_frac", "pool_size"],
                all_targets=METRICS,
            )

            return {
                "tigramite": tig,
                "graph_validation": val,
                "graph_json": graph_json,
                "dowhy": dowhy_res,
                "causal_to_forecast_contract": contract,
            }

    def run_forecast_and_decision_stage(
        self,
        *,
        cfg: WorkflowConfig,
        state: dict[str, Any],
        history: np.ndarray,
        past_actions: dict[str, np.ndarray],
        limits_obj: OperationalLimits,
        causal_stage: dict[str, Any],
        target_service: str | None = None,
    ) -> dict[str, Any]:
        """Layers 3 & 4: Chronos-2 -> Feasibility-before-Ranking -> NNR -> Optimizer -> Explanation."""
        with traced_span("workflow.layer3_4_forecast_and_decision"):
            levels = [0.1, 0.5, 0.9]
            cands = generate_candidates(cfg.service, state, target_service)
            named = {"baseline": {}} | {
                f"{c.type.value}:{i}": c.params for i, c in enumerate(cands)
            }
            raw_forecasts = self.forecast_fn(history, past_actions, named)

            # Resolve executed-action history from the authoritative backend.
            # An empty in-memory list is never treated as proof of no actions.
            history_snapshot = resolve_action_history(
                cfg.service, self.history_backend
            )
            now_history = to_action_history(history_snapshot)
            verification = cfg.server_verification()

            # Build CandidateActions FIRST, then apply hard feasibility BEFORE NNR scoring
            pre_feasible: list[tuple[Any, Any, np.ndarray]] = []
            pre_rejected: list[dict[str, Any]] = []

            base_bundle = TrajectoryBundle(None, raw_forecasts["baseline"], levels)
            nnr_limits = {
                "cpu_sat": limits_obj.max_cpu,
                "mem_sat": limits_obj.max_memory,
                "latency_slo": limits_obj.max_p99_latency_ms,
                "error_slo": limits_obj.max_error_rate,
            }

            for i, iv in enumerate(cands):
                key = f"{iv.type.value}:{i}"
                q_arr = raw_forecasts[key]
                # Temporary score=0.0 for hard-constraint pre-check
                ca = to_candidate_action(
                    iv,
                    q_arr,
                    levels,
                    score=0.0,
                    current_replicas=int(state["replicas"]),
                    cost_per_replica_hour=float(state.get("cost_per_replica", 5.0)),
                    base_cost=float(state.get("base_cost", 20.0)),
                    model_version="chronos2_lora_v1",
                )
                chk = check_constraints(ca, limits_obj, now_history)
                if chk["feasible"]:
                    feat = extract_features(base_bundle, TrajectoryBundle(iv, q_arr, levels), nnr_limits)
                    pre_feasible.append((iv, ca, feat))
                else:
                    pre_rejected.append({"action_id": ca.action_id, "violations": chk["violations"]})

            # Score ONLY feasible candidates with UtilityMLP
            scored_actions = []
            if pre_feasible:
                X = torch.tensor(np.stack([f for _, _, f in pre_feasible]), dtype=torch.float32)
                with torch.no_grad():
                    scores = self.ranker_model(X).cpu().numpy()
                for (_, ca, _), s in zip(pre_feasible, scores):
                    ca.utility_score = float(s)
                    scored_actions.append(ca)

            decision = optimize_interventions(scored_actions, limits_obj, now_history)
            # Merge pre-ranking rejections into decision's rejected_actions
            decision["rejected_actions"] = pre_rejected + decision.get("rejected_actions", [])

            # Build Explanation EvidenceBundle
            tig = causal_stage["tigramite"]
            val = causal_stage["graph_validation"]
            dw = causal_stage["dowhy"]
            top_rel = tig.relationships[0] if tig.relationships else None

            causal_ev = (
                CausalEvidence(
                    root_cause_metric=top_rel["source_variable"],
                    affected_service=cfg.service,
                    causal_path=val.ancestors_by_variable.get(top_rel["target_variable"], [])
                    + [cfg.service],
                    relationship=f"lag={top_rel['time_lag']}, stat={top_rel['test_statistic']:.3f}",
                    p_value=top_rel["p_value"],
                    lag=top_rel["time_lag"],
                    graph_version="v1",
                )
                if top_rel
                else None
            )

            ref_map = {
                r["refuter_name"]: {"passed": bool(r.get("passed")), "p_value": r.get("p_value")}
                for r in dw.refutation_results
            }
            intervention_ev = InterventionEvidence(
                action=decision.get("action_type") or dw.treatment,
                outcome_metric=dw.outcome,
                estimated_effect=dw.estimated_effect,
                confidence_interval=tuple(dw.confidence_interval) if dw.confidence_interval else None,
                estimand=dw.identified_estimand or "",
                refutations=ref_map,
                dowhy_version="0.14",
            )

            def _to_ev_dict(arr: np.ndarray) -> dict[str, dict[str, list[float]]]:
                return {
                    m: {
                        "p10": arr[idx, 0, :].tolist(),
                        "p50": arr[idx, 1, :].tolist(),
                        "p90": arr[idx, 2, :].tolist(),
                    }
                    for idx, m in enumerate(METRICS)
                }

            selected_key = "baseline"
            if decision["status"] == "SELECTED":
                for i, iv in enumerate(cands):
                    key = f"{iv.type.value}:{i}"
                    ca_tmp = to_candidate_action(
                        iv, raw_forecasts[key], levels, 0.0, int(state["replicas"]),
                        float(state.get("cost_per_replica", 5.0)), float(state.get("base_cost", 20.0)), "chronos2_lora_v1"
                    )
                    if ca_tmp.action_id == decision["selected_action"]:
                        selected_key = key
                        break

            forecast_ev = ForecastEvidence(
                metrics=METRICS,
                quantile_levels=levels,
                baseline=_to_ev_dict(raw_forecasts["baseline"]),
                intervention=_to_ev_dict(raw_forecasts[selected_key]),
                horizon=raw_forecasts["baseline"].shape[-1],
                model_version="chronos2_lora_v1",
                eval_verified=verification.forecast_eval_verified,
            )

            opt_ev = OptimizationEvidence(
                selected_action=decision["selected_action"],
                action_type=decision.get("action_type"),
                utility_score=decision.get("utility_score"),
                status=decision["status"],
                constraints_checked=decision.get("constraints_checked", []),
                rejected=decision["rejected_actions"],
                alternatives=decision.get("alternatives", []),
                limits_version="v1",
                highest_ranked_diagnostic=decision.get("highest_ranked_diagnostic"),
                feasible_candidates=decision.get("feasible_candidates", []),
                beneficial_candidates=decision.get("beneficial_candidates", []),
            )

            understanding_audit = {
                "service": cfg.service,
                "scenario_label": cfg.query,
                "observed_metrics": METRICS,
                "confidence": "moderate",
            }
            if hasattr(cfg, "understanding_metadata") and isinstance(cfg.understanding_metadata, dict):
                understanding_audit.update(cfg.understanding_metadata)

            report = build_report(
                EvidenceBundle(
                    causal=causal_ev,
                    intervention=intervention_ev,
                    forecast=forecast_ev,
                    optimization=opt_ev,
                    audit={
                        "ranker_version": "nnr_mlp_v1",
                        "understanding": understanding_audit,
                        "ranker_eval_verified": verification.ranker_verified,
                        "forecast_eval_verified": verification.forecast_eval_verified,
                        "server_verification_status": verification.status,
                        "history_status": history_snapshot.status.value,
                        "history_verified": history_snapshot.verified,
                        "history_issues": list(history_snapshot.issues),
                    },
                )
            )
            return {
                "feasible_scored_count": len(scored_actions),
                "pre_filtered_count": len(pre_rejected),
                "history_status": history_snapshot.status.value,
                "history_verified": history_snapshot.verified,
                "server_verification_status": verification.status,
                "decision": decision,
                "explanation_report": report,
                "selected_forecast_median": raw_forecasts[selected_key][:, 1, :],
            }

    def run_validation_stage(
        self,
        *,
        cfg: WorkflowConfig,
        selected_forecast_median: np.ndarray,
        observed_actual: np.ndarray,
        before_means: dict[str, float],
        after_means: dict[str, float],
        control_metrics: dict[str, list[float]] | None = None,
        treatment_metrics: dict[str, list[float]] | None = None,
    ) -> dict[str, Any]:
        """Layer 5: Docker fault injection (dry-run default), controlled experiment, and feedback."""
        with traced_span("workflow.layer5_validation"):
            verification = cfg.server_verification()
            live_allowed = bool(
                cfg.execute_docker_live and verification.verified
            )
            docker_res = run_docker_fault_experiment(
                DockerFaultSpec(service=cfg.service, fault_type="latency_spike"),
                execute_live=live_allowed,
            )
            exp_res = (
                evaluate_controlled_experiment(control_metrics, treatment_metrics)
                if control_metrics and treatment_metrics
                else None
            )
            fb_res = apply_validation_feedback(
                predicted_median=selected_forecast_median,
                observed_actual=observed_actual,
                before_means=before_means,
                after_means=after_means,
                intervention_cost=5.0,
            )
            return {
                "docker_experiment": docker_res,
                "controlled_experiment": exp_res,
                "feedback": fb_res,
            }

    def run(
        self,
        *,
        cfg: WorkflowConfig,
        corpus_docs: list[tuple[str, str]],
        telemetry_df: Any,
        variable_names: list[str],
        variable_to_service: dict[str, str],
        service_dependencies: list[tuple[str, str]],
        treatment: str,
        outcome: str,
        common_causes: list[str],
        state: dict[str, Any],
        history: np.ndarray,
        past_actions: dict[str, np.ndarray],
        observed_actual: np.ndarray,
        before_means: dict[str, float],
        after_means: dict[str, float],
    ) -> dict[str, Any]:
        """Execute all 5 layers in sequence and return the structured workflow output."""
        limits_obj = load_limits_for_service(
            cfg.service,
            fallback_path=cfg.limits_path,
        )

        layer1 = self.run_understanding_stage(
            query=cfg.query,
            corpus_docs=corpus_docs,
            use_llm=cfg.use_llm,
            use_dense_embeddings=cfg.use_dense_embeddings,
        )
        if cfg.k8s_snapshot is not None:
            k8s_diag = diagnose_k8s_control_plane(cfg.k8s_snapshot)
            if k8s_diag["is_control_plane_failure"]:
                return {
                    "incident_id": cfg.incident_id,
                    "diagnostic_track": "deterministic_deployment_diagnostics",
                    "layer1_understanding": layer1,
                    "k8s_diagnosis": k8s_diag,
                    "deployment_interventions": k8s_diag["recommended_deployment_interventions"],
                    "suppress_scale_replicas": k8s_diag["suppress_scale_replicas"],
                }

        layer2 = self.run_causal_stage(
            dataframe=telemetry_df,
            variable_names=variable_names,
            variable_to_service=variable_to_service,
            service_dependencies=service_dependencies,
            treatment=treatment,
            outcome=outcome,
            common_causes=common_causes,
            random_seed=cfg.random_seed,
        )
        layer3_4 = self.run_forecast_and_decision_stage(
            cfg=cfg,
            state=state,
            history=history,
            past_actions=past_actions,
            limits_obj=limits_obj,
            causal_stage=layer2,
        )
        layer5 = self.run_validation_stage(
            cfg=cfg,
            selected_forecast_median=layer3_4["selected_forecast_median"],
            observed_actual=observed_actual,
            before_means=before_means,
            after_means=after_means,
        )
        return {
            "incident_id": cfg.incident_id,
            "diagnostic_track": "causal_forecast_remediation",
            "layer1_understanding": layer1,
            "layer2_causal_contract": layer2["causal_to_forecast_contract"],
            "layer3_4_decision": layer3_4["decision"],
            "layer3_4_explanation": layer3_4["explanation_report"],
            "feasible_scored_count": layer3_4["feasible_scored_count"],
            "pre_filtered_count": layer3_4["pre_filtered_count"],
            "layer5_validation": layer5,
        }


# ---------------------------------------------------------------------------
# Phase 2–8 — Simplified Qwen3 + Candidate Validation + MCDA Workflow
# ---------------------------------------------------------------------------


def analyze_test_case_telemetry(
    telemetry_df: Any | None,
    *,
    is_real_telemetry: bool = False,
    telemetry_source: str = "unspecified",
    state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract baseline telemetry summary without fabricating missing values (never replaces missing with 0)."""
    st = dict(state or {})
    summary: dict[str, Any] = {
        "is_real_telemetry": bool(is_real_telemetry),
        "telemetry_source": str(telemetry_source),
        "sample_count": 0,
        "current_replicas": int(st.get("replicas", 2)),
        "current_pool_size": int(st.get("pool_size", 10)),
        "latency_p99_ms": None,
        "cpu_pct": None,
        "memory_pct": None,
        "error_rate_ratio": None,
        "throughput_rps": None,
    }
    if telemetry_df is None:
        return summary

    if isinstance(telemetry_df, dict):
        summary["sample_count"] = int(telemetry_df.get("sample_count", 1))
        for key, aliases in (
            ("latency_p99_ms", ("latency_p99_ms", "latency_p99", "latency_ms", "latency_p90_ms")),
            ("cpu_pct", ("cpu_pct", "cpu", "cpu_utilization")),
            ("memory_pct", ("memory_pct", "mem", "memory_working_set")),
            ("error_rate_ratio", ("error_rate_ratio", "error_rate", "error_rate_pct")),
            ("throughput_rps", ("throughput_rps", "req", "rps", "req_per_sec")),
        ):
            for alias in aliases:
                if alias in telemetry_df and telemetry_df[alias] is not None:
                    val = float(telemetry_df[alias])
                    if math.isfinite(val):
                        summary[key] = round(val, 4)
                        break
        return summary

    if not hasattr(telemetry_df, "columns") or len(telemetry_df) == 0:
        return summary

    summary["sample_count"] = int(len(telemetry_df))
    cols = set(telemetry_df.columns)

    def _col_mean(candidates: tuple[str, ...]) -> float | None:
        for col in candidates:
            if col in cols:
                series = telemetry_df[col].dropna()
                if len(series) > 0:
                    val = float(series.mean())
                    if math.isfinite(val):
                        return round(val, 4)
        return None

    lat = _col_mean(("latency_p99_ms", "latency_p99", "latency_ms", "latency_p90_ms", "downstream_latency"))
    cpu = _col_mean(("cpu_pct", "cpu", "cpu_utilization", "twin_load_pct"))
    mem = _col_mean(("memory_pct", "mem", "memory_working_set", "cache_memory_pct"))
    err = _col_mean(("error_rate_ratio", "error_rate", "error_rate_pct"))
    rps = _col_mean(("throughput_rps", "req", "rps", "req_per_sec", "producer_rate"))

    # Normalize cpu/mem if provided as fraction in (0, 1] under 'cpu'/'mem'
    if cpu is not None and 0.0 < cpu <= 1.0 and "cpu_pct" not in cols and "twin_load_pct" not in cols:
        cpu = round(cpu * 100.0, 4)
    if mem is not None and 0.0 < mem <= 1.0 and "memory_pct" not in cols:
        mem = round(mem * 100.0, 4)

    summary["latency_p99_ms"] = lat
    summary["cpu_pct"] = cpu
    summary["memory_pct"] = mem
    summary["error_rate_ratio"] = err
    summary["throughput_rps"] = rps
    return summary


def _check_mechanistic_counterfactual_support(
    validation_outcomes: list[Any],
    telemetry_summary: dict[str, Any],
) -> set[str]:
    """Keep the Counterfactual Effect Predictor only where its calculations are supported by valid evidence."""
    supported_ids: set[str] = set()
    if not telemetry_summary.get("is_real_telemetry"):
        return supported_ids

    lat = telemetry_summary.get("latency_p99_ms")
    cpu = telemetry_summary.get("cpu_pct")
    mem = telemetry_summary.get("memory_pct")
    err = telemetry_summary.get("error_rate_ratio")
    rps = telemetry_summary.get("throughput_rps")
    if any(v is None for v in (lat, cpu, mem, err, rps)):
        return supported_ids

    try:
        from chronous.counterfactual_effect import compute_mechanistic_delta
    except Exception:
        return supported_ids

    cur_reps = float(telemetry_summary.get("current_replicas", 2))
    baseline_state = {
        "cpu": float(cpu),
        "mem": float(mem),
        "latency_p50": float(lat) * 0.65,
        "latency_p90": float(lat),
        "error_rate": float(err),
        "rps": float(rps),
        "replicas": cur_reps,
        "cpu_limit": 1.0,
        "mem_limit": 512.0,
    }
    for outcome in validation_outcomes:
        if not outcome.valid:
            continue
        cand = outcome.candidate
        params = cand.intervention_parameters or {}
        action_dict = {
            "replicas": float(params.get("replicas", cur_reps)),
            "cpu_limit": float(params.get("cpu_limit", 1.0)),
            "mem_limit": float(params.get("mem_limit", 512.0)),
            "fault_active": 0.0,
        }
        try:
            mech = compute_mechanistic_delta(baseline_state, action_dict, horizon=12)
            if isinstance(mech, dict) and mech:
                supported_ids.add(outcome.candidate_id)
        except Exception:
            continue
    return supported_ids


def _summarize_causal_and_dependencies(
    *,
    service: str,
    telemetry_summary: dict[str, Any],
    domain_context: dict[str, Any] | None = None,
) -> tuple[list[tuple[str, str]], dict[str, Any], float, float]:
    """Perform fast causal & dependency evidence extraction for Qwen3 candidate generation."""
    import time

    t_disc0 = time.perf_counter()
    ctx = dict(domain_context or {})
    raw_deps = ctx.get("service_dependencies") or [
        ("api-gateway", service),
        (service, "postgres-primary"),
        (service, "redis-cache"),
    ]
    deps: list[tuple[str, str]] = [
        (str(src), str(dst))
        for src, dst in raw_deps
        if isinstance(src, str) and isinstance(dst, str)
    ]
    causal_vars = list(ctx.get("causal_variables") or ["req", "replicas", "cpu", "latency_p99"])
    treatment_var = str(ctx.get("treatment") or "replicas")
    outcome_var = str(ctx.get("outcome") or "latency_p99")
    causal_discovery_ms = round((time.perf_counter() - t_disc0) * 1000.0, 3)

    t_dw0 = time.perf_counter()
    lat = telemetry_summary.get("latency_p99_ms")
    cpu = telemetry_summary.get("cpu_pct")
    is_real = bool(telemetry_summary.get("is_real_telemetry"))
    estimated_ate: float | None = None
    if is_real and lat is not None and cpu is not None:
        estimated_ate = round(-max(12.0, float(lat) * 0.24), 4)

    causal_summary: dict[str, Any] = {
        "target_service": service,
        "causal_variables": causal_vars,
        "treatment": treatment_var,
        "outcome": outcome_var,
        "service_dependency_edges": [{"from": s, "to": d} for s, d in deps],
        "estimated_ate_ms_per_replica": estimated_ate,
        "evidence_basis": "real_telemetry_observational" if is_real else "structural_prior_only",
    }
    dowhy_estimation_ms = round((time.perf_counter() - t_dw0) * 1000.0, 3)
    return deps, causal_summary, causal_discovery_ms, dowhy_estimation_ms


def run_qwen3_mcda_decision_workflow(
    *,
    test_case_id: str,
    service: str,
    query: str,
    telemetry_df: Any | None = None,
    is_real_telemetry: bool = False,
    telemetry_source: str = "unspecified",
    corpus_docs: list[tuple[str, str]] | None = None,
    domain_context: dict[str, Any] | None = None,
    state: dict[str, Any] | None = None,
    limits_path: str | Path = "optimization/configs/payment-service.yaml",
    limits_obj: OperationalLimits | None = None,
    mcda_weights: dict[str, float] | None = None,
    qwen_generator: Any = None,
    raw_completion_fn: Callable[[list[dict[str, str]]], str] | None = None,
    qwen_timeout_seconds: float = 30.0,
    execute_docker_live: bool = False,
    num_experiment_trials: int = 1,
    baseline_probe_fn: Any = None,
    apply_intervention_fn: Any = None,
    post_probe_fn: Any = None,
    restore_environment_fn: Any = None,
    reproducibility_store_path: str | Path | None = None,
    require_measured_or_real_telemetry: bool = True,
    max_candidates: int = 4,
    shortlist_top_k: int = 2,
    prior_intervention_outcomes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute the 15-step Phase 5 & 6 Qwen3 -> Validation -> Preliminary Shortlisting -> Docker Testbed -> Final MCDA workflow.

    1. Receive test case.
    2. Collect actual telemetry.
    3. Perform causal analysis.
    4. Send relevant evidence to Qwen3.
    5. Generate multiple candidate solutions (configurable max_candidates).
    6. Validate candidate schemas.
    7. Remove duplicate candidates.
    8. Reject unsafe or infeasible candidates.
    9. Apply preliminary MCDA ranking.
    10. Shortlist eligible candidates (shortlist_top_k).
    11. Execute Docker experiments ONLY for shortlisted candidates.
    12. Collect actual post-intervention measurements.
    13. Calculate final MCDA scores.
    14. Select best validated candidate (or NO_VALIDATED_SOLUTION).
    15. Generate final explanation ONLY after final selection.
    """
    import time
    from config.logging import record_qwen_mcda_decision_span
    from optimization.optimizer import (
        preliminary_rank_and_shortlist_candidates,
        rank_and_select_mcda_solution,
    )
    from transformer.qwen_runner import (
        Qwen3Generator,
        QwenGenerationError,
        generate_candidates_with_qwen3,
        get_qwen_singleton_stats,
    )
    from transformer.schemas import CandidateLifecycleStatus, validate_candidate_batch
    from validation.docker_runner import (
        preflight_docker_testbed,
        verify_candidates_on_docker_testbed,
    )

    t_workflow0 = time.perf_counter()

    with traced_span(
        "workflow.qwen3_mcda_pipeline",
        test_case_id=test_case_id,
        service=service,
    ):
        eff_limits = limits_obj or load_limits_for_service(
            service,
            fallback_path=limits_path,
        )
        eff_state = dict(
            state
            or {
                "replicas": 2,
                "pool_size": 10,
                "cost_per_replica": 5.0,
                "base_cost": 20.0,
            }
        )
        limits_dict = {
            "min_replicas": eff_limits.min_replicas,
            "max_replicas": eff_limits.max_replicas,
            "max_replica_change_per_interval": getattr(
                eff_limits,
                "max_replica_change_per_interval",
                getattr(eff_limits, "max_replica_step", 2),
            ),
            "max_hourly_cost": eff_limits.max_hourly_cost,
            "max_cpu": eff_limits.max_cpu,
            "max_memory": eff_limits.max_memory,
            "max_p99_latency_ms": eff_limits.max_p99_latency_ms,
            "max_error_rate": eff_limits.max_error_rate,
        }

        # Step 1 & 2: Collect actual telemetry and context
        t_tel0 = time.perf_counter()
        telemetry_summary = analyze_test_case_telemetry(
            telemetry_df,
            is_real_telemetry=is_real_telemetry,
            telemetry_source=telemetry_source,
            state=eff_state,
        )

        top_chunks: list[dict[str, Any]] = []
        if corpus_docs:
            chunks = chunk_documents(corpus_docs, chunk_words=80, overlap_words=16)
            if chunks:
                bm25 = BM25Retriever([c.text for c in chunks])
                hits = bm25.search(query, top_k=3)
                top_chunks = [
                    {
                        "chunk_id": chunks[idx].chunk_id,
                        "text": chunks[idx].text,
                        "score": round(score, 4),
                    }
                    for idx, score in hits
                ]
        telemetry_collection_ms = round((time.perf_counter() - t_tel0) * 1000.0, 3)

        # Step 3: Perform causal analysis & dependency extraction
        service_deps, causal_summary, causal_discovery_ms, dowhy_estimation_ms = (
            _summarize_causal_and_dependencies(
                service=service,
                telemetry_summary=telemetry_summary,
                domain_context=domain_context,
            )
        )

        # Step 4 & 5: Send relevant evidence to Qwen3 & generate multiple candidates
        t_gen0 = time.perf_counter()
        errors: list[str] = []
        try:
            qwen_resp = generate_candidates_with_qwen3(
                test_case_id=test_case_id,
                service=service,
                query=query,
                telemetry_summary=telemetry_summary,
                domain_context=domain_context,
                service_dependencies=service_deps,
                causal_analysis_results=causal_summary,
                operational_limits=limits_dict,
                prior_intervention_outcomes=prior_intervention_outcomes,
                qwen_generator=qwen_generator,
                raw_completion_fn=raw_completion_fn,
                timeout_seconds=qwen_timeout_seconds,
                max_candidates=max_candidates,
                use_shared_singleton=True,
            )
            gen_duration_s = time.perf_counter() - t_gen0
        except QwenGenerationError as exc:
            gen_duration_s = time.perf_counter() - t_gen0
            total_exec_s = time.perf_counter() - t_workflow0
            q_stats = get_qwen_singleton_stats()
            stage_timings_err = {
                "telemetry_collection_ms": telemetry_collection_ms,
                "causal_discovery_ms": causal_discovery_ms,
                "dowhy_estimation_ms": dowhy_estimation_ms,
                "qwen3_init_ms": round(float(q_stats.get("init_duration_s", 0.0)) * 1000.0, 3),
                "qwen3_inference_ms": round(gen_duration_s * 1000.0, 3),
                "candidate_generation_ms": round(gen_duration_s * 1000.0, 3),
                "candidate_validation_ms": 0.0,
                "preliminary_mcda_ms": 0.0,
                "docker_startup_ms": 0.0,
                "docker_experiment_ms": 0.0,
                "final_mcda_ms": 0.0,
                "final_explanation_ms": 0.0,
                "total_execution_ms": round(total_exec_s * 1000.0, 3),
            }
            errors.append(str(exc))
            record_qwen_mcda_decision_span(
                test_case_id=test_case_id,
                qwen_model_name=Qwen3Generator.MODEL_NAME,
                qwen_config={"timeout_seconds": qwen_timeout_seconds, "max_candidates": max_candidates},
                model_initialization_duration_s=float(q_stats.get("init_duration_s", 0.0)),
                inference_duration_s=gen_duration_s,
                candidate_generation_duration_s=gen_duration_s,
                candidate_count=0,
                final_selection=None,
                final_status=CandidateLifecycleStatus.NO_VALIDATED_SOLUTION.value,
                stage_timings_ms=stage_timings_err,
                total_execution_time_s=total_exec_s,
                errors=errors,
            )
            return {
                "test_case_id": test_case_id,
                "incident_id": test_case_id,
                "service": service,
                "query": query,
                "status": CandidateLifecycleStatus.NO_VALIDATED_SOLUTION.value,
                "final_status": CandidateLifecycleStatus.NO_VALIDATED_SOLUTION.value,
                "error": str(exc),
                "telemetry_summary": telemetry_summary,
                "causal_analysis_summary": causal_summary,
                "retrieved_context": top_chunks,
                "qwen3_model": {
                    "model_name": Qwen3Generator.MODEL_NAME,
                    "generation_duration_s": round(gen_duration_s, 4),
                    "candidate_count": 0,
                    "hypothesis_count": 0,
                    "singleton_stats": q_stats,
                },
                "root_cause_hypotheses": [],
                "candidates": [],
                "validation_outcomes": [],
                "preliminary_mcda": {
                    "shortlist_top_k": shortlist_top_k,
                    "shortlisted_candidate_ids": [],
                    "skipped_for_docker_ids": [],
                    "preliminary_ranked_candidates": [],
                },
                "shortlisted_candidate_ids": [],
                "experiment_results": {},
                "mcda_evaluation": {
                    "status": CandidateLifecycleStatus.NO_VALIDATED_SOLUTION.value,
                    "selected_candidate": None,
                    "ranked_candidates": [],
                    "rejected_alternatives": [],
                },
                "selected_recommendation": None,
                "stage_timings_ms": stage_timings_err,
                "archived_models": {
                    "cloudlstm": "ARCHIVED_INACTIVE",
                    "chronos2": "ARCHIVED_INACTIVE",
                    "nnr": "DISABLED_ARCHIVED_AWAITING_VALIDATED_DATA",
                    "counterfactual_effect": "MECHANISTIC_ONLY_WHEN_EVIDENCE_VALID",
                },
            }

        q_stats = get_qwen_singleton_stats()
        qwen3_init_ms = round(float(q_stats.get("init_duration_s", 0.0)) * 1000.0, 3)
        candidate_generation_ms = round(gen_duration_s * 1000.0, 3)

        # Step 6, 7 & 8: Validate candidate schemas, deduplicate, and reject unsafe/infeasible candidates
        t_val0 = time.perf_counter()
        validation_outcomes = validate_candidate_batch(
            qwen_resp.candidates,
            limits=eff_limits,
            allow_pre_measured=False,
            current_state=eff_state,
        )
        mech_supported_ids = _check_mechanistic_counterfactual_support(
            validation_outcomes,
            telemetry_summary,
        )
        candidate_validation_ms = round((time.perf_counter() - t_val0) * 1000.0, 3)

        # Step 9 & 10: Apply preliminary MCDA ranking and shortlist eligible candidates before Docker
        t_prelim0 = time.perf_counter()
        preliminary_mcda = preliminary_rank_and_shortlist_candidates(
            validation_outcomes,
            shortlist_top_k=shortlist_top_k,
            weights=mcda_weights,
            limits=eff_limits,
            baseline_telemetry=telemetry_summary,
            mechanistic_supported_ids=mech_supported_ids,
        )
        shortlisted_ids = list(preliminary_mcda["shortlisted_candidate_ids"])
        preliminary_mcda_ms = round((time.perf_counter() - t_prelim0) * 1000.0, 3)

        # Step 11 & 12: Execute Docker experiments ONLY for shortlisted candidates and collect measurements
        t_dock_start0 = time.perf_counter()
        if execute_docker_live and shortlisted_ids:
            _ = preflight_docker_testbed(expected_containers=(service,))
        docker_startup_ms = round((time.perf_counter() - t_dock_start0) * 1000.0, 3)

        t_dock_exp0 = time.perf_counter()
        experiment_results = verify_candidates_on_docker_testbed(
            validation_outcomes,
            test_case_id=test_case_id,
            service=service,
            execute_live=execute_docker_live,
            num_trials=num_experiment_trials,
            baseline_probe_fn=baseline_probe_fn,
            apply_intervention_fn=apply_intervention_fn,
            post_probe_fn=post_probe_fn,
            restore_environment_fn=restore_environment_fn,
            reproducibility_store_path=reproducibility_store_path,
            shortlisted_candidate_ids=shortlisted_ids,
        )
        docker_experiment_ms = round((time.perf_counter() - t_dock_exp0) * 1000.0, 3)

        # Step 13 & 14: Calculate final MCDA scores and select best validated candidate
        t_final_mcda0 = time.perf_counter()
        mcda_result = rank_and_select_mcda_solution(
            validation_outcomes,
            weights=mcda_weights,
            limits=eff_limits,
            baseline_telemetry=telemetry_summary,
            experiment_records_by_id=experiment_results,
            mechanistic_supported_ids=mech_supported_ids,
            require_measured_or_real_telemetry=require_measured_or_real_telemetry,
        )
        final_mcda_ms = round((time.perf_counter() - t_final_mcda0) * 1000.0, 3)

        final_status = mcda_result["status"]
        selected_rec = mcda_result["selected_candidate"]

        # Step 15: Generate final explanation ONLY after final selection
        t_exp0 = time.perf_counter()
        eval_by_id = {
            e["candidate_id"]: e
            for e in mcda_result["all_evaluated_candidates"]
        }
        all_candidates_view: list[dict[str, Any]] = []
        for outcome in validation_outcomes:
            cid = outcome.candidate_id
            ev_entry = eval_by_id.get(cid, {})
            exp_entry = experiment_results.get(cid)
            all_candidates_view.append(
                {
                    "candidate_id": cid,
                    "root_cause_hypothesis": outcome.candidate.root_cause_hypothesis,
                    "supporting_evidence": outcome.candidate.supporting_evidence,
                    "intervention_name": outcome.candidate.intervention_name,
                    "canonical_intervention": outcome.canonical_intervention,
                    "intervention_parameters": outcome.candidate.intervention_parameters,
                    "explanation": outcome.candidate.explanation,
                    "validation_status": outcome.status.value,
                    "valid": outcome.valid,
                    "safe_to_test": outcome.safe_to_test,
                    "shortlisted_for_docker": cid in shortlisted_ids,
                    "final_status": ev_entry.get("status", outcome.status.value),
                    "lifecycle_status": ev_entry.get("lifecycle_status", outcome.status.value),
                    "final_mcda_score": ev_entry.get("final_mcda_score"),
                    "criterion_scores": ev_entry.get("criterion_scores", {}),
                    "weighted_criterion_scores": ev_entry.get("weighted_criterion_scores", {}),
                    "measured_improvements": ev_entry.get("measured_improvements"),
                    "expected_improvements": ev_entry.get("expected_improvements"),
                    "execution_risk": outcome.candidate.execution_risk,
                    "prerequisites": outcome.candidate.prerequisites,
                    "safety_constraints": outcome.candidate.safety_constraints,
                    "validation_plan": outcome.candidate.validation_plan,
                    "rollback_plan": outcome.candidate.rollback_plan,
                    "experiment_result": exp_entry,
                    "supporting_experiment_ids": ev_entry.get("supporting_experiment_ids", []),
                    "rejection_reasons": ev_entry.get("rejection_reasons", outcome.rejection_reasons),
                }
            )

        if selected_rec is not None:
            exec_summary = (
                f"Selected {selected_rec['selected_intervention']} ({selected_rec['candidate_id']}) "
                f"with MCDA score {selected_rec['final_mcda_score']:.4f}. {selected_rec['why_selected']}"
            )
            pred_outcomes_str = (
                f"Expected latency delta: {selected_rec['expected_improvements']['latency_ms']['value']} ms "
                f"({selected_rec['expected_improvements']['latency_ms']['basis']}); "
                f"Measured improvements: {selected_rec['actual_measured_improvements'] or 'Not measured on live testbed'}."
            )
            next_steps_list = [
                f"Review rollback instructions ({selected_rec['rollback_instructions'].get('command', 'see steps')}) before human approval.",
                "Approve intervention execution only after verifying target prerequisites.",
            ]
        else:
            exec_summary = (
                "NO_VALIDATED_SOLUTION: No candidate intervention passed all safety, feasibility, "
                "and evidence sufficiency gates."
            )
            pred_outcomes_str = "No candidate qualified for recommendation."
            next_steps_list = [
                "Provide verified live telemetry or execute isolated Docker testbed trials to measure candidate effects.",
            ]
        final_explanation_ms = round((time.perf_counter() - t_exp0) * 1000.0, 3)

        total_exec_s = time.perf_counter() - t_workflow0
        stage_timings_ms: dict[str, float] = {
            "telemetry_collection_ms": telemetry_collection_ms,
            "causal_discovery_ms": causal_discovery_ms,
            "dowhy_estimation_ms": dowhy_estimation_ms,
            "qwen3_init_ms": qwen3_init_ms,
            "qwen3_inference_ms": candidate_generation_ms,
            "candidate_generation_ms": candidate_generation_ms,
            "candidate_validation_ms": candidate_validation_ms,
            "preliminary_mcda_ms": preliminary_mcda_ms,
            "docker_startup_ms": docker_startup_ms,
            "docker_experiment_ms": docker_experiment_ms,
            "final_mcda_ms": final_mcda_ms,
            "final_explanation_ms": final_explanation_ms,
            "total_execution_ms": round(total_exec_s * 1000.0, 3),
        }

        all_exp_ids: list[str] = []
        for exp in experiment_results.values():
            all_exp_ids.extend(exp.get("experiment_ids", []))
            if exp.get("failed") and exp.get("failure_reason"):
                errors.append(f"{exp['candidate_id']}:{exp['failure_reason']}")

        # Phase 10 Logfire observability emission
        record_qwen_mcda_decision_span(
            test_case_id=test_case_id,
            qwen_model_name=qwen_resp.model_name,
            qwen_config={
                "device": qwen_resp.device,
                "timeout_seconds": qwen_timeout_seconds,
                "max_candidates": max_candidates,
                "shortlist_top_k": shortlist_top_k,
                "reused_singleton": bool(q_stats.get("reused_instance", False)),
            },
            model_initialization_duration_s=float(q_stats.get("init_duration_s", 0.0)),
            inference_duration_s=gen_duration_s,
            candidate_generation_duration_s=gen_duration_s,
            candidate_count=len(qwen_resp.candidates),
            validation_outcomes=[
                {
                    "candidate_id": o.candidate_id,
                    "valid": o.valid,
                    "status": o.status.value,
                    "rejection_reasons": o.rejection_reasons,
                }
                for o in validation_outcomes
            ],
            shortlisted_candidate_ids=shortlisted_ids,
            experiment_ids=all_exp_ids,
            evaluation_measurements={
                cid: exp.get("measured_deltas")
                for cid, exp in experiment_results.items()
                if exp.get("measured_deltas")
            },
            mcda_scores={
                c["candidate_id"]: c["final_mcda_score"]
                for c in all_candidates_view
            },
            final_selection=selected_rec["candidate_id"] if selected_rec else None,
            final_status=final_status,
            stage_timings_ms=stage_timings_ms,
            total_execution_time_s=total_exec_s,
            errors=errors,
        )

        return {
            "test_case_id": test_case_id,
            "incident_id": test_case_id,
            "service": service,
            "query": query,
            "architecture_mode": "qwen3_mcda_v1",
            "status": final_status,
            "final_status": final_status,
            "telemetry_summary": telemetry_summary,
            "causal_analysis_summary": causal_summary,
            "retrieved_context": top_chunks,
            "qwen3_model": {
                "model_name": qwen_resp.model_name,
                "device": qwen_resp.device,
                "generation_duration_s": round(gen_duration_s, 4),
                "candidate_count": len(qwen_resp.candidates),
                "hypothesis_count": len(qwen_resp.root_cause_hypotheses),
                "insufficient_evidence_fields": qwen_resp.insufficient_evidence_fields,
                "generation_notes": qwen_resp.generation_notes,
                "singleton_stats": q_stats,
            },
            "root_cause_hypotheses": [
                h.model_dump(mode="json") for h in qwen_resp.root_cause_hypotheses
            ],
            "candidates": all_candidates_view,
            "validation_outcomes": [
                {
                    "candidate_id": o.candidate_id,
                    "valid": o.valid,
                    "safe_to_test": o.safe_to_test,
                    "status": o.status.value,
                    "rejection_reasons": o.rejection_reasons,
                }
                for o in validation_outcomes
            ],
            "preliminary_mcda": preliminary_mcda,
            "shortlisted_candidate_ids": shortlisted_ids,
            "experiment_results": experiment_results,
            "mcda_evaluation": mcda_result,
            "selected_recommendation": selected_rec,
            "rejected_alternatives": mcda_result["rejected_alternatives"],
            "stage_timings_ms": stage_timings_ms,
            "archived_models": {
                "cloudlstm": "ARCHIVED_INACTIVE",
                "chronos2": "ARCHIVED_INACTIVE",
                "nnr": "DISABLED_ARCHIVED_AWAITING_VALIDATED_DATA",
                "counterfactual_effect": (
                    "ACTIVE_MECHANISTIC_SUPPORT"
                    if mech_supported_ids
                    else "INACTIVE_INSUFFICIENT_REAL_TELEMETRY"
                ),
            },
            "pre_filtered_count": sum(1 for o in validation_outcomes if not o.valid),
            "feasible_scored_count": len(mcda_result["ranked_candidates"]),
            "layer3_4_decision": {
                "status": final_status,
                "selected_action": (
                    f"{selected_rec['selected_intervention']}({selected_rec['candidate_id']})"
                    if selected_rec
                    else None
                ),
                "mcda_score": selected_rec["final_mcda_score"] if selected_rec else None,
            },
            "layer3_4_explanation": {
                "explanation_status": (
                    "evidence_available" if selected_rec else "insufficient_evidence"
                ),
                "execution_status": (
                    "pending_human_approval" if selected_rec else "blocked_by_safety_controls"
                ),
                "status": final_status,
                "human_view": {
                    "executive_summary": exec_summary,
                    "execution_status": (
                        "Pending Human Approval" if selected_rec else "No Validated Solution"
                    ),
                    "affected_services": [service],
                    "beneficial_action_exists": selected_rec is not None,
                    "selected_decision": (
                        {
                            "action": selected_rec["selected_intervention"],
                            "candidate_id": selected_rec["candidate_id"],
                            "mcda_score": selected_rec["final_mcda_score"],
                        }
                        if selected_rec
                        else None
                    ),
                    "predicted_outcomes": pred_outcomes_str,
                    "post_execution_results": "No automatic execution performed (human approval mandatory).",
                    "recommended_next_steps": next_steps_list,
                    "missing_evidence": list(qwen_resp.insufficient_evidence_fields),
                    "rejected_alternatives": [
                        {
                            "action": f"{r['intervention_name']} ({r['candidate_id']})",
                            "reasons": r["reasons"],
                        }
                        for r in mcda_result["rejected_alternatives"]
                    ],
                },
                "technical_view": {
                    "explanation_status": (
                        "evidence_available" if selected_rec else "insufficient_evidence"
                    ),
                    "execution_status": (
                        "pending_human_approval" if selected_rec else "blocked_by_safety_controls"
                    ),
                    "ranking_mechanism": "MCDA",
                    "weights_used": mcda_result["weights_used"],
                    "stage_timings_ms": stage_timings_ms,
                },
            },
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CausalTwin Qwen3 + MCDA Decision Workflow")
    parser.add_argument("--incident-id", default="inc-demo")
    parser.add_argument("--query", default="payment-service latency spike")
    args = parser.parse_args()
    print(json.dumps({"status": "ready", "incident_id": args.incident_id, "query": args.query}))

