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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from config.logging import traced_span
from data_pipeline.k8s_diagnostics import K8sDiagnosticSnapshot, diagnose_k8s_control_plane
from embeddging.bm25 import BM25Retriever
from embeddging.chunker import chunk_documents
from explanation.report_builder import build_report
from explanation.schemas import (
    CausalEvidence,
    EvidenceBundle,
    ForecastEvidence,
    InterventionEvidence,
    OptimizationEvidence,
)
from NNR.candidates import generate_candidates
from NNR.features import extract_features
from NNR.model import UtilityMLP
from NNR.schema import FEATURE_NAMES, METRICS, TrajectoryBundle
from NNR.train import load_nnr_checkpoint, load_nnr_checkpoint_for_tests
from NNR.verification import ServerVerification, resolve_server_verification
from optimization.adapter import to_candidate_action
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
from validation.feedback import apply_validation_feedback


@dataclass
class WorkflowConfig:
    incident_id: str
    service: str
    query: str
    limits_path: str | Path = "optimization/configs/payment-service.yaml"
    use_llm: bool = False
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
        use_llm: bool = False,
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
                from transformer.qwen_runner import Qwen3Generator
                from embeddging.hybrid_search import RankedChunk

                gen = Qwen3Generator()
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CausalTwin 5-Layer Structured Workflow")
    parser.add_argument("--incident-id", default="inc-demo")
    parser.add_argument("--query", default="payment-service latency spike")
    args = parser.parse_args()
    print(json.dumps({"status": "ready", "incident_id": args.incident_id, "query": args.query}))
