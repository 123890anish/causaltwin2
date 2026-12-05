"""Modular causal analysis orchestrator independent of HTTP views."""

from __future__ import annotations

from typing import Any

from causal_engine.loader import (
    build_causal_graphs,
    run_dowhy_workflow,
    run_tigramite_discovery,
    serialize_graph_bundle,
    validate_causal_graphs,
)
from causal_engine.models import (
    CausalAnalysisRun,
    CausalEffectEstimate,
    CausalGraphSnapshot,
    DiscoveredRelationship,
    TelemetryDataset,
)
from causal_engine.preprocessing import preprocess_telemetry
from causal_engine.registry import get_scenario_definition
from causal_engine.schemas import (
    AnalysisRequestInput,
    CausalAnalysisReport,
    DiscoveredRelationshipOut,
    EffectEvaluationInput,
    EvidenceStatus,
    RefutationResultOut,
    ScenarioCategory,
    TelemetrySubmitInput,
)


def submit_telemetry_dataset(
    payload: TelemetrySubmitInput,
    *,
    user: Any = None,
) -> TelemetryDataset:
    """Persist raw telemetry records without mutating original source data."""
    return TelemetryDataset.objects.create(
        user=user,
        incident_id=payload.incident_id,
        scenario_category=payload.scenario_category.value,
        records_json=payload.records,
        service_dependencies_json=[list(pair) for pair in payload.service_dependencies],
        is_experimental_data=payload.is_experimental_data,
        sampling_interval_seconds=payload.sampling_interval_seconds,
    )


def run_causal_analysis(
    payload: AnalysisRequestInput,
    *,
    user: Any = None,
) -> CausalAnalysisReport:
    """Run Preprocessing -> Tigramite -> NetworkX -> DoWhy and persist all artifacts."""
    dataset_qs = TelemetryDataset.objects.all()
    if user is not None:
        dataset_qs = dataset_qs.filter(user=user)
    if payload.dataset_id is not None:
        dataset = dataset_qs.filter(id=payload.dataset_id).first()
        if dataset is None:
            raise ValueError(f"No telemetry dataset found for id '{payload.dataset_id}'.")
    else:
        dataset = dataset_qs.filter(incident_id=payload.incident_id).first()
        if dataset is None:
            raise ValueError(f"No telemetry dataset found for incident '{payload.incident_id}'.")

    category = payload.scenario_category or ScenarioCategory(dataset.scenario_category)
    scenario_def = get_scenario_definition(category)

    prep = preprocess_telemetry(
        dataset.records_json,
        scenario_def.variables,
        sampling_interval_seconds=dataset.sampling_interval_seconds,
    )

    treatment = payload.treatment or scenario_def.default_treatment
    outcome = payload.outcome or scenario_def.default_outcome
    common_causes = payload.common_causes or list(scenario_def.default_confounders)

    if not prep.suitable:
        analysis = CausalAnalysisRun.objects.create(
            user=user,
            dataset=dataset,
            incident_id=payload.incident_id,
            scenario_category=category.value,
            algorithm_used="none",
            ci_test_used="none",
            variables_analyzed=prep.variable_names,
            preprocessing_summary=prep.preprocessing_summary,
            causal_assumptions=[],
            statistical_evidence={"missing_requirements": prep.missing_requirements},
            overall_evidence_status=EvidenceStatus.INSUFFICIENT_DATA.value,
            limitations=prep.missing_requirements,
        )
        CausalGraphSnapshot.objects.create(
            analysis=analysis,
            version=1,
            content_hash="insufficient",
            graph_json={},
        )
        return CausalAnalysisReport(
            incident_id=payload.incident_id,
            analysis_id=str(analysis.id),
            scenario_category=category,
            variables_analyzed=prep.variable_names,
            preprocessing_summary=prep.preprocessing_summary,
            algorithm_used="none",
            conditional_independence_test_used="none",
            causal_assumptions=[],
            discovered_relationships=[],
            statistical_evidence={"missing_requirements": prep.missing_requirements},
            graph_representation={},
            proposed_treatment=treatment,
            proposed_outcome=outcome,
            identifiability_status=EvidenceStatus.INSUFFICIENT_DATA.value,
            estimated_causal_effect=None,
            refutation_results=[],
            overall_evidence_status=EvidenceStatus.INSUFFICIENT_DATA,
            limitations=prep.missing_requirements,
        )

    # 1. Tigramite discovery
    tig = run_tigramite_discovery(
        prep.data_matrix,
        prep.data_mask,
        prep.variable_names,
        algorithm=payload.algorithm,
        ci_test=payload.ci_test,
        tau_max=payload.tau_max,
        alpha_level=payload.alpha_level,
        fdr_method=payload.fdr_method,
    )

    # 2. NetworkX graph construction & validation
    svc_deps = (
        [tuple(p) for p in dataset.service_dependencies_json]
        if dataset.service_dependencies_json
        else list(scenario_def.default_service_dependencies)
    )
    bundle = build_causal_graphs(
        variables=prep.variable_names,
        variable_to_service=scenario_def.variable_to_service,
        service_dependencies=svc_deps,
        discovered_relationships=tig.relationships,
        is_experimental=dataset.is_experimental_data,
    )
    validation = validate_causal_graphs(bundle)
    graph_json = serialize_graph_bundle(bundle, validation, version=1)

    # 3. DoWhy 4-stage causal effect workflow
    dag_for_dowhy = (
        bundle.summary_directed_graph if validation.summary_is_dag else None
    )
    dowhy_res = run_dowhy_workflow(
        prep.dataframe,
        treatment=treatment,
        outcome=outcome,
        common_causes=common_causes,
        causal_graph=dag_for_dowhy,
        is_experimental=dataset.is_experimental_data,
        random_seed=payload.random_seed,
    )

    # Overall status determination (never overclaim!)
    if dowhy_res.final_evidence_status == EvidenceStatus.EXPERIMENTALLY_SUPPORTED.value:
        overall_status = EvidenceStatus.EXPERIMENTALLY_SUPPORTED
    elif dowhy_res.final_evidence_status == EvidenceStatus.EFFECT_ESTIMATED.value:
        overall_status = EvidenceStatus.EFFECT_ESTIMATED
    elif dowhy_res.identifiability_status == EvidenceStatus.NOT_IDENTIFIABLE.value:
        if any(r["discovery_status"] == "CANDIDATE_CAUSAL_RELATIONSHIP" for r in tig.relationships):
            overall_status = EvidenceStatus.CANDIDATE_CAUSAL_RELATIONSHIP
        else:
            overall_status = EvidenceStatus.NOT_IDENTIFIABLE
    elif tig.relationships:
        overall_status = EvidenceStatus.CANDIDATE_CAUSAL_RELATIONSHIP
    else:
        overall_status = EvidenceStatus.CORRELATION_ONLY

    limitations = [
        "Observational time-series discovery cannot rule out unmeasured confounding."
        if not dataset.is_experimental_data
        else "Controlled intervention metadata provided; verify external validity across traffic regimes.",
        "Passing refutation checks indicates robustness to tested perturbations, not proof of causality.",
    ]
    if validation.unresolved_edge_count > 0:
        limitations.append(
            f"{validation.unresolved_edge_count} contemporaneous relationship(s) remain orientation-ambiguous."
        )
    if not validation.summary_is_dag:
        limitations.append(
            "Summary variable graph contains feedback cycles; time-expanded DAG was used for acyclic checks."
        )

    all_assumptions = list(dict.fromkeys([*tig.assumptions, *dowhy_res.causal_assumptions]))

    # 4. Persist results
    analysis = CausalAnalysisRun.objects.create(
        user=user,
        dataset=dataset,
        incident_id=payload.incident_id,
        scenario_category=category.value,
        algorithm_used=tig.algorithm_used,
        ci_test_used=tig.ci_test_used,
        variables_analyzed=prep.variable_names,
        preprocessing_summary=prep.preprocessing_summary,
        causal_assumptions=all_assumptions,
        statistical_evidence=tig.statistical_evidence,
        overall_evidence_status=overall_status.value,
        limitations=limitations,
    )

    rel_objs = [
        DiscoveredRelationship(analysis=analysis, **rel) for rel in tig.relationships
    ]
    DiscoveredRelationship.objects.bulk_create(rel_objs)

    CausalGraphSnapshot.objects.create(
        analysis=analysis,
        version=1,
        content_hash=graph_json["content_hash"],
        graph_json=graph_json,
    )

    CausalEffectEstimate.objects.create(
        analysis=analysis,
        treatment=treatment,
        outcome=outcome,
        common_causes=common_causes,
        identifiability_status=dowhy_res.identifiability_status,
        identified_estimand=dowhy_res.identified_estimand,
        estimation_method=dowhy_res.estimation_method,
        estimated_effect=dowhy_res.estimated_effect,
        confidence_interval=dowhy_res.confidence_interval,
        standard_error=dowhy_res.standard_error,
        refutation_results=dowhy_res.refutation_results,
        causal_assumptions=dowhy_res.causal_assumptions,
        evidence_status=dowhy_res.final_evidence_status,
    )

    return build_report_from_run(analysis)


def evaluate_proposed_effect(
    payload: EffectEvaluationInput,
    *,
    user: Any = None,
) -> CausalEffectEstimate:
    """Evaluate a proposed treatment -> outcome intervention on an existing analysis."""
    analysis_qs = CausalAnalysisRun.objects.select_related("dataset")
    if user is not None:
        analysis_qs = analysis_qs.filter(user=user)
    if payload.analysis_id is not None:
        analysis = analysis_qs.filter(id=payload.analysis_id).first()
        if analysis is None:
            raise ValueError(f"No causal analysis found for id '{payload.analysis_id}'.")
    else:
        analysis = analysis_qs.filter(incident_id=payload.incident_id).first()
        if analysis is None:
            raise ValueError(f"No causal analysis found for incident '{payload.incident_id}'.")

    category = ScenarioCategory(analysis.scenario_category)
    scenario_def = get_scenario_definition(category)
    prep = preprocess_telemetry(
        analysis.dataset.records_json,
        list(dict.fromkeys([*scenario_def.variables, payload.treatment, payload.outcome, *payload.common_causes])),
        sampling_interval_seconds=analysis.dataset.sampling_interval_seconds,
    )

    is_exp = payload.is_experimental_data or analysis.dataset.is_experimental_data
    dowhy_res = run_dowhy_workflow(
        prep.dataframe,
        treatment=payload.treatment,
        outcome=payload.outcome,
        common_causes=payload.common_causes,
        causal_graph=None,
        is_experimental=is_exp,
        random_seed=payload.random_seed,
    )

    return CausalEffectEstimate.objects.create(
        analysis=analysis,
        treatment=payload.treatment,
        outcome=payload.outcome,
        common_causes=payload.common_causes,
        identifiability_status=dowhy_res.identifiability_status,
        identified_estimand=dowhy_res.identified_estimand,
        estimation_method=dowhy_res.estimation_method,
        estimated_effect=dowhy_res.estimated_effect,
        confidence_interval=dowhy_res.confidence_interval,
        standard_error=dowhy_res.standard_error,
        refutation_results=dowhy_res.refutation_results,
        causal_assumptions=dowhy_res.causal_assumptions,
        evidence_status=dowhy_res.final_evidence_status,
    )


def build_report_from_run(analysis: CausalAnalysisRun) -> CausalAnalysisReport:
    """Assemble the structured CausalAnalysisReport from persisted ORM models."""
    rels = [
        DiscoveredRelationshipOut(
            source_variable=r.source_variable,
            target_variable=r.target_variable,
            time_lag=r.time_lag,
            edge_type=r.edge_type,  # type: ignore[arg-type]
            test_statistic=r.test_statistic,
            p_value=r.p_value,
            adjusted_p_value=r.adjusted_p_value,
            selected_method=r.selected_method,
            ci_test_used=r.ci_test_used,
            supporting_observations=r.supporting_observations,
            discovery_status=r.discovery_status,
        )
        for r in analysis.relationships.all()
    ]
    latest_effect = analysis.effect_estimates.first()
    graph_snapshot = getattr(analysis, "graph_snapshot", None)

    est_dict = None
    ref_list: list[RefutationResultOut] = []
    if latest_effect is not None:
        if latest_effect.estimated_effect is not None:
            est_dict = {
                "estimation_method": latest_effect.estimation_method,
                "estimated_effect": latest_effect.estimated_effect,
                "confidence_interval": latest_effect.confidence_interval,
                "standard_error": latest_effect.standard_error,
                "identified_estimand": latest_effect.identified_estimand,
            }
        ref_list = [RefutationResultOut(**r) for r in latest_effect.refutation_results]

    return CausalAnalysisReport(
        incident_id=analysis.incident_id,
        analysis_id=str(analysis.id),
        scenario_category=ScenarioCategory(analysis.scenario_category),
        variables_analyzed=analysis.variables_analyzed,
        preprocessing_summary=analysis.preprocessing_summary,
        algorithm_used=analysis.algorithm_used,
        conditional_independence_test_used=analysis.ci_test_used,
        causal_assumptions=analysis.causal_assumptions,
        discovered_relationships=rels,
        statistical_evidence=analysis.statistical_evidence,
        graph_representation=graph_snapshot.graph_json if graph_snapshot else {},
        proposed_treatment=latest_effect.treatment if latest_effect else None,
        proposed_outcome=latest_effect.outcome if latest_effect else None,
        identifiability_status=(
            latest_effect.identifiability_status
            if latest_effect
            else analysis.overall_evidence_status
        ),
        estimated_causal_effect=est_dict,
        refutation_results=ref_list,
        overall_evidence_status=EvidenceStatus(analysis.overall_evidence_status),
        limitations=analysis.limitations,
    )
