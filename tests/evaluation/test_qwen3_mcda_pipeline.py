"""Comprehensive Phase 9 test suite for Qwen3-Based Decision Generation, Evaluation, and MCDA Selection."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
import unittest
from typing import Any

import causaltwin.cloudlstm as cloudlstm_pkg
import chronous as chronous_pkg
import NNR as nnr_pkg
from data_pipeline.workflow import run_qwen3_mcda_decision_workflow
from optimization.config import load_limits
from optimization.optimizer import (
    MCDA_CRITERION_DOCUMENTATION,
    MCDA_TIE_BREAKING_RULES,
    PROVISIONAL_MCDA_WEIGHTS,
    evaluate_candidate_mcda,
    rank_and_select_mcda_solution,
    resolve_mcda_weights,
)
from transformer.qwen_runner import (
    QwenGenerationError,
    build_structured_qwen_candidate_payload,
    generate_candidates_with_qwen3,
    parse_qwen_decision_output,
)
from transformer.schemas import (
    CandidateLifecycleStatus,
    CandidateSolution,
    MetricImpactSpec,
    ValidationError,
    validate_candidate_batch,
    validate_candidate_solution,
)
from validation.docker_runner import run_candidate_intervention_experiment


def _make_valid_candidate_dict(
    candidate_id: str = "cand_1_scale_replicas",
    intervention_name: str = "scale_replicas",
    parameters: dict[str, Any] | None = None,
    latency_ms: float | None = -65.0,
    cpu_pct: float | None = -18.0,
    memory_pct: float | None = -6.0,
    error_rate: float | None = -0.003,
    throughput_rps: float | None = 42.0,
    cost_usd_hr: float | None = 35.0,
    basis: str = "model_estimate",
    execution_risk: str = "low",
    reversible: bool = True,
    rollback_seconds: int = 20,
) -> dict[str, Any]:
    return {
        "candidate_id": candidate_id,
        "root_cause_hypothesis": "Horizontal worker and CPU saturation on payment-service",
        "supporting_evidence": ["Observed p99 latency 248ms and CPU 78.5%"],
        "intervention_name": intervention_name,
        "intervention_parameters": parameters if parameters is not None else {"replicas": 4, "current_replicas": 2},
        "explanation": "Scale payment-service from 2 to 4 replicas to relieve worker saturation.",
        "expected_latency_impact": {
            "value": latency_ms,
            "unit": "ms",
            "basis": "missing" if latency_ms is None else basis,
            "direction": "decrease" if latency_ms is not None and latency_ms < 0 else "unknown",
        },
        "expected_cpu_impact": {
            "value": cpu_pct,
            "unit": "%",
            "basis": "missing" if cpu_pct is None else basis,
            "direction": "decrease" if cpu_pct is not None and cpu_pct < 0 else "unknown",
        },
        "expected_memory_impact": {
            "value": memory_pct,
            "unit": "%",
            "basis": "missing" if memory_pct is None else basis,
            "direction": "decrease" if memory_pct is not None and memory_pct < 0 else "unknown",
        },
        "expected_error_rate_impact": {
            "value": error_rate,
            "unit": "ratio",
            "basis": "missing" if error_rate is None else basis,
            "direction": "decrease" if error_rate is not None and error_rate < 0 else "unknown",
        },
        "expected_throughput_impact": {
            "value": throughput_rps,
            "unit": "rps",
            "basis": "missing" if throughput_rps is None else basis,
            "direction": "increase" if throughput_rps is not None and throughput_rps > 0 else "unknown",
        },
        "resource_cost": {
            "value": cost_usd_hr,
            "unit": "USD/hr",
            "basis": "missing" if cost_usd_hr is None else basis,
            "direction": "increase",
        },
        "execution_risk": execution_risk,
        "prerequisites": ["Cluster has capacity for 4 replicas"],
        "safety_constraints": ["max_replicas <= 8", "max_hourly_cost <= 100 USD/hr"],
        "validation_plan": {
            "required_metrics": ["latency_p99_ms", "cpu_pct", "memory_pct", "error_rate_ratio", "throughput_rps"],
            "observation_window_seconds": 60,
        },
        "rollback_plan": {
            "command": "kubectl scale deployment/payment-service --replicas=2",
            "steps": ["Restore replica count to 2", "Verify baseline stabilization"],
            "reversible": reversible,
            "estimated_rollback_seconds": rollback_seconds,
        },
        "evidence_status": "GENERATED",
    }


class TestPhase9Qwen3Generation(unittest.TestCase):
    """Phase 9.1 — Qwen3 tests."""

    def test_valid_structured_output(self) -> None:
        payload = build_structured_qwen_candidate_payload(
            test_case_id="tc_payment_01",
            service="payment-service",
            query="payment-service p99 latency spike to 248ms with CPU 78.5%",
            telemetry_summary={
                "is_real_telemetry": True,
                "current_replicas": 2,
                "current_pool_size": 10,
                "latency_p99_ms": 248.0,
                "cpu_pct": 78.5,
                "memory_pct": 64.0,
                "error_rate_ratio": 0.0085,
                "throughput_rps": 225.0,
            },
        )
        raw_json = json.dumps(payload)
        parsed = parse_qwen_decision_output(
            raw_json,
            test_case_id="tc_payment_01",
            service="payment-service",
        )
        self.assertEqual(parsed.test_case_id, "tc_payment_01")
        self.assertEqual(parsed.model_name, "Qwen/Qwen3-1.7B")
        self.assertGreaterEqual(len(parsed.root_cause_hypotheses), 2)
        self.assertGreaterEqual(len(parsed.candidates), 3)

    def test_invalid_json_rejected(self) -> None:
        with self.assertRaises(QwenGenerationError) as ctx:
            parse_qwen_decision_output(
                "<think>reasoning</think>{not valid json",
                test_case_id="tc_01",
                service="payment-service",
            )
        self.assertEqual(ctx.exception.reason_code, "INVALID_JSON")

    def test_missing_required_fields_rejected(self) -> None:
        incomplete = {
            "test_case_id": "tc_01",
            "service": "payment-service",
            "root_cause_hypotheses": [
                {
                    "hypothesis_id": "h1",
                    "root_cause_hypothesis": "CPU saturation",
                    "reasoning": "High CPU",
                }
            ],
            "candidates": [
                {
                    "candidate_id": "c1",
                    # missing intervention_name, expected_latency_impact, etc.
                }
            ],
        }
        with self.assertRaises(QwenGenerationError) as ctx:
            parse_qwen_decision_output(
                json.dumps(incomplete),
                test_case_id="tc_01",
                service="payment-service",
            )
        self.assertEqual(ctx.exception.reason_code, "MISSING_REQUIRED_FIELDS")

    def test_empty_candidate_or_hypothesis_generation_rejected(self) -> None:
        empty_candidates = {
            "test_case_id": "tc_01",
            "service": "payment-service",
            "root_cause_hypotheses": [
                {
                    "hypothesis_id": "h1",
                    "root_cause_hypothesis": "CPU saturation on payment-service",
                    "reasoning": "Elevated CPU",
                }
            ],
            "candidates": [],
        }
        with self.assertRaises(QwenGenerationError) as ctx:
            parse_qwen_decision_output(
                json.dumps(empty_candidates),
                test_case_id="tc_01",
                service="payment-service",
            )
        self.assertEqual(ctx.exception.reason_code, "EMPTY_CANDIDATES")

    def test_hallucinated_measurements_and_selection_rejected(self) -> None:
        payload = build_structured_qwen_candidate_payload(
            test_case_id="tc_01",
            service="payment-service",
            query="latency spike",
            telemetry_summary={"is_real_telemetry": True, "latency_p99_ms": 200.0},
        )
        # 1. Forbidden top-level hallucination key
        bad_payload_1 = dict(payload)
        bad_payload_1["measured_p_value"] = 0.001
        with self.assertRaises(QwenGenerationError) as ctx1:
            parse_qwen_decision_output(
                json.dumps(bad_payload_1),
                test_case_id="tc_01",
                service="payment-service",
            )
        self.assertEqual(ctx1.exception.reason_code, "HALLUCINATED_MEASUREMENT")

        # 2. Candidate directly declaring evidence_status=SELECTED
        bad_payload_2 = json.loads(json.dumps(payload))
        bad_payload_2["candidates"][0]["evidence_status"] = "SELECTED"
        with self.assertRaises(QwenGenerationError) as ctx2:
            parse_qwen_decision_output(
                json.dumps(bad_payload_2),
                test_case_id="tc_01",
                service="payment-service",
            )
        self.assertEqual(ctx2.exception.reason_code, "HALLUCINATED_STATUS")

        # 3. Candidate claiming basis="measured" from LLM output
        bad_payload_3 = json.loads(json.dumps(payload))
        bad_payload_3["candidates"][0]["expected_latency_impact"]["basis"] = "measured"
        with self.assertRaises(QwenGenerationError) as ctx3:
            parse_qwen_decision_output(
                json.dumps(bad_payload_3),
                test_case_id="tc_01",
                service="payment-service",
            )
        self.assertEqual(ctx3.exception.reason_code, "HALLUCINATED_MEASUREMENT_BASIS")

    def test_model_timeout_and_inference_failure(self) -> None:
        def _slow_completion(_messages: list[dict[str, str]]) -> str:
            time.sleep(0.03)
            return "{}"

        with self.assertRaises(QwenGenerationError) as timeout_ctx:
            generate_candidates_with_qwen3(
                test_case_id="tc_timeout",
                service="payment-service",
                query="latency spike",
                raw_completion_fn=_slow_completion,
                timeout_seconds=0.001,
            )
        self.assertEqual(timeout_ctx.exception.reason_code, "INFERENCE_TIMEOUT")

        def _failing_completion(_messages: list[dict[str, str]]) -> str:
            raise RuntimeError("CUDA out of memory")

        with self.assertRaises(QwenGenerationError) as fail_ctx:
            generate_candidates_with_qwen3(
                test_case_id="tc_fail",
                service="payment-service",
                query="latency spike",
                raw_completion_fn=_failing_completion,
            )
        self.assertEqual(fail_ctx.exception.reason_code, "INFERENCE_FAILURE")


class TestPhase9CandidateValidation(unittest.TestCase):
    """Phase 9.2 — Candidate validation tests."""

    def setUp(self) -> None:
        self.limits = load_limits("optimization/configs/payment-service.yaml")

    def test_unsafe_interventions_rejected(self) -> None:
        c_dict = _make_valid_candidate_dict(
            candidate_id="cand_unsafe",
            intervention_name="delete_database",
            parameters={"replicas": 2},
        )
        cand = CandidateSolution.model_validate(c_dict)
        outcome = validate_candidate_solution(cand, limits=self.limits)
        self.assertFalse(outcome.valid)
        self.assertFalse(outcome.safe_to_test)
        self.assertEqual(outcome.status, CandidateLifecycleStatus.VALIDATION_FAILED)
        self.assertTrue(any("UNSAFE_INTERVENTION" in r for r in outcome.rejection_reasons))

    def test_unsupported_intervention_parameters_rejected(self) -> None:
        c_dict = _make_valid_candidate_dict(
            candidate_id="cand_bad_param",
            intervention_name="scale_replicas",
            parameters={"replicas": 4, "undocumented_kernel_flag": True},
        )
        cand = CandidateSolution.model_validate(c_dict)
        outcome = validate_candidate_solution(cand, limits=self.limits)
        self.assertFalse(outcome.valid)
        self.assertTrue(any("UNSUPPORTED_PARAMETERS" in r for r in outcome.rejection_reasons))

    def test_infeasible_resource_configurations_rejected(self) -> None:
        c_dict = _make_valid_candidate_dict(
            candidate_id="cand_overscale",
            intervention_name="scale_replicas",
            parameters={"replicas": 12, "current_replicas": 2},
            cost_usd_hr=120.0,
        )
        cand = CandidateSolution.model_validate(c_dict)
        outcome = validate_candidate_solution(cand, limits=self.limits, current_state={"replicas": 2})
        self.assertFalse(outcome.valid)
        self.assertTrue(any("REPLICA_LIMIT_EXCEEDED" in r for r in outcome.rejection_reasons))
        self.assertTrue(any("REPLICA_STEP_LIMIT_EXCEEDED" in r for r in outcome.rejection_reasons))
        self.assertTrue(any("BUDGET_LIMIT_EXCEEDED" in r for r in outcome.rejection_reasons))

    def test_missing_prerequisites_and_irreversible_rollback_rejected(self) -> None:
        c_dict = _make_valid_candidate_dict(candidate_id="cand_no_prereq", reversible=False)
        c_dict["prerequisites"] = []
        cand = CandidateSolution.model_validate(c_dict)
        outcome = validate_candidate_solution(cand, limits=self.limits)
        self.assertFalse(outcome.valid)
        self.assertTrue(any("MISSING_PREREQUISITES" in r for r in outcome.rejection_reasons))
        self.assertTrue(any("IRREVERSIBLE_INTERVENTION" in r for r in outcome.rejection_reasons))

    def test_invalid_units_rejected(self) -> None:
        c_dict = _make_valid_candidate_dict(candidate_id="cand_bad_unit")
        c_dict["expected_latency_impact"]["unit"] = "seconds"
        cand = CandidateSolution.model_validate(c_dict)
        outcome = validate_candidate_solution(cand, limits=self.limits)
        self.assertFalse(outcome.valid)
        self.assertTrue(any("INVALID_UNIT" in r for r in outcome.rejection_reasons))

    def test_missing_measurements_never_replaced_with_zero(self) -> None:
        # Missing metric must have value=None and basis="missing"
        spec = MetricImpactSpec(value=None, unit="ms", basis="missing", direction="unknown")
        self.assertIsNone(spec.value)
        self.assertEqual(spec.basis, "missing")

        # Attempting to pass a numeric 0.0 when basis="missing" must fail validation
        with self.assertRaises(ValidationError):
            MetricImpactSpec(value=0.0, unit="ms", basis="missing", direction="unknown")

        # Attempting to pass value=None with basis="model_estimate" must fail validation
        with self.assertRaises(ValidationError):
            MetricImpactSpec(value=None, unit="ms", basis="model_estimate", direction="unknown")

    def test_duplicate_candidates_rejected(self) -> None:
        c1 = CandidateSolution.model_validate(_make_valid_candidate_dict(candidate_id="cand_dup"))
        c2 = CandidateSolution.model_validate(_make_valid_candidate_dict(candidate_id="cand_dup"))
        c3 = CandidateSolution.model_validate(
            _make_valid_candidate_dict(
                candidate_id="cand_same_params",
                parameters={"replicas": 4, "current_replicas": 2},
            )
        )
        outcomes = validate_candidate_batch([c1, c2, c3], limits=self.limits)
        self.assertTrue(outcomes[0].valid)
        self.assertFalse(outcomes[1].valid)
        self.assertIn("DUPLICATE_CANDIDATE_ID:cand_dup", outcomes[1].rejection_reasons)
        self.assertFalse(outcomes[2].valid)
        self.assertTrue(any("DUPLICATE_INTERVENTION_SIGNATURE" in r for r in outcomes[2].rejection_reasons))


class TestPhase9McdaRankingAndSelection(unittest.TestCase):
    """Phase 9.3 — MCDA tests."""

    def setUp(self) -> None:
        self.limits = load_limits("optimization/configs/payment-service.yaml")
        self.baseline = {
            "is_real_telemetry": True,
            "latency_p99_ms": 248.0,
            "cpu_pct": 78.5,
            "memory_pct": 64.0,
            "error_rate_ratio": 0.0085,
            "throughput_rps": 225.0,
        }

    def test_weights_and_criterion_documentation_complete(self) -> None:
        weights = resolve_mcda_weights()
        self.assertAlmostEqual(sum(weights.values()), 1.0, places=5)
        self.assertEqual(set(weights.keys()), set(PROVISIONAL_MCDA_WEIGHTS.keys()))
        self.assertEqual(set(weights.keys()), set(MCDA_CRITERION_DOCUMENTATION.keys()))
        self.assertGreaterEqual(len(MCDA_TIE_BREAKING_RULES), 5)

    def test_correct_normalization_and_score_calculation(self) -> None:
        cand = CandidateSolution.model_validate(_make_valid_candidate_dict())
        outcome = validate_candidate_solution(cand, limits=self.limits)
        exp_record = {
            "status": "MEASURED",
            "failed": False,
            "experiment_ids": ["exp_01"],
            "rollback_restored": True,
            "measured_deltas": {
                "latency_p99_ms": -80.0,
                "cpu_pct": -20.0,
                "memory_pct": -5.0,
                "error_rate_ratio": -0.004,
                "throughput_rps": 50.0,
            },
        }
        ev = evaluate_candidate_mcda(
            outcome,
            baseline_telemetry=self.baseline,
            experiment_record=exp_record,
            limits=self.limits,
        )
        self.assertTrue(ev["eligible_for_ranking"])
        self.assertTrue(ev["score_calculable"])
        self.assertIsNotNone(ev["final_mcda_score"])

        # All 9 criteria normalized into [0, 1]
        for crit, score in ev["criterion_scores"].items():
            self.assertGreaterEqual(score, 0.0, f"{crit} below 0")
            self.assertLessEqual(score, 1.0, f"{crit} above 1")

        # Improvement yields > 0.5 on latency, CPU, memory, error_rate, throughput
        self.assertGreater(ev["criterion_scores"]["latency_improvement"], 0.5)
        self.assertGreater(ev["criterion_scores"]["cpu_utilization_improvement"], 0.5)
        self.assertGreater(ev["criterion_scores"]["error_rate_impact"], 0.5)
        self.assertGreater(ev["criterion_scores"]["throughput_improvement"], 0.5)

        # Verify weighted sum matches final_mcda_score
        expected_sum = round(sum(ev["weighted_criterion_scores"].values()), 6)
        self.assertAlmostEqual(ev["final_mcda_score"], expected_sum, places=5)

    def test_positive_and_negative_impacts_and_missing_metric_handling(self) -> None:
        # Negative impact (degradation) produces criterion score < 0.5
        cand_deg = CandidateSolution.model_validate(
            _make_valid_candidate_dict(
                candidate_id="cand_degrade",
                latency_ms=30.0,  # latency worsened by +30ms
                throughput_rps=-40.0,  # throughput dropped by 40 rps
            )
        )
        outcome_deg = validate_candidate_solution(cand_deg, limits=self.limits)
        ev_deg = evaluate_candidate_mcda(
            outcome_deg,
            baseline_telemetry=self.baseline,
            limits=self.limits,
        )
        self.assertLess(ev_deg["criterion_scores"]["latency_improvement"], 0.5)
        self.assertLess(ev_deg["criterion_scores"]["throughput_improvement"], 0.5)

        # Missing metric handling: score_calculable must be False and final_mcda_score must be None
        cand_missing = CandidateSolution.model_validate(
            _make_valid_candidate_dict(
                candidate_id="cand_missing",
                latency_ms=None,
            )
        )
        outcome_missing = validate_candidate_solution(cand_missing, limits=self.limits)
        ev_missing = evaluate_candidate_mcda(
            outcome_missing,
            baseline_telemetry=self.baseline,
            limits=self.limits,
        )
        self.assertFalse(ev_missing["eligible_for_ranking"])
        self.assertFalse(ev_missing["score_calculable"])
        self.assertIsNone(ev_missing["final_mcda_score"])

    def test_highest_raw_numbers_rejected_by_safety_rules_and_tie_breaking(self) -> None:
        # Candidate A: Huge raw numbers (-150ms latency) but violates max_replicas=8
        cand_unsafe_high = CandidateSolution.model_validate(
            _make_valid_candidate_dict(
                candidate_id="cand_a_unsafe_high_raw",
                parameters={"replicas": 12, "current_replicas": 2},
                latency_ms=-150.0,
                cpu_pct=-50.0,
                throughput_rps=120.0,
                cost_usd_hr=120.0,
            )
        )
        # Candidate B & C: Identical metrics and risk, testing deterministic tie-breaking by candidate_id
        cand_b = CandidateSolution.model_validate(
            _make_valid_candidate_dict(
                candidate_id="cand_b_safe",
                parameters={"replicas": 4, "current_replicas": 2},
            )
        )
        cand_c = CandidateSolution.model_validate(
            _make_valid_candidate_dict(
                candidate_id="cand_c_safe",
                intervention_name="parameter_tuning",
                parameters={"pool_size": 20},
            )
        )
        outcomes = validate_candidate_batch([cand_unsafe_high, cand_b, cand_c], limits=self.limits)
        exp_records = {
            "cand_b_safe": {
                "status": "MEASURED",
                "failed": False,
                "experiment_ids": ["exp_b"],
                "rollback_restored": True,
                "measured_deltas": {
                    "latency_p99_ms": -65.0,
                    "cpu_pct": -18.0,
                    "memory_pct": -6.0,
                    "error_rate_ratio": -0.003,
                    "throughput_rps": 42.0,
                },
            },
            "cand_c_safe": {
                "status": "MEASURED",
                "failed": False,
                "experiment_ids": ["exp_c"],
                "rollback_restored": True,
                "measured_deltas": {
                    "latency_p99_ms": -65.0,
                    "cpu_pct": -18.0,
                    "memory_pct": -6.0,
                    "error_rate_ratio": -0.003,
                    "throughput_rps": 42.0,
                },
            },
        }
        result = rank_and_select_mcda_solution(
            outcomes,
            baseline_telemetry=self.baseline,
            experiment_records_by_id=exp_records,
            limits=self.limits,
        )
        self.assertEqual(result["status"], "SELECTED")
        # cand_a_unsafe_high_raw was rejected despite highest raw numbers; cand_b_safe wins tie-break over cand_c_safe
        self.assertEqual(result["selected_candidate_id"], "cand_b_safe")

    def test_no_eligible_candidates_returns_no_validated_solution(self) -> None:
        cand_bad = CandidateSolution.model_validate(
            _make_valid_candidate_dict(
                candidate_id="cand_bad",
                parameters={"replicas": 14, "current_replicas": 2},
            )
        )
        outcomes = validate_candidate_batch([cand_bad], limits=self.limits)
        result = rank_and_select_mcda_solution(
            outcomes,
            baseline_telemetry=self.baseline,
            limits=self.limits,
        )
        self.assertEqual(result["status"], "NO_VALIDATED_SOLUTION")
        self.assertIsNone(result["selected_candidate"])


class TestPhase9ExperimentalEvaluation(unittest.TestCase):
    """Phase 9.4 — Experimental evaluation tests."""

    def setUp(self) -> None:
        self.limits = load_limits("optimization/configs/payment-service.yaml")
        self.cand = CandidateSolution.model_validate(_make_valid_candidate_dict(candidate_id="cand_1"))
        self.outcome = validate_candidate_solution(self.cand, limits=self.limits)

    def test_baseline_unavailable_and_testbed_unavailable(self) -> None:
        # Testbed unavailable when execute_live=False and no probe hooks provided
        res_unavail = run_candidate_intervention_experiment(
            self.outcome,
            test_case_id="tc_1",
            service="payment-service",
            execute_live=False,
        )
        self.assertEqual(res_unavail["status"], "UNVERIFIED")
        self.assertEqual(res_unavail["failure_reason"], "TESTBED_DRY_RUN_ONLY")

        # Baseline unavailable when baseline_probe_fn returns empty dict
        res_base_fail = run_candidate_intervention_experiment(
            self.outcome,
            test_case_id="tc_1",
            service="payment-service",
            baseline_probe_fn=lambda _c, _t: {},
            apply_intervention_fn=lambda _c, _t: {"applied": True},
            post_probe_fn=lambda _c, _t: {},
            restore_environment_fn=lambda _c, _t: True,
        )
        self.assertTrue(res_base_fail["failed"])
        self.assertEqual(res_base_fail["status"], "EXPERIMENT_FAILED")
        self.assertIn("BASELINE_UNAVAILABLE", res_base_fail["failure_reason"])

    def test_intervention_execution_failure_and_incomplete_measurements(self) -> None:
        valid_metrics = {
            "latency_p99_ms": 240.0,
            "cpu_pct": 75.0,
            "memory_pct": 60.0,
            "error_rate_ratio": 0.008,
            "throughput_rps": 220.0,
        }
        # Intervention execution failure still triggers rollback in finally block
        rollback_calls: list[int] = []
        res_apply_fail = run_candidate_intervention_experiment(
            self.outcome,
            test_case_id="tc_1",
            service="payment-service",
            baseline_probe_fn=lambda _c, _t: valid_metrics,
            apply_intervention_fn=lambda _c, _t: {"applied": False, "error": "kubectl timeout"},
            post_probe_fn=lambda _c, _t: valid_metrics,
            restore_environment_fn=lambda _c, _t: (rollback_calls.append(_t) or True),
        )
        self.assertTrue(res_apply_fail["failed"])
        self.assertEqual(res_apply_fail["status"], "EXPERIMENT_FAILED")
        self.assertIn("INTERVENTION_EXECUTION_FAILED", res_apply_fail["failure_reason"])
        self.assertEqual(len(rollback_calls), 1)

        # Incomplete post-intervention metrics (missing throughput_rps)
        incomplete_post = dict(valid_metrics)
        incomplete_post["throughput_rps"] = None  # type: ignore[assignment]
        res_inc = run_candidate_intervention_experiment(
            self.outcome,
            test_case_id="tc_1",
            service="payment-service",
            baseline_probe_fn=lambda _c, _t: valid_metrics,
            apply_intervention_fn=lambda _c, _t: {"applied": True},
            post_probe_fn=lambda _c, _t: incomplete_post,
            restore_environment_fn=lambda _c, _t: True,
        )
        self.assertTrue(res_inc["failed"])
        self.assertIn("INCOMPLETE_MEASUREMENTS:post_missing_throughput_rps", res_inc["failure_reason"])

    def test_repeated_trial_consistency_and_failed_rollback_and_associations(self) -> None:
        base_m = {
            "latency_p99_ms": 240.0,
            "cpu_pct": 75.0,
            "memory_pct": 60.0,
            "error_rate_ratio": 0.008,
            "throughput_rps": 220.0,
        }
        # Trial 0 improves latency (-60ms), Trial 1 worsens latency (+50ms) -> INCONSISTENT_REPEATED_TRIALS
        def _inconsistent_post(_c: Any, trial_idx: int) -> dict[str, Any]:
            return {
                "latency_p99_ms": 180.0 if trial_idx == 0 else 290.0,
                "cpu_pct": 60.0,
                "memory_pct": 55.0,
                "error_rate_ratio": 0.004,
                "throughput_rps": 250.0,
            }

        res_inconsistent = run_candidate_intervention_experiment(
            self.outcome,
            test_case_id="tc_1",
            service="payment-service",
            num_trials=2,
            baseline_probe_fn=lambda _c, _t: base_m,
            apply_intervention_fn=lambda _c, _t: {"applied": True},
            post_probe_fn=_inconsistent_post,
            restore_environment_fn=lambda _c, _t: True,
        )
        self.assertTrue(res_inconsistent["failed"])
        self.assertIn("INCONSISTENT_REPEATED_TRIALS", res_inconsistent["failure_reason"])

        # Failed rollback marks experiment as EXPERIMENT_FAILED
        res_rb_fail = run_candidate_intervention_experiment(
            self.outcome,
            test_case_id="tc_1",
            service="payment-service",
            baseline_probe_fn=lambda _c, _t: base_m,
            apply_intervention_fn=lambda _c, _t: {"applied": True},
            post_probe_fn=lambda _c, _t: {**base_m, "latency_p99_ms": 175.0},
            restore_environment_fn=lambda _c, _t: False,
        )
        self.assertTrue(res_rb_fail["failed"])
        self.assertEqual(res_rb_fail["status"], "EXPERIMENT_FAILED")
        self.assertFalse(res_rb_fail["rollback_restored"])

        # Mismatched candidate_id association in post_probe_fn is rejected
        res_bad_assoc = run_candidate_intervention_experiment(
            self.outcome,
            test_case_id="tc_1",
            service="payment-service",
            baseline_probe_fn=lambda _c, _t: base_m,
            apply_intervention_fn=lambda _c, _t: {"applied": True},
            post_probe_fn=lambda _c, _t: {**base_m, "latency_p99_ms": 175.0, "candidate_id": "wrong_cand"},
            restore_environment_fn=lambda _c, _t: True,
        )
        self.assertTrue(res_bad_assoc["failed"])
        self.assertIn("MISMATCHED_EXPERIMENT_ASSOCIATION", res_bad_assoc["failure_reason"])


class TestPhase9EndToEndWorkflow(unittest.TestCase):
    """Phase 9.5 — End-to-end workflow and Phase 7 archiving tests."""

    def test_archived_models_status_and_checkpoints_preserved(self) -> None:
        self.assertFalse(cloudlstm_pkg.ACTIVE_IN_RECOMMENDATION_PIPELINE)
        self.assertEqual(cloudlstm_pkg.PIPELINE_STATUS, "ARCHIVED_INACTIVE")
        self.assertFalse(chronous_pkg.ACTIVE_IN_RECOMMENDATION_PIPELINE)
        self.assertEqual(chronous_pkg.PIPELINE_STATUS, "ARCHIVED_INACTIVE")
        self.assertFalse(nnr_pkg.ACTIVE_IN_RECOMMENDATION_PIPELINE)
        self.assertEqual(nnr_pkg.ACTIVE_RANKING_MECHANISM, "MCDA")

        # Verify existing checkpoints under models/ were not deleted
        self.assertTrue(Path("models/causaltwin_nnr_v1/utility_mlp.pt").exists())
        self.assertTrue(Path("models/causaltwin_cloudlstm_v1/model.pt").exists())

    def test_end_to_end_measured_selection_and_insufficient_evidence_gate(self) -> None:
        baseline_metrics = {
            "latency_p99_ms": 248.0,
            "cpu_pct": 78.5,
            "memory_pct": 64.0,
            "error_rate_ratio": 0.0085,
            "throughput_rps": 225.0,
        }

        def _post_probe(cand: Any, _trial: int) -> dict[str, Any]:
            if cand.candidate_id == "cand_1_scale_replicas":
                return {
                    "latency_p99_ms": 162.0,
                    "cpu_pct": 54.0,
                    "memory_pct": 56.0,
                    "error_rate_ratio": 0.0040,
                    "throughput_rps": 278.0,
                }
            return {
                "latency_p99_ms": 208.0,
                "cpu_pct": 74.0,
                "memory_pct": 67.5,
                "error_rate_ratio": 0.0068,
                "throughput_rps": 246.0,
            }

        with tempfile.TemporaryDirectory() as tmpdir:
            store_path = Path(tmpdir) / "experiments.jsonl"
            # 1. Full end-to-end run with measured testbed verification -> SELECTED
            res_selected = run_qwen3_mcda_decision_workflow(
                test_case_id="tc_e2e_measured",
                service="payment-service",
                query="payment-service p99 latency 248ms and CPU saturation at 78.5%",
                telemetry_df=baseline_metrics,
                is_real_telemetry=True,
                telemetry_source="prometheus_testbed",
                num_experiment_trials=2,
                baseline_probe_fn=lambda _c, _t: baseline_metrics,
                apply_intervention_fn=lambda _c, _t: {"applied": True},
                post_probe_fn=_post_probe,
                restore_environment_fn=lambda _c, _t: True,
                reproducibility_store_path=store_path,
            )
            self.assertEqual(res_selected["status"], "SELECTED")
            self.assertIsNotNone(res_selected["selected_recommendation"])
            self.assertEqual(
                res_selected["selected_recommendation"]["candidate_id"],
                "cand_1_scale_replicas",
            )
            self.assertTrue(store_path.exists())
            stored_lines = store_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertGreaterEqual(len(stored_lines), 1)

            # 2. End-to-end run when evidence is insufficient (no real telemetry & dry-run testbed) -> NO_VALIDATED_SOLUTION
            res_unverified = run_qwen3_mcda_decision_workflow(
                test_case_id="tc_e2e_unverified",
                service="payment-service",
                query="payment-service latency spike with unverified snapshot",
                telemetry_df=None,
                is_real_telemetry=False,
                execute_docker_live=False,
            )
            self.assertEqual(res_unverified["status"], "NO_VALIDATED_SOLUTION")
            self.assertIsNone(res_unverified["selected_recommendation"])

    def test_qwen3_singleton_instance_reuse_and_model_unavailable_handling(self) -> None:
        from transformer.qwen_runner import (
            get_qwen_singleton_stats,
            get_shared_qwen_generator,
            reset_shared_qwen_generator_for_tests,
            set_shared_qwen_generator_for_tests,
        )

        reset_shared_qwen_generator_for_tests()

        class _StubQwenGenerator:
            def __init__(self) -> None:
                self.device = "cpu"
                self.call_count = 0

            def generate_raw_completion(
                self,
                messages: list[dict[str, str]],
                *,
                max_new_tokens: int | None = None,
            ) -> str:
                _ = (messages, max_new_tokens)
                self.call_count += 1
                payload = build_structured_qwen_candidate_payload(
                    test_case_id="tc_singleton",
                    service="payment-service",
                    query="payment-service p99 latency spike",
                    telemetry_summary={"latency_p99_ms": 240.0, "cpu_pct": 78.0},
                    max_candidates=3,
                )
                return json.dumps(payload)

        factory_calls = 0

        def _factory() -> _StubQwenGenerator:
            nonlocal factory_calls
            factory_calls += 1
            return _StubQwenGenerator()

        gen1, init_dur1, reused1 = get_shared_qwen_generator(factory_fn=_factory)
        gen2, init_dur2, reused2 = get_shared_qwen_generator(factory_fn=_factory)
        self.assertIs(gen1, gen2)
        self.assertEqual(factory_calls, 1)
        self.assertGreaterEqual(init_dur1, 0.0)
        self.assertEqual(init_dur1, init_dur2)
        self.assertFalse(reused1)
        self.assertTrue(reused2)

        # Reused singleton works across multiple generate_candidates_with_qwen3 calls
        resp_a = generate_candidates_with_qwen3(
            test_case_id="tc_singleton",
            service="payment-service",
            query="payment-service p99 latency spike",
            telemetry_summary={"latency_p99_ms": 240.0, "cpu_pct": 78.0},
            max_candidates=3,
            use_shared_singleton=True,
        )
        resp_b = generate_candidates_with_qwen3(
            test_case_id="tc_singleton",
            service="payment-service",
            query="payment-service p99 latency spike",
            telemetry_summary={"latency_p99_ms": 240.0, "cpu_pct": 78.0},
            max_candidates=3,
            use_shared_singleton=True,
        )
        self.assertEqual(len(resp_a.candidates), 3)
        self.assertEqual(len(resp_b.candidates), 3)
        self.assertEqual(gen1.call_count, 2)
        stats = get_qwen_singleton_stats()
        self.assertEqual(stats["init_count"], 1)
        self.assertTrue(stats["reused_instance"])

        # MODEL_UNAVAILABLE raised when factory fails
        reset_shared_qwen_generator_for_tests()

        def _failing_factory() -> Any:
            raise RuntimeError("GPU OOM during model load")

        with self.assertRaises(QwenGenerationError) as ctx:
            get_shared_qwen_generator(factory_fn=_failing_factory)
        self.assertIn("MODEL_UNAVAILABLE", str(ctx.exception))

        # Restore clean state for subsequent tests
        set_shared_qwen_generator_for_tests(None)
        reset_shared_qwen_generator_for_tests()

    def test_real_telemetry_validation_units_timestamps_and_no_zero_fill(self) -> None:
        from data_pipeline.telemetry_connector import (
            resolve_chat_telemetry,
            validate_telemetry_records,
        )

        # 1. Production resolve_chat_telemetry with no telemetry returns insufficient_telemetry_data (no synthetic fallback)
        res_prod = resolve_chat_telemetry(
            domain="microservices",
            outcome_col="latency_p99",
            required_columns=["req", "replicas", "cpu", "latency_p99"],
            telemetry_records=None,
            prometheus_url="",
            allow_synthetic_fixture=False,
        )
        self.assertFalse(res_prod.is_real_telemetry)
        self.assertEqual(res_prod.source, "insufficient_telemetry_data")

        # 2. Missing values inside valid records are preserved as None (never zero-filled)
        records = [
            {
                "timestamp": 1730000000.0 + i * 15.0,
                "req": 120.0,
                "replicas": 2.0,
                "cpu": None if i == 3 else 0.72,
                "latency_p99": 215.0,
                "units": {"latency_p99": "ms", "cpu": "ratio", "req": "rps", "replicas": "count"},
            }
            for i in range(32)
        ]
        cleaned, report = validate_telemetry_records(
            records,
            ["req", "replicas", "cpu", "latency_p99"],
            require_timestamps=True,
        )
        self.assertTrue(report.is_valid)
        self.assertEqual(report.preserved_missing_counts["cpu"], 1)
        self.assertIsNone(cleaned[3]["cpu"])

        # 3. Invalid units are rejected
        bad_unit_records = [
            {
                "timestamp": 1730000000.0,
                "req": 120.0,
                "replicas": 2.0,
                "cpu": 0.72,
                "latency_p99": 215.0,
                "units": {"latency_p99": "kilograms"},
            }
        ]
        _, bad_report = validate_telemetry_records(
            bad_unit_records,
            ["req", "replicas", "cpu", "latency_p99"],
        )
        self.assertFalse(bad_report.is_valid)
        self.assertIn("latency_p99", bad_report.invalid_units)

    def test_preliminary_mcda_shortlisting_executes_docker_only_for_shortlisted_candidates(self) -> None:
        baseline_metrics = {
            "latency_p99_ms": 248.0,
            "cpu_pct": 78.5,
            "memory_pct": 64.0,
            "error_rate_ratio": 0.0085,
            "throughput_rps": 225.0,
        }
        executed_in_docker: list[str] = []

        def _apply_probe(cand: Any, _trial: int) -> dict[str, Any]:
            executed_in_docker.append(cand.candidate_id)
            return {"applied": True}

        def _post_probe(cand: Any, _trial: int) -> dict[str, Any]:
            if cand.candidate_id == "cand_1_scale_replicas":
                return {
                    "latency_p99_ms": 164.0,
                    "cpu_pct": 55.0,
                    "memory_pct": 56.0,
                    "error_rate_ratio": 0.0041,
                    "throughput_rps": 276.0,
                }
            return {
                "latency_p99_ms": 205.0,
                "cpu_pct": 72.0,
                "memory_pct": 66.0,
                "error_rate_ratio": 0.0065,
                "throughput_rps": 245.0,
            }

        res = run_qwen3_mcda_decision_workflow(
            test_case_id="tc_shortlist_15step",
            service="payment-service",
            query="payment-service p99 latency 248ms and CPU saturation at 78.5%",
            telemetry_df=baseline_metrics,
            is_real_telemetry=True,
            telemetry_source="prometheus_testbed",
            max_candidates=4,
            shortlist_top_k=2,
            num_experiment_trials=1,
            baseline_probe_fn=lambda _c, _t: baseline_metrics,
            apply_intervention_fn=_apply_probe,
            post_probe_fn=_post_probe,
            restore_environment_fn=lambda _c, _t: True,
        )

        # 4 candidates generated (3 safe-to-test + 1 unsafe rejected), shortlist_top_k=2
        self.assertEqual(len(res["candidates"]), 4)
        self.assertEqual(len(res["shortlisted_candidate_ids"]), 2)
        # Docker experiment executed ONLY for the 2 shortlisted candidates
        self.assertEqual(set(executed_in_docker), set(res["shortlisted_candidate_ids"]))
        self.assertNotIn("cand_3_rate_limiting", executed_in_docker)
        self.assertTrue(
            res["experiment_results"]["cand_3_rate_limiting"].get("skipped_by_shortlist")
        )
        self.assertEqual(
            res["experiment_results"]["cand_3_rate_limiting"].get("failure_reason"),
            "NOT_SHORTLISTED_BY_PRELIMINARY_MCDA",
        )

        # Stage-level timing information is populated across all workflow stages
        timings = res["stage_timings_ms"]
        for required_stage_key in (
            "telemetry_collection_ms",
            "causal_discovery_ms",
            "dowhy_estimation_ms",
            "qwen3_init_ms",
            "qwen3_inference_ms",
            "candidate_generation_ms",
            "candidate_validation_ms",
            "preliminary_mcda_ms",
            "docker_startup_ms",
            "docker_experiment_ms",
            "final_mcda_ms",
            "final_explanation_ms",
            "total_execution_ms",
        ):
            self.assertIn(required_stage_key, timings)
            self.assertGreaterEqual(float(timings[required_stage_key]), 0.0)


if __name__ == "__main__":
    unittest.main()
