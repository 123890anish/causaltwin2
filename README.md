# CausalTwin (casualtwin2) — Qwen3-1.7B & 9-Criterion MCDA Decision Engine

Cloud microservices observability, root-cause hypothesis generation, isolated Docker testbed verification, and deterministic **Multi-Criteria Decision Analysis (MCDA)** intervention selection powered by **`Qwen/Qwen3-1.7B`**.

## Active Architecture

```text
Test Case + Microservice Telemetry
        │
        ▼
Telemetry & Context Analyzer (data_pipeline/workflow.py)
        │
        ▼
Pretrained Qwen3 (Qwen/Qwen3-1.7B) Multi-Candidate Generator (transformer/qwen_runner.py)
        │
        ▼
Centralized Candidate Validation Engine (transformer/schemas.py)
  ├─ Enforces explicit units (ms, %, MB, ratio, rps, USD/hr) & provenance basis
  ├─ Rejects missing-value zero-filling (basis="missing" requires value=None)
  ├─ Rejects hallucinated LLM selections/measurements
  └─ Enforces operational resource limits, prerequisites, and reversible rollback plans
        │
        ▼
Experimental Verification on Docker Testbed (validation/docker_runner.py)
  ├─ Baseline metrics → Apply intervention → Post-intervention metrics
  ├─ Multi-trial directional & variance consistency checks
  └─ Guaranteed environment restoration (rollback) & JSONL reproducibility store
        │
        ▼
9-Criterion Deterministic MCDA Ranking & Selection (optimization/optimizer.py)
  ├─ Criteria: latency_improvement, cpu_utilization_improvement, memory_impact,
  │            error_rate_impact, throughput_improvement, resource_consumption,
  │            execution_risk, evidence_strength, rollback_feasibility
  ├─ Deterministic tie-breaking: Evidence Strength → Lower Risk → Lower Cost → Rollback → ID
  └─ Output: Exactly one SELECTED validated solution or NO_VALIDATED_SOLUTION
```

## Model Registry & Legacy Archiving Status

| Component | Module | Active Pipeline Status | Notes |
| :--- | :--- | :--- | :--- |
| **Qwen3-1.7B** | `transformer/qwen_runner.py` | **ACTIVE** | Generates multiple root-cause hypotheses & structured candidate solutions |
| **9-Criterion MCDA** | `optimization/optimizer.py` | **ACTIVE** | Deterministic multi-criteria evaluation, ranking, and tie-breaking |
| **Counterfactual Effect Predictor** | `chronous/counterfactual_effect.py` | **ACTIVE (Mechanistic Only)** | Used only where mechanistic calculations are backed by valid real telemetry; `ZeroResidualEffectModel` fallback preserved |
| **CloudLSTM (v1 & v2)** | `causaltwin/cloudlstm/` | `ARCHIVED_INACTIVE` | Preserved for audit (`pipeline_audit.py`); not used in active recommendation flow |
| **Chronos-2 LoRA** | `chronous/` | `ARCHIVED_INACTIVE` | Preserved for offline research; not used in active recommendation flow |
| **NNR UtilityMLP (v1 & v2)** | `NNR/` | `DISABLED_ARCHIVED_AWAITING_VALIDATED_DATA` | Checkpoint verification gates preserved; replaced by MCDA in active ranking |

## Candidate Lifecycle Status Labels

Every generated candidate solution is tracked using explicit status labels:
- `GENERATED`
- `VALIDATION_FAILED`
- `SAFE_TO_TEST`
- `EXPERIMENT_RUNNING`
- `EXPERIMENT_FAILED`
- `MEASURED`
- `UNVERIFIED`
- `SELECTED`
- `REJECTED`
- `NO_VALIDATED_SOLUTION`

## Running & Testing

### 1. Execute the Phase 9 Evaluation & End-to-End Test Suite

```bash
python3 -m unittest discover -s tests/evaluation -p "test_qwen3_mcda_pipeline.py" -v
```

### 2. Build & Start the Full-Stack Application

```bash
npm run build
npm start
```
