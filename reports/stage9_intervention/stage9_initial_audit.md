# CausalTwin AI — Stage 9 Initial Audit (`stage9_initial_audit.md`)

*Performed read-only before any Stage 9 execution. Stage 8 checkpoints, reports, and original datasets remain untouched.*

## 1. Existing Reusable Components
- **Validation Layer (`validation/`):**
  - `validation/docker_runner.py`: `DockerFaultSpec`, `run_docker_fault_experiment(..., execute_live=False)`, `KubernetesStagingSpec`, `run_k8s_staging_experiment(..., execute_live=False)`. Currently dry-run by default; requires `docker` CLI on PATH for live execution.
  - `validation/experiments.py`: `evaluate_controlled_experiment` for post-action evaluation.
  - `validation/feedback.py`: `apply_validation_feedback` for closed-loop feedback persistence.
- **Telemetry & Pipeline (`data_pipeline/`):**
  - `data_pipeline/telemetry_connector.py`: `fetch_prometheus_range`, `load_broker_telemetry`, `resolve_chat_telemetry`.
  - `data_pipeline/workflow.py`: `CausalTwinWorkflow` (5-layer orchestration + two-track diagnostic router).
  - `data_pipeline/k8s_diagnostics.py`: `K8sDiagnosticSnapshot`, `diagnose_k8s_control_plane`, `DeploymentIntervention`.
- **Causal & Decision Layers (`Causal analysis layer/`, `NNR/`, `optimization/`):**
  - Tigramite (`PCMCI+`), NetworkX (`build_causal_graphs`), DoWhy (`run_dowhy_workflow`).
  - `NNR/train.py`: `realized_utility`, `train_ranker`, `evaluate_ranking` (currently trained only on synthetic multi-scenario groups in `models/causaltwin_nnr_v1/utility_mlp.pt`).
  - `optimization/constraints.py` & `optimization/optimizer.py`: Fail-closed operational limits, cooldowns, and `no_beneficial_action` guard.
- **Stage 8 Forecasting Baseline (`reports/stage8_final_holdout/`):**
  - Confirmed Chronos-2 (`bs2_steps500_seed42` for `cpu`/`mem`; pretrained `amazon/chronos-2` for `latency_p50`/`latency_p90`) was evaluated only on **observational** RCAEval fault telemetry with **0** remediation action-outcome records.

## 2. Missing Components for Stage 9
1. **Live Docker Engine / Container Runtime:** `docker` is not installed on this Windows host (see `docker_environment_report.md`).
2. **Docker Compose Testbed:** Online Boutique (`microservices-demo`) ships Kubernetes/Skaffold/Helm manifests (`kubernetes-manifests/`, `helm-chart/`) with **no `docker-compose.yml`**. Running all 12 services on a 4 GB VRAM / local Windows host via Kubernetes is heavy; a lightweight reproducible multi-container `docker-compose.yml` (e.g., `api-gateway -> order-service -> postgres-db / redis` + Prometheus/cAdvisor) is recommended once Docker is installed.
3. **Experiment Orchestrator & Schema (`data/interventions/stage9/`):** Dedicated runner for paired randomized treatment/control trials, health checks, rollback/reset, and separated raw telemetry vs derived outcome tables.

## 3. Risks & Dependencies
- **Blocker:** Cannot execute live Docker fault/intervention experiments without Docker Desktop / Docker Engine.
- **Safety:** No automatic production remediation; all actions must remain allowlisted, human-approved, and isolated to the local testbed.
- **Hardware:** NVIDIA Quadro T1000 (4 GB VRAM) — keep experiment orchestration CPU-based.
