# CausalTwin AI — Dataset Inventory (`Step 1`)

*Read-only audit performed on 2026-12-03. No training, preprocessing, or checkpoint modifications were performed.*

## 1. Local & Hugging Face Dataset Inventory

| Dataset | Local Path | Local Files & Size | Hugging Face Source / Bucket | Integration Status in CausalTwin |
| :--- | :--- | :--- | :--- | :--- |
| **Dataset A — RCAEval** (`RE1`, `RE2`, `RE3`) | `C:\Users\DELL\Desktop\projects\CausalTwin\data\RCAEval\` | `735` incident dirs (`metrics.parquet`: 735, `inject_time.txt`: 735, `logs.parquet`: 359, `traces.parquet`: 240); `995,164` metric rows | `anish0809/RCAEval-bucket` (`2,080` files, `3,442.30 MB`) | **Partially integrated** (`backend/causal_engine/rcaeval.py`, `chronous/dataset.py`) |
| **Dataset B — OpenRCA (Local Repo)** | `...\scratch\hf_stage\OpenRCA\` | `62` files (`2.14 MB`) — `microsoft/OpenRCA` 1.0 GitHub repo code (`rca/`, `main/`, `dataset/`, `docs/`) | `anish0809/Cloud_Computing_Preprocessed-bucket/OpenRCA` | **Not integrated** (code repo only; no telemetry parquet) |
| **Dataset B — OpenRCA 2.0 (`anon-ops/ops-lite`)** | *Not downloaded locally* | `0` local files | `https://huggingface.co/datasets/anon-ops/ops-lite` (`6,374` remote files, accessible) | **Not integrated** (requires download) |
| **Dataset C — Alibaba Cloud Replica Traces** | `C:\Users\DELL\Downloads\dataset-replica-mcr-mt.csv` | `1` CSV (`44,903` rows × `7` cols, `8.18 MB`) | Zenodo `https://zenodo.org/records/14245634` (not in `anish0809/CloudComputing-bucket`) | **Stored only; not integrated** |
| **Cloud Computing / Lemma-RCA** | `C:\Users\DELL\Desktop\projects\CausalTwin\data\Cloud_Computing_Original\` | `20240215.zip` (`641.1 MB`), `README.md` | `anish0809/CloudComputing-bucket` (`20240215.zip`, `README.md`) | **Partially loaded** (`chronous/dataset.py` parses first 30 `/Metrics/pod/*.gz` files) |
| **Dataset D — Google Online Boutique** | `...\scratch\hf_stage\microservices-demo\` | `364` files (`12.75 MB`), `12` services in `src/`, `13` K8s manifests | `anish0809/Cloud_Computing_Preprocessed-bucket/microservices-demo` | **Source code / testbed only** (`0` collected telemetry files) |

## 2. Existing Project Loaders & Scripts Inspected
- `backend/causal_engine/rcaeval.py`: `discover_rcaeval_incidents`, `load_incident_window`, `evaluate_single_incident`, `train_and_evaluate`.
- `chronous/dataset.py`: `clean_and_resample`, `split_by_episode`, `load_cloud_computing_dataset`, `load_rcaeval_dataset`.
- `chronous/windows.py`: `build_chronos_inputs`.
- `chronous/train.py`, `chronous/evaluate.py`, `chronous/pipeline.py`: Chronos-2 LoRA training/eval pipeline (`models/causaltwin_chronos2_lora_v1/`).
- `validation/docker_runner.py`: Dry-run `DockerFaultSpec` and `KubernetesStagingSpec`.
