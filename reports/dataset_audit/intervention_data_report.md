# CausalTwin AI — Intervention-Data Verification Report (`Step 1`)

*Checked strictly for measured `before -> action -> after` remediation records. Fault labels and passive replica observations are NOT counted as interventions.*

## 1. Intervention Evidence Checklist Across Datasets

| Dataset | Action Name | Target Service | Prev / New Config | Action Timestamp | Before / After Telemetry | Measured $\Delta$ Latency / CPU / Mem / Error | Classification |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **RCAEval** (`data/RCAEval/`) | No (`0/735`) | Fault service only | No | `inject_time.txt` (fault only) | Fault injection only, no remediation | No remediation outcomes | **Contains fault observations only** |
| **Alibaba CSV** (`dataset-replica-mcr-mt.csv`) | No | `microservice_id` | Passive `replicas` (`1..59`) | No action event | No before/after action split | No action outcome labels | **Contains configuration observations only** |
| **OpenRCA (local)** (`OpenRCA/`) | No | N/A | N/A | N/A | N/A | N/A | **Does not contain sufficient intervention evidence** |
| **OpenRCA 2.0** (`anon-ops/ops-lite`) | *Pending download* (fault benchmark) | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | **Does not contain sufficient intervention evidence** |
| **Lemma-RCA** (`20240215.zip`) | No | Pod/Service | No | No | No | No | **Contains fault observations only** |
| **Google Online Boutique** (`microservices-demo`) | None yet (capable when deployed) | `12` services | Deployable | Can be recorded | Can be recorded | Can be recorded | **Does not contain sufficient intervention evidence** (until deployed as testbed) |

## 2. Conclusion
**None** of the currently available datasets contain measured remediation intervention outcomes (`before -> remediation_action -> after_recovery`).  
- **RCAEval** and **Lemma-RCA** are **fault-injection RCA datasets**.
- **Alibaba CSV** contains **passive configuration observations** (`replicas`, `ms_time`, `call_rate`) without explicit scaling trigger timestamps or success/failure labels.
- **Google Online Boutique** (deployed locally via Docker/Kubernetes with load generator + fault/remediation logging) is the recommended source for collecting **genuine measured intervention-outcome episodes** (Stage 10).
