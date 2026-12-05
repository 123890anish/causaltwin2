# CausalTwin AI — LSTM/RNN Training & Model Performance Report

**Date:** 2026-12-04  
**Mode:** Read-only audit  
**Final Conclusion:** **NOT VERIFIED — INSUFFICIENT TRAINING OR EVALUATION EVIDENCE**

---

## 1. Training vs. Validation Learning Curves — **NOT VERIFIED**

- No LSTM/RNN training run, epoch log, gradient statistics, or validation-loss history exists in `C:\Users\DELL\Desktop\projects\CausalTwin`.
- Initial training loss, final training loss, best validation loss, best epoch, and updated parameter counts cannot be measured.

## 2. Held-Out Model Comparison — **NOT VERIFIED**

- Required comparison across:
  1. Fine-tuned LSTM/RNN — **NOT VERIFIED** (no checkpoint exists)
  2. Pretrained LSTM/RNN (`DataSynthis_ML_JobTask`) — **FAIL** (incompatible `10`-feature TSLA stock-price model with scalar `(batch, 1)` output; cannot consume multi-metric cloud telemetry)
  3. Pretrained Chronos-2 / Fine-tuned Chronos-2 / Naive Persistence — cannot be compared against a non-existent fine-tuned LSTM/RNN on identical held-out windows.

## 3. Hardware & Resource Telemetry — **PASS (Observed Idle)**

- `nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free --format=csv,noheader`:  
  `Quadro T1000, 4096 MiB, 0 MiB, 3937 MiB`.

**FINAL CONCLUSION: NOT VERIFIED — INSUFFICIENT TRAINING OR EVALUATION EVIDENCE**
