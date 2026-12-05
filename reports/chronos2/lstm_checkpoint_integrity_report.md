# CausalTwin AI — LSTM/RNN Checkpoint Integrity Report

**Date:** 2026-12-04  
**Mode:** Read-only audit  
**Final Conclusion:** **NOT VERIFIED — INSUFFICIENT TRAINING OR EVALUATION EVIDENCE**

---

## 1. Fine-Tuned LSTM/RNN Checkpoint Inventory — **FAIL (Missing)**

Scanning `C:\Users\DELL\Desktop\projects\CausalTwin` for `*.pt`, `*.pth`, `*.bin`, and `*.ckpt` (excluding `.venv`) found only:
- `models/causaltwin_chronos2_lora_pilot/` (Chronos-2 LoRA)
- `models/causaltwin_chronos2_lora_stage7b/` (Chronos-2 LoRA)
- `models/causaltwin_chronos2_lora_v1/` (Chronos-2 LoRA)
- `models/causaltwin_nnr_v1/utility_mlp.pt` (NNR `UtilityMLP`)

No fine-tuned LSTM/RNN checkpoint, model config, feature schema, preprocessing scaler, dataset provenance manifest, split manifest, or SHA-256 record exists in the repository.

## 2. Staged Pretrained Stock Checkpoint (`DataSynthis_ML_JobTask`) — **PASS (Integrity) / FAIL (Domain)**

- Safe `weights_only=True` loading and SHA-256 verification passed in [pretrained_lstm_checkpoint_audit.md](file:///C:/Users/DELL/Desktop/projects/CausalTwin/reports/chronos2/pretrained_lstm_checkpoint_audit.md), but the checkpoint is an unadapted Tesla (`TSLA`) stock-price model (`CHECKPOINT NOT SUITABLE`).

**FINAL CONCLUSION: NOT VERIFIED — INSUFFICIENT TRAINING OR EVALUATION EVIDENCE**
