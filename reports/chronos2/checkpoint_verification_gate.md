# Chronos-2 Checkpoint Verification Gate

**Checkpoint:** `models/causaltwin_chronos2_lora_v1/model_metadata.json`  
**`eval_verified`:** `False`  
**Status:** `forecast_evaluation_unverified`

## Gate Issues (Fail-Closed)

- missing verified dataset provenance
- group_split_audit_passed is not True
- training_only_normalization_verified is not True
- missing per_metric_normalized_eval with naive_persistence comparison
- missing interventional_tests evidence
- missing valid train/validation/test episode separation
- inverse scaling not verified
- missing baseline comparison

## Hardcoded Bypass Removal

- Removed `inverse_scaling_verified=True` hardcoded bypass in `chronous/evaluate.py:verify_chronos_model_artifact()`.
- Gate now fails closed unless group split audit, training-only normalization, per-metric normalized eval vs. naive persistence, interventional Tests A/B/C, and dataset provenance/eligibility all pass.

