# Stage 8 — Checkpoint Verification

- **LoRA Checkpoint:** `C:/Users/DELL/Desktop/projects/CausalTwin/models/causaltwin_chronos2_lora_stage7b/bs2_steps500_seed42`
- **Adapter SHA-256:** `d2d6ecb7d400b18792b85a0b08c35ac4bd5a428aadebe275270bc8e53e5cdff6`
- **Tensors:** `96` total, `84` non-zero, `lora_B` non-zero: `36`
- **Explicit Loader:** `PeftModel.from_pretrained` with `torch.float32` (`hasattr(peft_config)=True`, zero silent fallback).
- **Holdout Disclosure:** `test_timeseries.parquet` was previously evaluated in **Stage 6** baseline evaluation; it is not first-time untouched/sealed data.
