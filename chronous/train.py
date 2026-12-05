"""Chronos-2 zero-shot baseline, LoRA fine-tuning, and versioned model saving."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from chronous.schemas import ACTIONS, CTX_LEN, FREQ, PRED_LEN, QUANTILES, SCHEMA_VERSION, TARGETS


def load_chronos2_pipeline(
    model_name_or_path: str = "amazon/chronos-2",
    *,
    device_map: str | None = None,
) -> Any:
    """Load Chronos2Pipeline on CUDA (bfloat16) if available, else CPU (float32)."""
    import torch
    from chronos import Chronos2Pipeline

    has_cuda = torch.cuda.is_available()
    chosen_device = device_map or ("cuda" if has_cuda else "cpu")
    dtype = torch.bfloat16 if has_cuda and chosen_device != "cpu" else torch.float32

    return Chronos2Pipeline.from_pretrained(
        model_name_or_path,
        device_map=chosen_device,
        torch_dtype=dtype,
    )


def strip_covariates(inputs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return target-only inputs for no-covariate zero-shot baseline comparison."""
    return [{"target": item["target"]} for item in inputs]


def finetune_chronos2_lora(
    pipe: Any,
    train_inputs: Sequence[dict[str, Any]],
    *,
    validation_inputs: Sequence[dict[str, Any]] | None = None,
    prediction_length: int = PRED_LEN,
    context_length: int = CTX_LEN,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    learning_rate: float = 1e-5,
    num_steps: int = 2000,
    batch_size: int = 64,
    output_dir: str | Path = "./ckpt/chronos2_lora",
) -> Any:
    """Fine-tune Chronos-2 with LoRA on counterfactual episodes."""
    return pipe.fit(
        inputs=list(train_inputs),
        prediction_length=prediction_length,
        validation_inputs=list(validation_inputs) if validation_inputs is not None else None,
        finetune_mode="lora",
        lora_config={
            "r": lora_r,
            "lora_alpha": lora_alpha,
            "lora_dropout": lora_dropout,
        },
        context_length=context_length,
        learning_rate=learning_rate,
        num_steps=num_steps,
        batch_size=batch_size,
        output_dir=str(output_dir),
    )


def save_versioned_model(
    pipe: Any,
    output_dir: str | Path,
    *,
    metrics: dict[str, Any],
    data_hash: str,
    targets: Sequence[str] = TARGETS,
    actions: Sequence[str] = ACTIONS,
    pred_len: int = PRED_LEN,
    ctx_len: int = CTX_LEN,
    freq: str = FREQ,
    quantiles: Sequence[float] = QUANTILES,
    dataset_purpose: str | None = None,
    provenance_hashes: dict[str, Any] | None = None,
    extra_metadata: dict[str, Any] | None = None,
    allow_overwrite: bool = False,
) -> Path:
    """Save fine-tuned Chronos-2 weights alongside schema version, provenance hashes, and metrics."""
    out = Path(output_dir)
    if not allow_overwrite and (out / "model_metadata.json").exists():
        raise FileExistsError(f"Refusing to overwrite existing Chronos-2 checkpoint at {out}")
    out.mkdir(parents=True, exist_ok=True)
    pipe.save_pretrained(str(out))

    metadata: dict[str, Any] = {
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "schema_version": SCHEMA_VERSION,
        "dataset_purpose": dataset_purpose,
        "data_hash": data_hash,
        "provenance_hashes": provenance_hashes or {},
        "targets": list(targets),
        "actions": list(actions),
        "pred_len": pred_len,
        "ctx_len": ctx_len,
        "freq": freq,
        "quantiles": list(quantiles),
        "metrics": metrics,
        "eval_verified": False,
    }
    if extra_metadata:
        metadata.update(extra_metadata)
    (out / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return out
