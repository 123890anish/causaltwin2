"""End-to-end Chronos-2 training & evaluation CLI for CausalTwin."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from chronous.dataset import (
    audit_dataset_quality_and_actions,
    audit_group_split,
    clean_and_resample,
    compute_dataset_hash,
    compute_provenance_hashes,
    compute_training_normalization_stats,
    load_cloud_computing_dataset,
    load_rcaeval_dataset,
    persist_split_manifest,
    split_by_episode,
    validate_action_boundary_change,
    validate_chronos_dataset_provenance,
)
from chronous.evaluate import (
    action_sensitivity_check,
    evaluate_pipeline,
    evaluate_pipeline_normalized,
    run_chronos_ablation_experiments,
)
from chronous.schemas import (
    ACTIONS,
    CTX_LEN,
    PRED_LEN,
    QUANTILES,
    TARGETS,
    DatasetPurpose,
    ModelingTask,
    compute_window_durations,
)
from chronous.train import (
    finetune_chronos2_lora,
    load_chronos2_pipeline,
    save_versioned_model,
    strip_covariates,
)
from chronous.windows import build_chronos_inputs, validate_window_configuration


def run_training_pipeline(
    *,
    data_dir: str = "data/Cloud_Computing_Original",
    output_dir: str = "models/causaltwin_chronos2_lora_v2",
    dataset_purpose: str | None = None,
    for_intervention_learning: bool = False,
    num_steps: int = 300,
    batch_size: int = 16,
    max_archives: int | None = 5,
    freq: str = "60s",
    ctx_len: int = CTX_LEN,
    pred_len: int = PRED_LEN,
    min_len: int = 64,
    seed: int = 42,
) -> dict[str, object]:
    """Run provenance -> clean -> quality audit -> group split -> train-only stats -> A/B/C ablation -> versioned save."""
    inferred_purpose = dataset_purpose or (
        DatasetPurpose.FAULT_TELEMETRY.value
        if "rcaeval" in str(data_dir).lower()
        else DatasetPurpose.OBSERVATIONAL.value
    )
    modeling_task = (
        ModelingTask.INTERVENTION_EFFECT_PREDICTION.value
        if for_intervention_learning
        else ModelingTask.OBSERVATIONAL_FORECASTING.value
    )
    prov_ok, prov_reason, _ = validate_chronos_dataset_provenance(
        data_dir,
        dataset_kind=inferred_purpose,
        for_training=True,
        for_intervention_learning=for_intervention_learning,
    )
    if not prov_ok:
        raise ValueError(f"Dataset rejected for training: {prov_reason}")

    if "rcaeval" in str(data_dir).lower():
        raw_df = load_rcaeval_dataset(data_dir, max_incidents=max_archives or 30)
    else:
        raw_df = load_cloud_computing_dataset(data_dir, max_archives=max_archives)
    if raw_df.empty:
        raise RuntimeError(f"No metric records loaded from {data_dir}.")

    effective_min_len = max(int(min_len), int(ctx_len) + int(pred_len))
    clean_df = clean_and_resample(raw_df, freq=freq, min_len=effective_min_len)
    if clean_df.empty:
        raise RuntimeError(
            f"No series met required length >= ctx_len + pred_len ({effective_min_len}) after cleaning and resampling."
        )

    window_validation = validate_window_configuration(
        clean_df, ctx_len=ctx_len, pred_len=pred_len, freq=freq
    )
    if not window_validation["passed"]:
        raise ValueError(f"Window configuration invalid: {window_validation['issues']}")

    quality_audit = audit_dataset_quality_and_actions(clean_df)
    boundary_check = validate_action_boundary_change(clean_df)
    if for_intervention_learning and (
        not boundary_check["passed"] or not quality_audit["eligible_for_intervention_training"]
    ):
        raise ValueError(
            f"Cannot train intervention-effect model without real measured action variation: {boundary_check['reason']}"
        )

    data_hash = compute_dataset_hash(clean_df)
    group_col = "scenario_family" if "scenario_family" in clean_df.columns else "episode_id"
    train_df, val_df, test_df, _ = split_by_episode(clean_df, seed=seed, group_col=group_col)
    split_audit = audit_group_split(train_df, val_df, test_df, group_col=group_col)
    if not split_audit["passed"]:
        raise ValueError(f"Group split audit failed: {split_audit['issues']}")

    train_stats = compute_training_normalization_stats(train_df, targets=TARGETS)

    train_in = build_chronos_inputs(
        train_df,
        ctx_len=ctx_len,
        pred_len=pred_len,
        freq=freq,
        windows_per_series=20,
        seed=seed,
        require_real_action_changes=for_intervention_learning,
        modeling_task=modeling_task,
    )
    val_in = build_chronos_inputs(
        val_df,
        ctx_len=ctx_len,
        pred_len=pred_len,
        freq=freq,
        windows_per_series=5,
        seed=seed,
        modeling_task=modeling_task,
    )
    test_in, test_truths = build_chronos_inputs(
        test_df,
        ctx_len=ctx_len,
        pred_len=pred_len,
        freq=freq,
        windows_per_series=5,
        seed=seed,
        include_truths=True,
        modeling_task=modeling_task,
    )

    split_manifest_path = persist_split_manifest(
        Path(output_dir) / "split_manifest.json",
        audit=split_audit,
        dataset_hash=data_hash,
        seed=seed,
        window_counts_per_split={"train": len(train_in), "val": len(val_in), "test": len(test_in)},
    )

    pipe = load_chronos2_pipeline("amazon/chronos-2")
    zs_no_cov = evaluate_pipeline(pipe, strip_covariates(test_in), test_truths, prediction_length=pred_len)
    zs_with_cov = evaluate_pipeline(pipe, test_in, test_truths, prediction_length=pred_len)

    ft_pipe = finetune_chronos2_lora(
        pipe,
        train_in,
        validation_inputs=val_in,
        prediction_length=pred_len,
        num_steps=num_steps,
        batch_size=batch_size,
        output_dir=str(Path(output_dir) / "ckpt"),
    )
    lora_eval = evaluate_pipeline(ft_pipe, test_in, test_truths, prediction_length=pred_len)
    norm_eval = evaluate_pipeline_normalized(
        ft_pipe, test_in, test_truths, train_stats, prediction_length=pred_len
    )
    ablation = run_chronos_ablation_experiments(
        pretrained_pipe=pipe,
        lora_pipe=ft_pipe,
        items=test_in,
        truths=test_truths,
        train_stats=train_stats,
        prediction_length=pred_len,
        quantiles=QUANTILES,
        targets=TARGETS,
    )

    sensitivity = None
    if test_in:
        sensitivity = action_sensitivity_check(
            ft_pipe,
            test_in[0],
            {
                "no_action": {"replicas": 2.0, "cpu_limit": 1.0},
                "scale_up": {"replicas": 4.0, "cpu_limit": 2.0},
            },
            prediction_length=pred_len,
        )

    training_cfg = {
        "data_dir": data_dir,
        "dataset_purpose": inferred_purpose,
        "modeling_task": modeling_task,
        "for_intervention_learning": for_intervention_learning,
        "num_steps": num_steps,
        "batch_size": batch_size,
        "max_archives": max_archives,
        "freq": freq,
        "ctx_len": ctx_len,
        "pred_len": pred_len,
        "min_len": effective_min_len,
        "seed": seed,
        "targets": list(TARGETS),
        "actions": list(ACTIONS),
    }
    source_files = sorted(Path(data_dir).rglob("*.parquet")) + sorted(Path(data_dir).glob("*.zip"))
    provenance_hashes = compute_provenance_hashes(
        cleaned_df=clean_df,
        source_files=source_files[:100],
        split_manifest=split_manifest_path,
        training_config=training_cfg,
    )

    target_stds = {t: float(train_stats[t]["std"]) for t in TARGETS if t in train_stats}
    beats_persistence = bool(
        ablation.get("experiment_c_lora_finetuned", {}).get("beats_naive_persistence", False)
    )
    forecast_verified = bool(
        split_audit["passed"]
        and window_validation["passed"]
        and int(clean_df["episode_id"].nunique()) >= 10
        and beats_persistence
    )
    metrics = {
        "episode_count": int(clean_df["episode_id"].nunique()),
        "row_count": int(len(clean_df)),
        "target_stds": target_stds,
        "dataset_purpose": inferred_purpose,
        "modeling_task": modeling_task,
        "freq": freq,
        "window_durations": compute_window_durations(ctx_len=ctx_len, pred_len=pred_len, freq=freq),
        "window_configuration": window_validation,
        "dataset_quality_audit": quality_audit,
        "action_boundary_check": boundary_check,
        "training_only_normalization_verified": True,
        "train_normalization_stats": train_stats,
        "zero_shot_no_covariates": zs_no_cov,
        "zero_shot_with_covariates": zs_with_cov,
        "lora_with_covariates": lora_eval,
        "per_metric_normalized_eval": norm_eval,
        "ablation_experiments": ablation,
        "action_sensitivity_passed": sensitivity["sensitive_to_actions"] if sensitivity else None,
        "max_action_diff": sensitivity["max_mean_forecast_diff"] if sensitivity else None,
        "forecast_verified": forecast_verified,
        "intervention_verified": False,
    }
    saved_out = save_versioned_model(
        ft_pipe,
        output_dir,
        metrics=metrics,
        data_hash=data_hash,
        targets=TARGETS,
        actions=ACTIONS,
        pred_len=pred_len,
        ctx_len=ctx_len,
        freq=freq,
        quantiles=QUANTILES,
        dataset_purpose=inferred_purpose,
        modeling_task=modeling_task,
        forecast_verified=forecast_verified,
        intervention_verified=False,
        provenance_hashes=provenance_hashes,
        extra_metadata={
            "dataset_provenance_verified": True,
            "training_eligible": bool(boundary_check["passed"] or not for_intervention_learning),
            "group_split_audit_passed": bool(split_audit["passed"]),
            "split_manifest_path": str(split_manifest_path.as_posix()),
            "dataset_quality_audit": quality_audit,
            "window_configuration": window_validation,
        },
    )
    # Record checkpoint hash now that weights are written
    final_prov = compute_provenance_hashes(
        cleaned_df=clean_df,
        source_files=source_files[:100],
        split_manifest=split_manifest_path,
        training_config=training_cfg,
        checkpoint_path=saved_out,
    )
    meta_file = saved_out / "model_metadata.json"
    meta_payload = json.loads(meta_file.read_text(encoding="utf-8"))
    meta_payload["provenance_hashes"] = final_prov
    meta_file.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate Chronos-2 LoRA for CausalTwin")
    parser.add_argument("--data-dir", default="data/Cloud_Computing_Original")
    parser.add_argument("--output-dir", default="models/causaltwin_chronos2_lora_v2")
    parser.add_argument("--dataset-purpose", default=None)
    parser.add_argument("--for-intervention-learning", action="store_true")
    parser.add_argument("--num-steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-archives", type=int, default=5)
    parser.add_argument("--freq", default="60s")
    parser.add_argument("--ctx-len", type=int, default=CTX_LEN)
    parser.add_argument("--pred-len", type=int, default=PRED_LEN)
    parser.add_argument("--min-len", type=int, default=64)
    args = parser.parse_args()

    result = run_training_pipeline(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        dataset_purpose=args.dataset_purpose,
        for_intervention_learning=args.for_intervention_learning,
        num_steps=args.num_steps,
        batch_size=args.batch_size,
        max_archives=args.max_archives,
        freq=args.freq,
        ctx_len=args.ctx_len,
        pred_len=args.pred_len,
        min_len=args.min_len,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
