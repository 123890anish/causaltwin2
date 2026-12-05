# NNR Checkpoint Integrity Report

**Date:** 2026-12-04
**Scope:** Offline verification of every NNR checkpoint-loading path. No checkpoint, weights or metadata were modified.

---

## 1. Loading paths inspected

| Path | Before | After |
|---|---|---|
| `NNR/train.py::load_nnr_checkpoint` | returned a fresh untrained `UtilityMLP` when the checkpoint was absent | delegates to `NNR/checkpoint.py::load_verified_nnr_checkpoint`, which raises `NNRCheckpointError` |
| `NNR/api.py::get_ranker_model` | called the permissive loader; ranking endpoint would use random weights | strict loader; `NNRCheckpointError` returns HTTP 503 with `status="checkpoint_unverified"` and no rankings |
| `data_pipeline/workflow.py::CausalTwinWorkflow.__init__` | permissive loader | strict loader by default; explicit `allow_unverified_ranker_for_tests=True` uses a test-only loader that marks the model `nnr_test_only` |
| `backend/chat/views.py::_run_chat_pipeline` | permissive loader | strict loader; on failure fails closed with `NO_VALID_RECOMMENDATION` and no executed action |
| `tests/evaluation/test_multicloud_generalization.py` | asserted an unverified model "generalizes" | renamed to synthetic unit-test fixture; no performance claim |

## 2. Verification checks (`NNR/checkpoint.py::verify_nnr_checkpoint`)

1. File exists and is a readable non-empty file.
2. `torch.load(..., weights_only=True)` succeeds (safe weight loading).
3. State-dict keys exactly match a freshly constructed `UtilityMLP`; strict `load_state_dict(strict=True)` succeeds.
4. Every tensor shape matches the architecture; no NaN/inf weights.
5. `architecture_version == "utility_mlp_v2"`.
6. `feature_schema.version == "nnr_features_v1"`, names/order equal `FEATURE_NAMES`, `n_in == 9`.
7. `intervention_enum_version == "nnr_intervention_enum_v2"`.
8. `dataset_provenance` present, `training_eligible is True`, not `exploratory_pilot`, sources and data hash present.
9. `split_manifest_path` present; manifest `passed is True`, has splits, `n_independent_groups >= 3`, hash consistent with provenance.
10. SHA-256 of the checkpoint file equals `checkpoint_hash_sha256` in metadata.
11. Evaluation report present and internally consistent (status `VERIFIED`, finite required metrics, matching hash, >= 3 independent episodes, no unresolved issues).
12. A manually assigned `eval_verified`/`validation_passed` flag is **ignored**; `eval_verified` is computed solely from the checks above.

## 3. Existing checkpoint status (unchanged)

```
path:    models/causaltwin_nnr_v1/utility_mlp.pt
sha256:  bbbffe57cf0d6dd46c6d80b0dfb75749243f3fa0644632bde82bf6c18bcba808
verified: False
status:   checkpoint_unverified
```

Issues reported:

* architecture version mismatch: `None != 'utility_mlp_v2'`
* missing `feature_schema` in metadata
* intervention enum version mismatch: `None`
* missing dataset provenance
* missing `split_manifest_path`
* missing checkpoint hash in metadata
* missing `evaluation_report_path`

`models/causaltwin_nnr_v1/metadata.json` contains only `metrics` and was deliberately **not** updated. The checkpoint is therefore unusable for production ranking under the new gate; this is fail-closed by design.

## 4. Tests

`tests/nnr/test_nnr_safety_regression.py` checkpoint block (9 tests) all pass against a synthetic fully verified fixture in `tmp_path`:

* verified fixture accepted and loaded with strict state-dict matching;
* missing checkpoint raises `NNRCheckpointError` (no random fallback);
* corrupt checkpoint rejected (`checkpoint_corrupt`);
* wrong architecture state dict rejected;
* wrong feature schema and missing provenance rejected;
* invalid checkpoint hash rejected;
* unverified evaluation report rejected;
* manual `eval_verified=True` cannot override failed checks.

## 5. Remaining dependency

A verified checkpoint requires a new, explicitly created metadata/report/split-manifest bundle backed by training-eligible evidence. Creating or modifying that bundle is **not** authorized in this task, so the production load path remains blocked.
