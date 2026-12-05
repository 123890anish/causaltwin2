# NNR Failure-Mode Test Report

**Date:** 2026-12-04
**Scope:** Offline regression tests using synthetic data only.

---

## 1. Test commands and counts

```text
python -m pytest -q
288 passed, 0 failed, 0 skipped in 393.43s

python -m pytest NNR/test_nnr.py tests/nnr/test_nnr_safety_regression.py \
  tests/intervention_prediction/test_prediction_layer.py \
  tests/evaluation/test_stage10_validation.py \
  tests/evaluation/test_stage9c_followup_corrections.py \
  tests/evaluation/test_stage9c_intervention_pipeline.py \
  tests/evaluation/test_stage9_intervention_dataset.py -q
132 passed, 0 failed, 0 skipped in 36.59s

python -m pytest tests/nnr/test_nnr_safety_regression.py -q
44 passed, 0 failed, 0 skipped in 5.86s
```

Baseline before changes: 88 passed for the NNR + Stage 9/10 subset.

## 2. Failure cases covered

### Enum and labels
| Failure | Handling | Test |
|---|---|---|
| Legacy alias `scale_replicas`, `traffic_shift` | explicit documented mapping | `test_legacy_aliases_normalize_only_explicitly` |
| Legacy alias with `allow_legacy=False` | `InterventionValidationError` | same |
| Unknown / misspelled name | `InterventionValidationError` | `test_unknown_and_misspelled_intervention_rejected` |
| Alias collision / redefinition | `InterventionValidationError` | `test_alias_map_collision_is_rejected` |
| Missing action id | `InterventionValidationError` | `test_missing_action_id_rejected` |
| Combined treated as individual | label unavailable + issue | `test_combined_effect_separation_and_observational_rejection` |
| Missing intervention label / incomplete pair | `n_available == 0` | `test_incomplete_matched_pair_produces_no_label` |
| Mismatched pair IDs | label unavailable | `test_mismatched_pair_ids_rejected` |
| Missing control outcome / invalid telemetry / sampling gap | label unavailable | `test_invalid_telemetry_and_sampling_interval_rejected` |
| Observational data as causal evidence | label unavailable | `test_combined_effect_separation_and_observational_rejection` |
| Missing training-only normalization stats | label unavailable | `test_utility_label_unavailable_without_norm_stats` |
| Exploratory pilot evidence | label unavailable | `test_utility_label_unavailable_for_exploratory_evidence` |

### Ranking
| Failure | Handling | Test |
|---|---|---|
| All-negative / all-positive / mixed scores | accepted by relative order | `test_all_positive_all_negative_and_mixed_scores_rank_by_relative_order` |
| Valid score shift | order and acceptance preserved | `test_valid_shift_preserves_ranking_acceptance` |
| Reversed candidate order | rejected | `test_reversed_candidate_ordering_is_detected` |
| Equal scores / ties | stable order, average ranks | `test_ties_handled_consistently` |
| NaN / inf | `RankingVerificationError` | `test_nan_and_infinite_scores_rejected` |
| Very large scores | accepted | `test_very_large_scores_keep_relative_order` |
| Dimension mismatch | `RankingVerificationError` | `test_incompatible_dimensions_rejected` |
| Wrong pairwise loss direction | loss rewards preferred action | `test_pairwise_loss_rewards_preferred_action_and_is_shift_invariant` |
| NDCG / accuracy / regret | numeric verification | `test_ndcg_precision_pairwise_accuracy_and_regret` |
| Empty / single candidate / no relevance | `NOT_VERIFIED` | `test_degenerate_episodes_return_not_verified` |

### Checkpoint
Missing, corrupt, wrong architecture, wrong feature schema, missing provenance, invalid hash, unverified evaluation report, manual flag override, no random-weight fallback — all covered by the nine checkpoint tests listed in `nnr_checkpoint_integrity_report.md`.

### Data integrity
| Failure | Handling | Test |
|---|---|---|
| Episode leakage across splits | explicit violation | `test_episode_leakage_detection` |
| Missing / duplicate episode IDs | manifest issue / rejection | `test_missing_and_duplicate_episode_ids_rejected` |
| Insufficient independent episodes | `NNR_INSUFFICIENT_INDEPENDENT_EPISODES`, `DataLeakageError` | `test_insufficient_independent_episodes_rejected` |
| Test data used for normalization | training-only fit | `test_training_only_normalization` |
| Ineligible exploratory dataset | `NNR_TRAINING_BLOCKED_INSUFFICIENT_INTERVENTION_EVIDENCE` | `test_training_eligibility_blocks_exploratory_pilots` |
| Unauthorized training | `NNRTrainingBlocked` | same |

### Recommendation safety
| Failure | Handling | Test |
|---|---|---|
| Empty candidate list | `NO_VALID_RECOMMENDATION` | `test_empty_candidate_list_returns_no_valid_recommendation` |
| All candidates infeasible | rejected with reasons | `test_all_candidates_infeasible` |
| Unknown action | rejected, never scored | `test_unknown_action_never_scored` |
| Invalid resource configuration | rejected | `test_invalid_resource_configuration_rejected` |
| Missing required telemetry | rejected | `test_missing_required_telemetry_rejected` |
| Automatic execution attempt | `SafetyError` | `test_human_approval_required_and_no_auto_execution` |

## 3. Notes

* Synthetic models fitted by `train_ranker_for_tests` are throwaway fixtures. No production checkpoint was written and no existing weight was touched.
* `tests/evaluation/test_multicloud_generalization.py` was updated from a performance claim on an unverified checkpoint to an inference-path fixture check; no threshold is asserted for synthetic rankings.
* No tests were skipped. Tests requiring Docker/live interventions were not executed.
