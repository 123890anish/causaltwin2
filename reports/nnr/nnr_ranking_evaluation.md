# NNR Ranking Evaluation

**Date:** 2026-12-04
**Scope:** Relative-order ranking verification and offline metric implementation. No model was trained and no synthetic ranking is reported as actual NNR performance.

---

## 1. Corrected pairwise objective and acceptance rule

`NNR/ranking.py::pairwise_softplus_loss` minimizes `softplus(-sign(label_i - label_j) * (score_i - score_j))` for pairs with distinct labels; tied labels are excluded. It rejects NaN/inf scores and mismatched dimensions. It is shift invariant: adding a constant to all scores yields the same loss and the same order.

`verify_relative_order` / `accept_ranking` accept a ranking only when:

* every pair with `label_i > label_j` has `score_i > score_j`;
* tied labels have equal scores (within `1e-9`);
* the ranking order is unchanged under a valid positive shift;
* scores and labels are finite and have matching dimensions.

There is **no** `utility_score > 0` test anywhere in NNR ranking. Raw scores are documented as relative values. Any ranking whose evaluation evidence is missing returns `NOT_VERIFIED`; no feasible action returns `NO_VALID_RECOMMENDATION`.

## 2. Metrics implemented

`NNR/ranking.py`:

| Metric | Function | Notes |
|---|---|---|
| NDCG@1 / @3 / @5 | `ndcg_at_k` | gains are explicit relevance grades, not min-shifted utilities |
| Pairwise ranking accuracy | `pairwise_accuracy` | tied relevance excluded; tied scores count as incorrect |
| Kendall's tau | `kendall_tau` | average ranks; ties excluded from the concordance count |
| Precision@K | `precision_at_k` | `None` when no candidate is relevant |
| Top-1 success | `top1_success` | exact argmax comparison |
| Ranking regret | `ranking_regret` | best measured utility minus top-ranked candidate utility |
| Action coverage | `action_coverage` | ranked feasible / total feasible |
| Invalid-action rate | `invalid_action_rate` | fraction of top-K that are infeasible |

`evaluate_ranking_metrics` aggregates per independent episode and per category (`replica_scaling`, `cpu_limit_adjustment`, `memory_limit_adjustment`, `traffic_shifting`, `combined_cpu_replica`). Metrics absent for any category are reported as `None` and the overall status becomes `NOT_VERIFIED` rather than being pooled across physical units. Confidence intervals are **not** claimed: there are fewer than three independent episodes of any single intervention category, so significance would be unsupported.

## 3. Verification cases

| Case | Expected / observed |
|---|---|
| all-positive scores | accepted; relative order correct |
| all-negative scores | accepted; relative order correct |
| mixed signs | accepted; relative order correct |
| shifted scores | accepted; order unchanged |
| equal scores with tied labels | accepted; average ranks `[1.5, 1.5]` |
| NaN / inf | `RankingVerificationError`, ranking rejected |
| very large scores (`1e12`) | accepted; relative order correct |
| reversed candidate ordering | rejected as preference reversal |
| dimension mismatch | `RankingVerificationError` |
| empty list / single candidate / no relevance | `NOT_VERIFIED` / `NO_VALID_RECOMMENDATION` |
| all candidates infeasible | `NO_VALID_RECOMMENDATION` |

## 4. Per-category evaluation and baseline

The evaluator accepts a `category` field per episode and compares categories separately. A rule-based baseline remains available (`chronous/evaluate.py::rank_interventions_for_decision_layer`), now with infeasible actions removed as a hard filter rather than a score penalty. Identical candidate action sets are required for a comparison; no mixed-unit pooling is performed. With current data, category coverage is 0/5 intervention categories, so no NNR-vs-baseline performance claim is made.

## 5. Test results

`tests/nnr/test_nnr_safety_regression.py` ranking block: 17 tests (relative order, shift, ties, NaN/inf, large scores, dimension mismatch, loss orientation, NDCG/precision/accuracy/regret/coverage, degenerate episodes). All pass. `NNR/test_nnr.py::test_pairwise_training_and_constraints` and `tests/intervention_prediction/test_prediction_layer.py::test_nnr_handles_equal_labels_and_negative_utility` also pass with the explicit test-only training helper.

## 6. Remaining dependencies

Validated relevance grades and measured per-candidate utilities from matched-pair outcomes are required to convert `NOT_VERIFIED` into `VERIFIED`. Until then, the only legitimate use of NNR ranking is offline inference-path and unit-test verification.
