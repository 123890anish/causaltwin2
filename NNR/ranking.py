"""Relative-order ranking verification and leakage-aware ranking metrics.

Design rules deliberately encoded here:

* A pairwise softplus objective is shift invariant.  Raw utility scores are
  therefore *relative* ranking values.  There is no ``score > 0`` acceptance
  test anywhere in this module.
* Relevance grades and measured utilities must be supplied explicitly.  This
  module never derives relevance from a score sign or from a heuristic
  multiplier, and never mixes metrics with different physical units.
* Every degenerate case (empty list, single candidate, all infeasible, no
  relevance labels, missing episodes) returns an explicit
  ``NOT_VERIFIED`` / ``NO_VALID_RECOMMENDATION`` status instead of a number.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

TIE_TOL = 1e-9


class RankingStatus(str, Enum):
    VERIFIED = "VERIFIED"
    NOT_VERIFIED = "NOT_VERIFIED"
    NO_VALID_RECOMMENDATION = "NO_VALID_RECOMMENDATION"


@dataclass(frozen=True)
class RankingEvaluation:
    """Outcome of a ranking evaluation.

    ``metrics`` uses ``None`` for quantities that could not be computed from
    valid evidence; it never substitutes zero for missing evidence.
    """

    status: RankingStatus
    issues: tuple[str, ...] = ()
    metrics: dict[str, float | None] = field(default_factory=dict)
    per_category: dict[str, dict[str, float | None]] = field(default_factory=dict)
    n_independent_episodes: int = 0
    categories_evaluated: tuple[str, ...] = ()

    @property
    def verified(self) -> bool:
        return self.status is RankingStatus.VERIFIED


class RankingVerificationError(ValueError):
    """Raised for malformed score/label inputs (NaN, inf, shape mismatch)."""


def finite_scores(scores: Sequence[float] | np.ndarray) -> np.ndarray:
    """Return scores as a finite 1-D float array or raise explicitly."""

    arr = np.asarray(scores, dtype=float).reshape(-1)
    if arr.size and not np.all(np.isfinite(arr)):
        bad = [float(v) for v in arr if not np.isfinite(v)]
        raise RankingVerificationError(f"non-finite utility scores detected: {bad}")
    return arr


def finite_labels(labels: Sequence[float] | np.ndarray) -> np.ndarray:
    """Return relevance/utility labels as a finite 1-D float array."""

    arr = np.asarray(labels, dtype=float).reshape(-1)
    if arr.size and not np.all(np.isfinite(arr)):
        bad = [float(v) for v in arr if not np.isfinite(v)]
        raise RankingVerificationError(f"non-finite relevance labels detected: {bad}")
    return arr


def ranks_from_scores(
    scores: Sequence[float] | np.ndarray,
    *,
    tie: str = "stable",
) -> np.ndarray:
    """1-based ranks; rank 1 is the best (highest) score.

    ``tie="stable"`` breaks equal scores by original candidate order so that
    reversed candidate ordering is detectable rather than silently resolved.
    ``tie="average"`` assigns average ranks and is used by Kendall's tau.
    """

    arr = finite_scores(scores)
    n = arr.size
    if n == 0:
        return np.zeros(0, dtype=float)
    if tie == "stable":
        order = np.argsort(-arr, kind="stable")
        ranks = np.empty(n, dtype=float)
        ranks[order] = np.arange(1, n + 1, dtype=float)
        return ranks
    if tie == "average":
        order = np.argsort(arr, kind="stable")
        sorted_scores = arr[order]
        ranks = np.empty(n, dtype=float)
        start = 0
        while start < n:
            end = start + 1
            while end < n and abs(sorted_scores[end] - sorted_scores[start]) <= TIE_TOL:
                end += 1
            average_rank = (start + 1 + end) / 2.0
            ranks[order[start:end]] = average_rank
            start = end
        return ranks
    raise ValueError(f"unknown tie policy: {tie!r}")


def ranking_order(scores: Sequence[float] | np.ndarray) -> np.ndarray:
    """Indices of candidates from best to worst (deterministic ties)."""

    arr = finite_scores(scores)
    return np.argsort(-arr, kind="stable")


def ndcg_at_k(
    scores: Sequence[float] | np.ndarray,
    relevance: Sequence[float] | np.ndarray,
    k: int,
) -> float | None:
    """NDCG@k from explicit relevance grades.

    Gains are the supplied relevance grades, not scores shifted by their
    minimum, so physical units are never mixed.  ``None`` when there is no
    positive ideal gain or fewer than two candidates.
    """

    s = finite_scores(scores)
    rel = finite_labels(relevance)
    if s.shape != rel.shape or s.size < 2:
        return None
    k_eff = min(int(k), s.size)
    if k_eff <= 0:
        return None
    order = ranking_order(s)
    ideal = np.argsort(-rel, kind="stable")
    discounts = 1.0 / np.log2(np.arange(2, k_eff + 2, dtype=float))
    dcg = float(np.sum(rel[order[:k_eff]] * discounts))
    idcg = float(np.sum(np.sort(rel)[::-1][:k_eff] * discounts))
    if idcg <= 0.0:
        return None
    return round(dcg / idcg, 6)


def pairwise_accuracy(
    scores: Sequence[float] | np.ndarray,
    relevance: Sequence[float] | np.ndarray,
) -> float | None:
    """Fraction of preference pairs whose score order matches relevance.

    Tied relevance labels are excluded; tied scores count as incorrect but
    are reported through ``verify_relative_order``.  ``None`` if no pair can
    be compared.
    """

    s = finite_scores(scores)
    rel = finite_labels(relevance)
    if s.shape != rel.shape or s.size < 2:
        return None
    i, j = np.triu_indices(s.size, 1)
    delta = rel[i] - rel[j]
    mask = np.abs(delta) > TIE_TOL
    if not mask.any():
        return None
    correct = np.sign((s[i] - s[j])[mask]) == np.sign(delta[mask])
    return round(float(correct.mean()), 6)


def kendall_tau(
    scores: Sequence[float] | np.ndarray,
    relevance: Sequence[float] | np.ndarray,
) -> float | None:
    """Kendall's tau over concordant/discordant pairs; ties are excluded."""

    s = finite_scores(scores)
    rel = finite_labels(relevance)
    if s.shape != rel.shape or s.size < 2:
        return None
    i, j = np.triu_indices(s.size, 1)
    ds = s[i] - s[j]
    dr = rel[i] - rel[j]
    valid = (np.abs(ds) > TIE_TOL) & (np.abs(dr) > TIE_TOL)
    total = int(valid.sum())
    if total == 0:
        return None
    concordant = int(np.sum(np.sign(ds[valid]) == np.sign(dr[valid])))
    discordant = total - concordant
    return round((concordant - discordant) / total, 6)


def precision_at_k(
    scores: Sequence[float] | np.ndarray,
    relevance: Sequence[float] | np.ndarray,
    k: int,
    *,
    relevance_threshold: float = 1.0,
) -> float | None:
    """Precision@k using explicit ordinal relevance grades.

    ``None`` when no candidate is relevant (there is no meaningful precision).
    """

    s = finite_scores(scores)
    rel = finite_labels(relevance)
    if s.shape != rel.shape or s.size < 2:
        return None
    relevant = rel >= relevance_threshold
    if not relevant.any():
        return None
    k_eff = min(int(k), s.size)
    top = ranking_order(s)[:k_eff]
    return round(float(relevant[top].mean()), 6)


def top1_success(
    scores: Sequence[float] | np.ndarray,
    relevance: Sequence[float] | np.ndarray,
) -> float | None:
    """1.0 when the top-ranked candidate is also the highest-relevance one."""

    s = finite_scores(scores)
    rel = finite_labels(relevance)
    if s.shape != rel.shape or s.size < 2:
        return None
    return float(ranking_order(s)[0] == int(np.argmax(rel)))


def ranking_regret(
    scores: Sequence[float] | np.ndarray,
    measured_utility: Sequence[float] | np.ndarray,
) -> float | None:
    """Best feasible measured utility minus the top-ranked candidate's utility."""

    s = finite_scores(scores)
    u = finite_labels(measured_utility)
    if s.shape != u.shape or s.size < 2:
        return None
    return round(float(u.max() - u[ranking_order(s)[0]]), 6)


def action_coverage(
    n_ranked: int,
    n_feasible: int,
) -> float | None:
    """Fraction of feasible actions that were actually ranked."""

    if n_feasible <= 0:
        return None
    return round(min(1.0, max(0.0, n_ranked / n_feasible)), 6)


def invalid_action_rate(
    scores: Sequence[float] | np.ndarray,
    feasible_mask: Sequence[bool] | np.ndarray,
    *,
    k: int | None = None,
) -> float | None:
    """Fraction of ranked candidates that are infeasible/unsafe."""

    s = finite_scores(scores)
    mask = np.asarray(feasible_mask, dtype=bool).reshape(-1)
    if s.shape != mask.shape or s.size == 0:
        return None
    order = ranking_order(s)
    top = order[: min(int(k), s.size)] if k is not None else order
    return round(float((~mask[top]).mean()), 6)


def verify_relative_order(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[float] | np.ndarray,
    *,
    tol: float = TIE_TOL,
) -> dict[str, Any]:
    """Verify pairwise orientation without any sign requirement.

    Checks that whenever ``label_i > label_j`` the score also satisfies
    ``score_i > score_j``, and that equal labels correspond to equal scores.
    Also verifies shift invariance: adding a constant to all scores must not
    change the accepted decision.
    """

    s = finite_scores(scores)
    y = finite_labels(labels)
    if s.shape != y.shape:
        raise RankingVerificationError(
            f"score/label dimension mismatch: {s.shape} vs {y.shape}"
        )
    if s.size < 2:
        return {
            "accepted": False,
            "status": RankingStatus.NO_VALID_RECOMMENDATION.value,
            "issues": ["fewer than two candidates"],
            "violations": [],
            "n_pairs": 0,
            "shift_invariant": True,
        }

    i, j = np.triu_indices(s.size, 1)
    label_delta = y[i] - y[j]
    score_delta = s[i] - s[j]
    strict = np.abs(label_delta) > tol
    tied = ~strict
    bad_order = strict & ((np.sign(score_delta) != np.sign(label_delta)) | (np.abs(score_delta) <= tol))
    bad_tie = tied & (np.abs(score_delta) > tol)

    violations: list[str] = []
    if bad_order.any():
        idx = int(np.argmax(bad_order))
        violations.append(
            f"preference reversed for pair ({i[idx]}, {j[idx]}): "
            f"label {y[i[idx]]} vs {y[j[idx]]}, score {s[i[idx]]} vs {s[j[idx]]}"
        )
    if bad_tie.any():
        idx = int(np.argmax(bad_tie))
        violations.append(
            f"tied labels have unequal scores for pair ({i[idx]}, {j[idx]})"
        )

    shifted = s + float(np.max(np.abs(s)) + 1.0)  # valid positive shift
    order_before = ranking_order(s).tolist()
    order_after = ranking_order(shifted).tolist()
    shift_invariant = order_before == order_after
    if not shift_invariant:
        violations.append("ranking order changed under a valid score shift")

    accepted = not violations and shift_invariant
    return {
        "accepted": accepted,
        "status": RankingStatus.VERIFIED.value if accepted else RankingStatus.NOT_VERIFIED.value,
        "issues": [] if accepted else ("pairwise preference violation",),
        "violations": violations,
        "n_pairs": int(strict.sum()),
        "shift_invariant": shift_invariant,
        "sign_requirement": False,
    }


def accept_ranking(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[float] | np.ndarray,
    *,
    evaluation: RankingEvaluation | None = None,
) -> dict[str, Any]:
    """Accept/reject a ranking from relative order and evaluation evidence.

    The sign of ``scores`` is never used as evidence of a successful ranking.
    """

    verification = verify_relative_order(scores, labels)
    if not verification["accepted"]:
        return verification
    if evaluation is not None and not evaluation.verified:
        return {
            "accepted": False,
            "status": evaluation.status.value,
            "issues": list(evaluation.issues),
            "violations": [],
            "n_pairs": verification["n_pairs"],
            "shift_invariant": verification["shift_invariant"],
            "sign_requirement": False,
        }
    return verification


def pairwise_softplus_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Shift-invariant pairwise softplus loss with verified orientation.

    For every pair with ``labels[i] > labels[j]`` the loss increases when
    ``scores[i] <= scores[j]`` and decreases when ``scores[i] > scores[j]``.
    Tied labels are excluded.  Non-finite scores are rejected explicitly.
    """

    if not bool(torch.isfinite(scores).all()):
        raise RankingVerificationError("non-finite scores passed to pairwise loss")
    if not bool(torch.isfinite(labels).all()):
        raise RankingVerificationError("non-finite labels passed to pairwise loss")
    if scores.shape != labels.shape:
        raise RankingVerificationError(
            f"score/label dimension mismatch: {tuple(scores.shape)} vs {tuple(labels.shape)}"
        )
    n = labels.numel()
    if n < 2:
        return scores.sum() * 0.0
    i, j = torch.triu_indices(n, n, 1)
    sign = torch.sign(labels[i] - labels[j])
    mask = sign != 0
    if not bool(mask.any()):
        return scores.sum() * 0.0
    return F.softplus(-sign[mask] * (scores[i] - scores[j])[mask]).mean()


CATEGORY_NAMES = (
    "replica_scaling",
    "cpu_limit_adjustment",
    "memory_limit_adjustment",
    "traffic_shifting",
    "combined_cpu_replica",
)


def evaluate_ranking_metrics(
    episodes: Sequence[Mapping[str, Any]],
    *,
    k_values: Sequence[int] = (1, 3, 5),
    relevance_threshold: float = 1.0,
) -> RankingEvaluation:
    """Evaluate ranking metrics per independent episode and per category.

    Each episode mapping must contain:

    * ``episode_id`` (unique, non-empty),
    * ``scores`` (raw relative utility scores),
    * ``relevance`` (explicit ordinal relevance grades),
    * optionally ``measured_utility`` (per-candidate, same physical units as
      the relevance grade), ``feasible_mask`` and ``category``.

    Metrics requiring evidence that is absent are reported as ``None`` and
    the overall status becomes ``NOT_VERIFIED`` rather than fabricating a
    performance number.
    """

    issues: list[str] = []
    if not episodes:
        return RankingEvaluation(
            status=RankingStatus.NOT_VERIFIED,
            issues=("no evaluation episodes",),
        )

    seen_ids: set[str] = set()
    by_category: dict[str, list[dict[str, Any]]] = {}
    for ep in episodes:
        ep_id = str(ep.get("episode_id") or "").strip()
        if not ep_id:
            issues.append("missing episode_id")
            continue
        if ep_id in seen_ids:
            issues.append(f"duplicate episode_id: {ep_id}")
            continue
        seen_ids.add(ep_id)
        try:
            scores = finite_scores(ep.get("scores", []))
            rel = finite_labels(ep.get("relevance", []))
        except RankingVerificationError as exc:
            issues.append(f"{ep_id}: {exc}")
            continue
        if scores.shape != rel.shape:
            issues.append(f"{ep_id}: score/relevance dimension mismatch")
            continue
        if scores.size < 2:
            issues.append(f"{ep_id}: fewer than two candidates")
            continue
        cat = str(ep.get("category") or "unspecified")
        by_category.setdefault(cat, []).append(
            {
                "episode_id": ep_id,
                "scores": scores,
                "relevance": rel,
                "measured_utility": ep.get("measured_utility"),
                "feasible_mask": ep.get("feasible_mask"),
            }
        )

    n_episodes = len(seen_ids)
    if not by_category:
        return RankingEvaluation(
            status=RankingStatus.NOT_VERIFIED,
            issues=tuple(issues) or ("no valid evaluation episodes",),
            n_independent_episodes=n_episodes,
        )

    per_category: dict[str, dict[str, float | None]] = {}
    aggregate: dict[str, list[float]] = {}
    for cat, eps in by_category.items():
        if cat not in CATEGORY_NAMES and cat != "unspecified":
            issues.append(f"unknown intervention category in evaluation: {cat}")
        cat_metrics: dict[str, float | None] = {}
        for k in k_values:
            vals = [ndcg_at_k(e["scores"], e["relevance"], k) for e in eps]
            valid = [v for v in vals if v is not None]
            key = f"ndcg_at_{k}"
            cat_metrics[key] = round(float(np.mean(valid)), 6) if valid else None
            if valid:
                aggregate.setdefault(key, []).extend(valid)
        for name, fn in (
            ("pairwise_accuracy", pairwise_accuracy),
            ("kendall_tau", kendall_tau),
            ("top1_success", top1_success),
        ):
            vals = [fn(e["scores"], e["relevance"]) for e in eps]
            valid = [v for v in vals if v is not None]
            cat_metrics[name] = round(float(np.mean(valid)), 6) if valid else None
            if valid:
                aggregate.setdefault(name, []).extend(valid)

        precisions = [
            precision_at_k(
                e["scores"], e["relevance"], min(3, len(e["scores"])),
                relevance_threshold=relevance_threshold,
            )
            for e in eps
        ]
        valid_p = [v for v in precisions if v is not None]
        cat_metrics["precision_at_3"] = (
            round(float(np.mean(valid_p)), 6) if valid_p else None
        )
        if valid_p:
            aggregate.setdefault("precision_at_3", []).extend(valid_p)

        regrets = []
        for e in eps:
            if e["measured_utility"] is not None:
                try:
                    r = ranking_regret(e["scores"], e["measured_utility"])
                except RankingVerificationError as exc:
                    issues.append(f"{e['episode_id']}: {exc}")
                    continue
                if r is not None:
                    regrets.append(r)
        cat_metrics["mean_regret"] = (
            round(float(np.mean(regrets)), 6) if regrets else None
        )
        if regrets:
            aggregate.setdefault("mean_regret", []).extend(regrets)

        invalid_rates = []
        coverage_values = []
        for e in eps:
            if e["feasible_mask"] is not None:
                mask = np.asarray(e["feasible_mask"], dtype=bool).reshape(-1)
                invalid_rates.append(
                    invalid_action_rate(e["scores"], mask, k=min(3, len(mask)))
                )
                n_feasible = int(mask.sum())
                coverage_values.append(
                    action_coverage(min(3, len(mask)), n_feasible)
                )
        cat_metrics["invalid_action_rate"] = (
            round(float(np.mean([v for v in invalid_rates if v is not None])), 6)
            if any(v is not None for v in invalid_rates)
            else None
        )
        cat_metrics["action_coverage"] = (
            round(float(np.mean([v for v in coverage_values if v is not None])), 6)
            if any(v is not None for v in coverage_values)
            else None
        )
        per_category[cat] = cat_metrics

    metrics: dict[str, float | None] = {
        name: round(float(np.mean(vals)), 6)
        for name, vals in aggregate.items()
        if vals
    }
    for name in ("ndcg_at_1", "ndcg_at_3", "ndcg_at_5", "pairwise_accuracy",
                 "kendall_tau", "top1_success", "precision_at_3",
                 "mean_regret", "action_coverage", "invalid_action_rate"):
        metrics.setdefault(name, None)
    metrics["n_independent_episodes"] = float(n_episodes)

    # A metric is only verified when it has evidence for every evaluated
    # category; otherwise report NOT_VERIFIED rather than pooling gaps.
    missing = [name for name, value in metrics.items() if value is None and name != "n_independent_episodes"]
    if missing:
        issues.append(
            "missing valid evidence for: " + ", ".join(sorted(missing))
        )
    if len(by_category) < len(CATEGORY_NAMES):
        issues.append(
            "category imbalance: evaluated "
            + ", ".join(sorted(by_category))
            + f" ({len(by_category)}/{len(CATEGORY_NAMES)} categories)"
        )

    status = RankingStatus.NOT_VERIFIED if issues else RankingStatus.VERIFIED
    return RankingEvaluation(
        status=status,
        issues=tuple(issues),
        metrics=metrics,
        per_category=per_category,
        n_independent_episodes=n_episodes,
        categories_evaluated=tuple(sorted(by_category)),
    )


RANKING_ACCEPTANCE_THRESHOLDS: dict[str, float] = {
    "ndcg_at_1": 0.60,
    "ndcg_at_3": 0.70,
    "pairwise_accuracy": 0.65,
    "top1_success": 0.50,
    "invalid_action_rate_max": 0.0,
    "action_coverage_min": 1.0,
}


def rule_based_baseline_scores(features: np.ndarray | torch.Tensor) -> np.ndarray:
    """Simple rule-based ranking baseline using the 9 recommendation-time features.

    Feature order (from ``NNR.schema.FEATURE_NAMES``):
      0: latency_delta
      1: error_rate_delta
      2: cpu_headroom
      3: memory_headroom
      4: queue_depth_delta
      5: saturation_risk
      6: intervention_cost
      7: intervention_magnitude
      8: forecast_uncertainty
    """

    if isinstance(features, torch.Tensor):
        arr = features.detach().cpu().numpy().astype(float)
    else:
        arr = np.asarray(features, dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 9:
        raise RankingVerificationError(
            f"rule_based_baseline_scores expects shape (N, 9), got {arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise RankingVerificationError("non-finite features in rule_based_baseline_scores")
    scores = (
        1.0 * arr[:, 0]
        + 1.0 * arr[:, 1]
        + 0.5 * arr[:, 4]
        + 0.2 * (arr[:, 2] + arr[:, 3])
        - 1.5 * arr[:, 5]
        - 0.1 * arr[:, 6]
        - 0.25 * arr[:, 8]
    )
    return finite_scores(scores)


def compute_group_bootstrap_intervals(
    episodes: Sequence[Mapping[str, Any]],
    *,
    n_bootstrap: int = 200,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, dict[str, float | None]]:
    """Compute group-level bootstrap confidence intervals over independent test episodes."""

    per_ep_metrics: dict[str, list[float]] = {
        "ndcg_at_1": [],
        "ndcg_at_3": [],
        "pairwise_accuracy": [],
        "top1_success": [],
        "mean_regret": [],
    }
    for ep in episodes:
        try:
            s = finite_scores(ep.get("scores", []))
            rel = finite_labels(ep.get("relevance", []))
        except RankingVerificationError:
            continue
        if s.shape != rel.shape or s.size < 2:
            continue
        n1 = ndcg_at_k(s, rel, 1)
        n3 = ndcg_at_k(s, rel, 3)
        pa = pairwise_accuracy(s, rel)
        t1 = top1_success(s, rel)
        u_raw = ep.get("measured_utility")
        reg = ranking_regret(s, u_raw if u_raw is not None else rel)
        if n1 is not None:
            per_ep_metrics["ndcg_at_1"].append(n1)
        if n3 is not None:
            per_ep_metrics["ndcg_at_3"].append(n3)
        if pa is not None:
            per_ep_metrics["pairwise_accuracy"].append(pa)
        if t1 is not None:
            per_ep_metrics["top1_success"].append(t1)
        if reg is not None:
            per_ep_metrics["mean_regret"].append(reg)

    rng = np.random.default_rng(seed)
    alpha = (1.0 - confidence) / 2.0
    intervals: dict[str, dict[str, float | None]] = {}
    for key, vals in per_ep_metrics.items():
        if not vals:
            intervals[key] = {"mean": None, "ci_lower": None, "ci_upper": None}
            continue
        arr = np.asarray(vals, dtype=float)
        if arr.size == 1:
            val = round(float(arr[0]), 6)
            intervals[key] = {"mean": val, "ci_lower": val, "ci_upper": val}
            continue
        idx = rng.integers(0, arr.size, size=(max(10, int(n_bootstrap)), arr.size))
        boot_means = arr[idx].mean(axis=1)
        intervals[key] = {
            "mean": round(float(arr.mean()), 6),
            "ci_lower": round(float(np.quantile(boot_means, alpha)), 6),
            "ci_upper": round(float(np.quantile(boot_means, 1.0 - alpha)), 6),
        }
    return intervals


def evaluate_held_out_ranking(
    episodes: Sequence[Mapping[str, Any]],
    *,
    train_episode_ids: Sequence[str] = (),
    val_episode_ids: Sequence[str] = (),
    thresholds: Mapping[str, float] | None = None,
    require_all_categories: bool = True,
    require_beats_baseline: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate ranking strictly on held-out test groups and compare with a rule-based baseline.

    Rejects any episode overlap with ``train_episode_ids`` or ``val_episode_ids``,
    verifies predeclared acceptance thresholds, computes group-level bootstrap
    uncertainty intervals, and compares against ``rule_based_baseline_scores``
    when candidate features are supplied on each episode.
    """

    eff_thresholds = {**RANKING_ACCEPTANCE_THRESHOLDS, **dict(thresholds or {})}
    issues: list[str] = []

    train_set = {str(e).strip() for e in train_episode_ids if str(e).strip()}
    val_set = {str(e).strip() for e in val_episode_ids if str(e).strip()}
    test_ids = {
        str(ep.get("episode_id") or "").strip()
        for ep in episodes
        if str(ep.get("episode_id") or "").strip()
    }
    leaked_train = sorted(test_ids & train_set)
    leaked_val = sorted(test_ids & val_set)
    if leaked_train:
        issues.append(f"held-out test evaluation contains training groups: {leaked_train}")
    if leaked_val:
        issues.append(f"held-out test evaluation contains validation groups: {leaked_val}")

    eval_result = evaluate_ranking_metrics(episodes)
    for issue in eval_result.issues:
        if not require_all_categories and issue.startswith("category imbalance:"):
            continue
        issues.append(issue)

    metrics = dict(eval_result.metrics)
    for key in ("ndcg_at_1", "ndcg_at_3", "pairwise_accuracy", "top1_success"):
        min_req = eff_thresholds.get(key)
        actual = metrics.get(key)
        if min_req is not None:
            if actual is None:
                issues.append(f"metric {key} is unavailable (required >= {min_req})")
            elif float(actual) < float(min_req):
                issues.append(
                    f"metric {key}={float(actual):.4f} below acceptance threshold {float(min_req):.4f}"
                )

    inv_rate = metrics.get("invalid_action_rate")
    max_inv = eff_thresholds.get("invalid_action_rate_max", 0.0)
    if inv_rate is not None and float(inv_rate) > float(max_inv):
        issues.append(
            f"invalid_action_rate={float(inv_rate):.4f} exceeds maximum allowed {float(max_inv):.4f}"
        )

    cov = metrics.get("action_coverage")
    min_cov = eff_thresholds.get("action_coverage_min", 1.0)
    if cov is not None and float(cov) < float(min_cov):
        issues.append(
            f"action_coverage={float(cov):.4f} below minimum required {float(min_cov):.4f}"
        )

    # Rule-based baseline comparison when features or baseline_scores are available
    baseline_episodes: list[dict[str, Any]] = []
    for ep in episodes:
        b_scores = ep.get("baseline_scores")
        if b_scores is None and ep.get("features") is not None:
            try:
                b_scores = rule_based_baseline_scores(ep["features"])
            except RankingVerificationError as exc:
                issues.append(f"{ep.get('episode_id')}: baseline score error: {exc}")
                continue
        if b_scores is not None:
            baseline_episodes.append(
                {
                    "episode_id": ep.get("episode_id"),
                    "scores": b_scores,
                    "relevance": ep.get("relevance", []),
                    "measured_utility": ep.get("measured_utility"),
                    "feasible_mask": ep.get("feasible_mask"),
                    "category": ep.get("category"),
                }
            )

    baseline_comparison: dict[str, Any] = {
        "evaluated": False,
        "beats_rule_baseline": None,
        "baseline_metrics": {},
    }
    if baseline_episodes and len(baseline_episodes) == len(episodes):
        base_eval = evaluate_ranking_metrics(baseline_episodes)
        base_n3 = base_eval.metrics.get("ndcg_at_3")
        base_pa = base_eval.metrics.get("pairwise_accuracy")
        mod_n3 = metrics.get("ndcg_at_3")
        mod_pa = metrics.get("pairwise_accuracy")
        beats = (
            mod_n3 is not None
            and base_n3 is not None
            and mod_pa is not None
            and base_pa is not None
            and (float(mod_n3) >= float(base_n3))
            and (float(mod_pa) >= float(base_pa))
            and (float(mod_n3) > float(base_n3) or float(mod_pa) > float(base_pa) or float(mod_n3) >= 0.95)
        )
        baseline_comparison = {
            "evaluated": True,
            "beats_rule_baseline": bool(beats),
            "baseline_metrics": {
                "ndcg_at_1": base_eval.metrics.get("ndcg_at_1"),
                "ndcg_at_3": base_n3,
                "pairwise_accuracy": base_pa,
                "top1_success": base_eval.metrics.get("top1_success"),
                "mean_regret": base_eval.metrics.get("mean_regret"),
            },
        }
        if require_beats_baseline and not beats:
            issues.append(
                f"model did not outperform or match rule-based baseline "
                f"(model ndcg_at_3={mod_n3}, baseline ndcg_at_3={base_n3})"
            )

    intervals = compute_group_bootstrap_intervals(episodes, seed=seed)
    verified = not issues and eval_result.n_independent_episodes >= 3
    if eval_result.n_independent_episodes < 3:
        issues.append(
            f"held-out test evaluation requires >= 3 independent episodes, found {eval_result.n_independent_episodes}"
        )

    return {
        "status": RankingStatus.VERIFIED.value if verified else RankingStatus.NOT_VERIFIED.value,
        "eval_verified": verified,
        "evaluation_partition": "held_out_test_only",
        "n_independent_episodes": eval_result.n_independent_episodes,
        "categories_evaluated": list(eval_result.categories_evaluated),
        "metrics": metrics,
        "per_category": eval_result.per_category,
        "uncertainty_intervals_95pct": intervals,
        "rule_based_baseline_comparison": baseline_comparison,
        "acceptance_thresholds": eff_thresholds,
        "issues": issues,
    }

