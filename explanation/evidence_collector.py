"""Per-section evidence assessment and sufficiency gate."""

from __future__ import annotations

from typing import Any

from explanation.schemas import EvidenceBundle, EvidenceStatus


def assess(bundle: EvidenceBundle) -> dict[str, Any]:
    """Assess per-section status and list explicit gaps without filling them."""
    gaps: list[str] = []
    s: dict[str, EvidenceStatus] = {}

    c = bundle.causal
    if c is None:
        s["causal"] = EvidenceStatus.MISSING
        gaps.append("No causal driver evidence.")
    elif not c.causal_path or c.p_value is None:
        s["causal"] = EvidenceStatus.PARTIAL
        if not c.causal_path:
            gaps.append("No dependency path from the graph.")
        if c.p_value is None:
            gaps.append("No p-value for the causal link.")
    else:
        s["causal"] = EvidenceStatus.AVAILABLE

    i = bundle.intervention
    if i is None or i.estimated_effect is None:
        s["intervention"] = EvidenceStatus.MISSING
        gaps.append("No DoWhy effect estimate for the selected action.")
    elif i.confidence_interval is None or not i.refutations:
        s["intervention"] = EvidenceStatus.PARTIAL
        if i.confidence_interval is None:
            gaps.append("No confidence interval on the effect.")
        if not i.refutations:
            gaps.append("No refutation tests were run.")
    else:
        s["intervention"] = EvidenceStatus.AVAILABLE

    f = bundle.forecast
    if f is None or not f.baseline or not f.intervention:
        s["forecast"] = EvidenceStatus.MISSING
        gaps.append("No baseline/intervention forecast.")
    elif not f.eval_verified:
        s["forecast"] = EvidenceStatus.PARTIAL
        gaps.append("Forecast model evaluation is not verified.")
    else:
        s["forecast"] = EvidenceStatus.AVAILABLE

    o = bundle.optimization
    if o is None:
        s["optimization"] = EvidenceStatus.MISSING
        gaps.append("No optimizer output.")
    elif bundle.audit.get("ranker_eval_verified") is False:
        s["optimization"] = EvidenceStatus.PARTIAL
        gaps.append("Ranker model evaluation is not verified.")
    else:
        s["optimization"] = EvidenceStatus.AVAILABLE

    return {"sections": s, "gaps": gaps}


def overall_status(sections: dict[str, EvidenceStatus]) -> str:
    """Determine overall explanation status: evidence_available | partial_evidence | insufficient_evidence."""
    vals = set(sections.values())
    if sections["optimization"] == EvidenceStatus.MISSING:
        return "insufficient_evidence"
    if vals == {EvidenceStatus.AVAILABLE}:
        return "evidence_available"
    if EvidenceStatus.MISSING in (sections["forecast"], sections["intervention"]):
        return "insufficient_evidence"
    return "partial_evidence"
