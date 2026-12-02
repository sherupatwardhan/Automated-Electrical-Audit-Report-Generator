from __future__ import annotations

from typing import Iterable
from .m1_report_data_model import FindingRecord, RecommendationAction

def build_recommendations(findings: Iterable[FindingRecord]) -> list[RecommendationAction]:
    result = []
    for finding in findings:
        if not finding.recommendation:
            continue
        priority = "Routine review" if finding.severity.lower() == "informational" else "Review / verify"
        result.append(RecommendationAction(
            recommendation_id=f"REC-{finding.finding_id}",
            finding_id=finding.finding_id,
            recommendation=finding.recommendation,
            priority=priority,
            basis=f"Linked directly to finding {finding.finding_id}; no unsupported cost, compliance or urgency claim has been added.",
        ))
    return result
