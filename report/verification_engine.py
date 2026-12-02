from __future__ import annotations

from typing import Iterable
from .m1_report_data_model import FindingRecord, VerificationAction

def build_verification_actions(findings: Iterable[FindingRecord]) -> list[VerificationAction]:
    result = []
    for finding in findings:
        if not finding.verification:
            continue
        result.append(VerificationAction(
            verification_id=f"VER-{finding.finding_id}",
            finding_id=finding.finding_id,
            verification=finding.verification,
            trigger="Perform when the related recommendation is investigated, or during the next comparable measurement campaign.",
            evidence_required=list(finding.evidence),
        ))
    return result
