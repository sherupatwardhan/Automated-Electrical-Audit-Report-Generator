from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

MODULE_VERSION = "1.1.0"


@dataclass
class FindingQAResult:
    module: str
    module_version: str
    checked_finding_count: int
    passed_finding_count: int
    failed_finding_count: int
    overall_status: str
    errors: List[str]
    warnings: List[str]
    checks: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _load(path: Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _metric_map(phase: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {m.get("name"): m for m in phase.get("metrics", []) if isinstance(m, dict) and m.get("name")}


def run_finding_engine_qa(
    *,
    finding_file: Path,
    pq_analysis_file: Path,
    harmonic_analysis_file: Optional[Path] = None,
    output_path: Optional[Path] = None,
) -> FindingQAResult:
    findings = _load(finding_file).get("findings", [])
    pq = _load(pq_analysis_file)
    harmonic = _load(harmonic_analysis_file) if harmonic_analysis_file is not None else None
    phases = pq.get("phases", [])
    total = next((p for p in phases if str(p.get("phase")).lower() == "total"), None)
    total_metrics = _metric_map(total) if total else {}

    errors: List[str] = []
    warnings: List[str] = []
    checks: List[Dict[str, Any]] = []

    by_id = {f.get("finding_id"): f for f in findings}

    required_ids = ["PQ-DATA-001", "PQ-REACTIVE-001", "PQ-REL-001", "PQ-PF-001"]
    if total and len([p for p in phases if str(p.get("phase")).upper() in {"L1", "L2", "L3"}]) >= 2:
        required_ids.append("PQ-PHASE-001")

    for fid in required_ids:
        if fid not in by_id:
            errors.append(f"Missing expected finding: {fid}")
            checks.append({"finding_id": fid, "status": "FAIL", "reason": "missing"})
        else:
            checks.append({"finding_id": fid, "status": "PASS", "reason": "present"})

    if "PQ-DATA-001" in by_id and total:
        f = by_id["PQ-DATA-001"]
        rec = total.get("reconciliation", {})
        expected = [
            f"Mean absolute reconciliation error = {rec.get('mean_absolute_error_kVA', 'not available'):.6f} kVA.",
            f"Maximum absolute reconciliation error = {rec.get('max_absolute_error_kVA', 'not available'):.6f} kVA.",
        ]
        ok = all(x in f.get("evidence", []) for x in expected)
        checks.append({"finding_id": "PQ-DATA-001", "check": "reconciliation evidence", "status": "PASS" if ok else "FAIL"})
        if not ok:
            errors.append("PQ-DATA-001 reconciliation evidence does not match source analysis.")

    if "PQ-REACTIVE-001" in by_id and total:
        f = by_id["PQ-REACTIVE-001"]
        mean = total_metrics.get("Reactive-power share |Q|/S mean", {}).get("value")
        maximum = total_metrics.get("Reactive-power share |Q|/S maximum", {}).get("value")
        expected1 = f"Mean calculated |Q|/S = {mean:.2f} % over {total.get('sample_count', 'unknown')} coincident samples."
        expected2 = f"Maximum calculated |Q|/S = {maximum:.2f} %."
        ok = expected1 in f.get("evidence", []) and expected2 in f.get("evidence", [])
        checks.append({"finding_id": "PQ-REACTIVE-001", "check": "reactive-share evidence", "status": "PASS" if ok else "FAIL"})
        if not ok:
            errors.append("PQ-REACTIVE-001 reactive-share evidence does not match source analysis.")

    if "PQ-REL-001" in by_id and total:
        f = by_id["PQ-REL-001"]
        value = total_metrics.get("kW vs kVA", {}).get("value")
        expected = f"Pearson correlation between kW and kVA = {value:.4f}."
        ok = expected in f.get("evidence", [])
        checks.append({"finding_id": "PQ-REL-001", "check": "kW-kVA evidence", "status": "PASS" if ok else "FAIL"})
        if not ok:
            errors.append("PQ-REL-001 kW-kVA evidence does not match source analysis.")

    if "PQ-PF-001" in by_id and total:
        f = by_id["PQ-PF-001"]
        value = total_metrics.get("PF vs DPF", {}).get("value")
        expected = f"Pearson correlation between PF and DPF = {value:.4f}."
        ok = expected in f.get("evidence", [])
        checks.append({"finding_id": "PQ-PF-001", "check": "PF-DPF evidence", "status": "PASS" if ok else "FAIL"})
        if not ok:
            errors.append("PQ-PF-001 PF-DPF evidence does not match source analysis.")


    # ------------------------------------------------------------
    # Harmonic finding traceability checks.
    # Harmonic QA independently validates harmonic_analysis.json against
    # the source workbook; this QA verifies that the finding engine did not
    # alter or invent the harmonic evidence it consumed.
    # ------------------------------------------------------------
    if harmonic is not None:
        harmonic_findings = [
            f for f in findings
            if str(f.get("finding_id", "")).startswith("HARM-")
        ]

        required_harmonic_ids = []
        for t in harmonic.get("thd", []):
            if t.get("representation") == "percent" and str(t.get("family", "")).lower() in {"voltage", "current"}:
                label = "THDv" if str(t.get("family")).lower() == "voltage" else "THDi"
                connection_slug = str(t.get("connection") or "unspecified").upper().replace(" ", "_").replace("-", "_")
                required_harmonic_ids.append(f"HARM-{label}-{str(t.get('phase') or 'unspecified').upper()}-{connection_slug}")

        for d in harmonic.get("dominant_harmonics", []):
            if int(d.get("rank", 999)) != 1:
                continue
            family = str(d.get("family", "")).lower()
            if family in {"voltage", "current"}:
                connection_slug = str(d.get("connection") or "unspecified").upper().replace(" ", "_").replace("-", "_")
                required_harmonic_ids.append(f"HARM-DOM-{family.upper()}-{str(d.get('phase') or 'unspecified').upper()}-{connection_slug}")

        for c in harmonic.get("load_correlations", []):
            if c.get("relationship") == "THDi_vs_current_RMS":
                required_harmonic_ids.append(f"HARM-CORR-THDI-I-{str(c.get('phase') or 'unspecified').upper()}")

        for family in ("voltage", "current"):
            if any(str(p.get("family", "")).lower() == family for p in harmonic.get("phase_comparisons", [])):
                required_harmonic_ids.append(f"HARM-PHASE-{family.upper()}")

        for fid in sorted(set(required_harmonic_ids)):
            ok = fid in by_id
            checks.append({"finding_id": fid, "check": "harmonic finding present", "status": "PASS" if ok else "FAIL"})
            if not ok:
                errors.append(f"Missing expected harmonic finding: {fid}")

        # Exact evidence checks for THD findings.
        thd_by_id = {f.get("finding_id"): f for f in harmonic_findings}
        for t in harmonic.get("thd", []):
            if t.get("representation") != "percent" or str(t.get("family", "")).lower() not in {"voltage", "current"}:
                continue
            label = "THDv" if str(t.get("family")).lower() == "voltage" else "THDi"
            connection_slug = str(t.get("connection") or "unspecified").upper().replace(" ", "_").replace("-", "_")
            fid = f"HARM-{label}-{str(t.get('phase') or 'unspecified').upper()}-{connection_slug}"
            f = thd_by_id.get(fid)
            if not f:
                continue
            expected = [
                f"Calculated {label} minimum = {float(t.get('minimum_percent')):.3f} %.",
                f"Calculated {label} maximum = {float(t.get('maximum_percent')):.3f} %.",
                f"Calculated {label} average = {float(t.get('average_percent')):.3f} %.",
                f"Calculated {label} median = {float(t.get('median_percent')):.3f} %.",
            ]
            ok = all(x in f.get("evidence", []) for x in expected)
            checks.append({"finding_id": fid, "check": "THD evidence traceability", "status": "PASS" if ok else "FAIL"})
            if not ok:
                errors.append(f"{fid} THD evidence does not match harmonic analysis output.")

        # Exact traceability for promoted dominant-harmonic findings.
        for d in harmonic.get("dominant_harmonics", []):
            if int(d.get("rank", 999)) != 1 or str(d.get("family", "")).lower() not in {"voltage", "current"}:
                continue
            family = str(d.get("family")).lower()
            connection_slug = str(d.get("connection") or "unspecified").upper().replace(" ", "_").replace("-", "_")
            fid = f"HARM-DOM-{family.upper()}-{str(d.get('phase') or 'unspecified').upper()}-{connection_slug}"
            f = by_id.get(fid)
            if not f:
                continue
            expected = [
                f"Harmonic order = H{d.get('harmonic_order')}.",
                f"Mean absolute magnitude = {float(d.get('mean_absolute_magnitude')):.3f} {d.get('unit') or ''}".strip() + ".",
                f"Maximum magnitude = {float(d.get('maximum_magnitude')):.3f} {d.get('unit') or ''}".strip() + ".",
            ]
            ok = all(x in f.get("evidence", []) for x in expected)
            checks.append({"finding_id": fid, "check": "dominant harmonic evidence traceability", "status": "PASS" if ok else "FAIL"})
            if not ok:
                errors.append(f"{fid} dominant harmonic evidence does not match harmonic analysis output.")

    # Guardrail checks: findings must not claim external compliance or financial
    # values unless the engine explicitly received such information. Current M1
    # finding engine receives none, so these phrases are prohibited.
    prohibited_terms = ["compliant", "non-compliant", "penalty", "savings", "₹", "$", "tariff rate"]
    for finding in findings:
        combined = json.dumps(finding, ensure_ascii=False).lower()
        for term in prohibited_terms:
            if term.lower() in combined:
                errors.append(f"Unsupported external claim term '{term}' found in {finding.get('finding_id')}.")

    passed = len([c for c in checks if c.get("status") == "PASS"])
    failed = len([c for c in checks if c.get("status") == "FAIL"])
    overall = "PASS" if not errors else "FAIL"

    result = FindingQAResult(
        module="engineering_finding_engine_qa",
        module_version=MODULE_VERSION,
        checked_finding_count=len(findings),
        passed_finding_count=passed,
        failed_finding_count=failed,
        overall_status=overall,
        errors=errors,
        warnings=warnings,
        checks=checks,
    )

    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with Path(output_path).open("w", encoding="utf-8") as handle:
            json.dump(result.to_dict(), handle, indent=2, ensure_ascii=False)

    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="QA for engineering findings.")
    parser.add_argument("--findings", required=True)
    parser.add_argument("--pq", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    result = run_finding_engine_qa(
        finding_file=Path(args.findings),
        pq_analysis_file=Path(args.pq),
        output_path=Path(args.output),
    )
    print(f"Finding QA: {result.overall_status}")
    print(f"Errors: {len(result.errors)}")
