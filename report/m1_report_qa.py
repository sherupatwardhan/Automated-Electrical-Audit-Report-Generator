from __future__ import annotations

from pathlib import Path
from typing import Any

from .m1_report_data_model import M1ReportData


def run_report_qa(
    report_data: M1ReportData,
    word_path: str | Path,
    xlsx_path: str | Path,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    checks.append({
        "check": "report_data_serializable",
        "status": "PASS" if report_data.to_dict() else "FAIL",
    })

    checks.append({
        "check": "finding_ids_present",
        "status": "PASS" if all(f.finding_id for f in report_data.findings) else "FAIL",
    })

    section_finding_ids = [
        f.finding_id
        for section in report_data.sections
        for f in section.observations
    ]
    expected_finding_ids = [f.finding_id for f in report_data.findings]
    checks.append({
        "check": "findings_not_duplicated_in_report_sections",
        "status": "PASS"
        if sorted(section_finding_ids) == sorted(expected_finding_ids)
        else "FAIL",
    })

    graph_paths_ok = all(
        g.status != "GENERATED"
        or (Path(g.path).exists() and Path(g.path).stat().st_size > 0)
        for g in report_data.graph_manifest
    )
    checks.append({
        "check": "graph_references_valid",
        "status": "PASS" if graph_paths_ok else "FAIL",
    })

    measurement = report_data.measurement_details
    checks.append({
        "check": "measurement_metadata_reconciled",
        "status": "PASS"
        if measurement.measurement_start
        and measurement.measurement_end
        and measurement.sampling_interval_seconds is not None
        else "FAIL",
    })

    section_titles = [s.title for s in report_data.sections if s.available]
    checks.append({
        "check": "core_analysis_qa_integrated",
        "status": "PASS"
        if all(
            q.status not in {"UNKNOWN", "NOT AVAILABLE"}
            for q in report_data.qa_status
            if q.name in {
                "voltage_analysis_qa",
                "current_analysis_qa",
                "frequency_analysis_qa",
                "power_analysis_qa",
                "pf_analysis_qa",
                "pq_relationship_analysis_qa",
                "harmonic_analysis_qa",
                "finding_engine_qa",
            }
        )
        else "FAIL",
    })

    checks.append({
        "check": "core_m1_sections_present",
        "status": "PASS"
        if all(
            title in section_titles
            for title in (
                "1.1 Voltage",
                "1.2 Current",
                "1.3 Frequency",
                "1.4 Power",
                "1.5 Power Factor",
                "3. Harmonic Analysis",
                "4. Engineering Findings",
            )
        )
        else "FAIL",
    })

    checks.append({
        "check": "word_report_exists",
        "status": "PASS"
        if Path(word_path).exists() and Path(word_path).stat().st_size > 0
        else "FAIL",
    })

    checks.append({
        "check": "summary_workbook_exists",
        "status": "PASS"
        if Path(xlsx_path).exists() and Path(xlsx_path).stat().st_size > 0
        else "FAIL",
    })

    errors = [x["check"] for x in checks if x["status"] == "FAIL"]

    return {
        "module": "m1_report_qa",
        "module_version": "2.0.0",
        "overall_status": "PASS" if not errors else "FAIL",
        "checks_total": len(checks),
        "checks_passed": len(checks) - len(errors),
        "errors": errors,
        "warnings": [],
        "checks": checks,
    }
