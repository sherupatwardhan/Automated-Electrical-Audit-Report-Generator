from __future__ import annotations

from pathlib import Path
from typing import Any
from .m1_report_data_model import M1ReportData

def run_report_qa(report_data: M1ReportData, word_path: str | Path, xlsx_path: str | Path) -> dict[str, Any]:
    checks = [
        {"check": "report_data_serializable", "status": "PASS" if report_data.to_dict() else "FAIL"},
        {"check": "finding_ids_present", "status": "PASS" if all(f.finding_id for f in report_data.findings) else "FAIL"},
        {"check": "word_report_exists", "status": "PASS" if Path(word_path).exists() and Path(word_path).stat().st_size > 0 else "FAIL"},
        {"check": "summary_workbook_exists", "status": "PASS" if Path(xlsx_path).exists() and Path(xlsx_path).stat().st_size > 0 else "FAIL"},
    ]
    section_ids = [s.section_id for s in report_data.sections]
    required_sections = {"voltage_analysis", "current_analysis", "frequency_analysis", "harmonic_analysis", "engineering_findings"}
    checks.extend([
        {"check": "required_analysis_sections_present", "status": "PASS" if required_sections.issubset(set(section_ids)) else "FAIL"},
        {"check": "finding_ids_unique", "status": "PASS" if len({f.finding_id for f in report_data.findings}) == len(report_data.findings) else "FAIL"},
        {"check": "findings_presented_once", "status": "PASS" if all(not s.observations or s.section_id == "engineering_findings" for s in report_data.sections) else "FAIL"},
        {"check": "graph_references_exist", "status": "PASS" if all(Path(g.path).is_file() and Path(g.path).stat().st_size > 0 for g in report_data.graph_manifest) else "FAIL"},
    ])
    errors = [x["check"] for x in checks if x["status"] == "FAIL"]
    return {
        "module": "m1_report_qa",
        "module_version": "1.1.0",
        "overall_status": "PASS" if not errors else "FAIL",
        "checks_total": len(checks),
        "checks_passed": len(checks) - len(errors),
        "errors": errors,
        "warnings": [],
        "checks": checks,
    }
