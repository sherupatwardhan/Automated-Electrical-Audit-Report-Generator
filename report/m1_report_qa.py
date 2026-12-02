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
    errors = [x["check"] for x in checks if x["status"] == "FAIL"]
    return {
        "module": "m1_report_qa",
        "module_version": "1.0.0",
        "overall_status": "PASS" if not errors else "FAIL",
        "checks_total": len(checks),
        "checks_passed": len(checks) - len(errors),
        "errors": errors,
        "warnings": [],
        "checks": checks,
    }
