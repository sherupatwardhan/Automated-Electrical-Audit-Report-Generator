from __future__ import annotations

import json
from pathlib import Path
from openpyxl import Workbook
from openpyxl.styles import Font
from .m1_report_data_model import M1ReportData

def _excel_safe_value(value):
    """Convert report metadata values into values accepted by openpyxl."""
    if value is None:
        return ""
    if isinstance(value, (list, tuple, set)):
        return "\\n".join(_excel_safe_value(item) for item in value)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, default=str)
    return value


def generate_summary_workbook(report_data: M1ReportData, output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb = Workbook()
    ws = wb.active
    ws.title = "Report Summary"
    rows = [
        ["M1 Power Quality Report Summary", ""],
        ["Source file", report_data.report_details.source_file],
        ["Measurement start", report_data.measurement_details.measurement_start or "Not available"],
        ["Measurement end", report_data.measurement_details.measurement_end or "Not available"],
        ["Duration", report_data.measurement_details.duration_display or "Not available"],
        ["Sampling interval (s)", report_data.measurement_details.sampling_interval_seconds or "Not available"],
        ["Electrical configuration", report_data.measurement_details.electrical_configuration or "Not available"],
        ["Finding count", len(report_data.findings)],
        ["Report status", report_data.overall_status],
    ]
    for row in rows:
        ws.append(row)
    ws["A1"].font = Font(bold=True, size=14)

    wf = wb.create_sheet("Findings")
    wf.append(["Finding ID","Category","Severity","Status","Parameter","Scope","Observation","Confidence","Impact","Recommendation","Verification","Limitation"])
    for f in report_data.findings:
        wf.append([f.finding_id,f.category,f.severity,f.status,f.parameter,f.scope,f.observation,f.confidence,f.impact,f.recommendation,f.verification,f.limitation])
    for c in wf[1]:
        c.font = Font(bold=True)

    wq = wb.create_sheet("QA")
    wq.append(["Module","Status","Checks","Passed","Warnings","Errors"])
    for q in report_data.qa_status:
        wq.append([q.name,q.status,q.checks,q.passed,len(q.warnings),len(q.errors)])
    for c in wq[1]:
        c.font = Font(bold=True)

    wt = wb.create_sheet("Traceability")
    wt.append(["Artifact","Path / Reference"])
    for k,v in report_data.traceability.items():
        wt.append([k, _excel_safe_value(v)])
    for c in wt[1]:
        c.font = Font(bold=True)

    for sheet in wb.worksheets:
        sheet.freeze_panes = "A2"
        for column in sheet.columns:
            width = min(max(len(str(cell.value or "")) for cell in column) + 2, 60)
            sheet.column_dimensions[column[0].column_letter].width = width
    wb.save(path)
    return path
