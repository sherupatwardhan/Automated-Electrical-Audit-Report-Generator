from __future__ import annotations

from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.shared import Inches, Pt
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

from .m1_report_data_model import M1ReportData, ReportSection, FindingRecord, GraphReference

MODULE_NAME = "word_report_generator"
MODULE_VERSION = "1.2.0"

def _shade(cell, fill="D9EAF7"):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)

def _cell(cell, value: Any, bold=False):
    cell.text = ""
    p = cell.paragraphs[0]
    r = p.add_run("" if value is None else str(value))
    r.bold = bold
    r.font.size = Pt(8.5)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER

def _table(doc, headers, rows):
    if not rows:
        return
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(headers):
        _cell(t.cell(0, i), h, True)
        _shade(t.cell(0, i))
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            _cell(cells[i], v)
    doc.add_paragraph()

def _finding(doc, f: FindingRecord):
    doc.add_heading(f"{f.finding_id} — {f.category}", level=3)
    _table(doc, ["Field", "Engineering record"], [
        ["Severity", f.severity], ["Status", f.status], ["Parameter", f.parameter],
        ["Scope", f.scope], ["Confidence", f.confidence], ["Observation", f.observation],
        ["Engineering interpretation", f.engineering_interpretation],
        ["Possible cause / contribution", f.possible_cause_or_contribution],
        ["Impact", f.impact], ["Recommendation", f.recommendation],
        ["Verification", f.verification], ["Limitation", f.limitation],
    ])
    if f.evidence:
        doc.add_paragraph().add_run("Evidence").bold = True
        for x in f.evidence:
            doc.add_paragraph(x, style="List Bullet")
    if f.correlation:
        doc.add_paragraph().add_run("Correlation").bold = True
        for x in f.correlation:
            doc.add_paragraph(x, style="List Bullet")

def _graph(doc, g: GraphReference):
    p = Path(g.path)
    if g.status == "GENERATED" and p.exists() and p.stat().st_size:
        q = doc.add_paragraph()
        q.alignment = WD_ALIGN_PARAGRAPH.CENTER
        q.add_run(g.title).bold = True
        doc.add_picture(str(p), width=Inches(6.4))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    else:
        doc.add_paragraph(f"Graph not included: {g.title}")

def _section(doc, s: ReportSection):
    if not s.available:
        return
    doc.add_heading(s.title, level=1)
    if s.summary:
        doc.add_paragraph(s.summary)
    for t in s.tables:
        _table(doc, t.columns, t.rows)
        for note in t.notes:
            doc.add_paragraph(note, style="Intense Quote")
    for g in s.graphs:
        _graph(doc, g)
    for f in s.observations:
        _finding(doc, f)

def generate_word_report(report_data: M1ReportData, output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = sec.bottom_margin = Inches(0.6)
    sec.left_margin = sec.right_margin = Inches(0.65)

    doc.styles["Normal"].font.name = "Aptos"
    doc.styles["Normal"].font.size = Pt(10)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(report_data.report_details.report_title)
    r.bold = True
    r.font.size = Pt(22)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run(report_data.report_details.report_type).italic = True

    d = report_data.report_details
    _table(doc, ["Report detail", "Value"], [
        ["Source file", d.source_file], ["Site", d.site_name or "Not supplied"],
        ["Meter", d.meter_name or "Not supplied"], ["Customer", d.customer_name or "Not supplied"],
        ["Prepared for", d.prepared_for or "Not supplied"], ["Prepared by", d.prepared_by or "Not supplied"],
        ["Generated", d.generated_at or "Not supplied"],
    ])

    m = report_data.measurement_details
    doc.add_heading("Measurement Details", level=1)
    _table(doc, ["Item", "Value"], [
        ["Measurement start", m.measurement_start or "Not available"],
        ["Measurement end", m.measurement_end or "Not available"],
        ["Duration", m.duration_display or "Not available"],
        ["Sampling interval (s)", m.sampling_interval_seconds if m.sampling_interval_seconds is not None else "Not available"],
        ["Electrical configuration", m.electrical_configuration or "Not available"],
        ["Instrument model", m.instrument_model or "Not available"],
        ["Instrument serial", m.instrument_serial or "Not available"],
        ["Firmware", m.firmware or "Not available"],
        ["Hardware", m.hardware or "Not available"],
        ["Probe information", m.probe_information or "Not available"],
        ["Source sheets", ", ".join(m.source_sheets) if m.source_sheets else "Not available"],
    ])

    doc.add_heading("Executive Summary", level=1)
    for x in report_data.executive_summary:
        doc.add_paragraph(x, style="List Bullet")

    for s in report_data.sections:
        _section(doc, s)

    if report_data.recommendations:
        doc.add_heading("6. Recommendations", level=1)
        _table(doc, ["ID", "Finding", "Priority", "Recommendation", "Basis"], [
            [r.recommendation_id, r.finding_id, r.priority, r.recommendation, r.basis]
            for r in report_data.recommendations
        ])

    if report_data.verification_actions:
        doc.add_heading("7. Verification Plan", level=1)
        _table(doc, ["ID", "Finding", "Verification", "Trigger"], [
            [v.verification_id, v.finding_id, v.verification, v.trigger]
            for v in report_data.verification_actions
        ])

    if report_data.qa_status:
        doc.add_heading("8. Analysis QA", level=1)
        _table(doc, ["QA module", "Status", "Checks", "Passed", "Warnings", "Errors"], [
            [q.name, q.status, q.checks or "", q.passed or "", len(q.warnings), len(q.errors)]
            for q in report_data.qa_status
        ])

    doc.add_heading("9. Data Quality & Limitations", level=1)
    for x in report_data.limitations:
        doc.add_paragraph(x, style="List Bullet")

    doc.add_heading("Traceability", level=1)
    doc.add_paragraph(
        "This report is generated from the validated analysis artifacts produced by the M1 pipeline. "
        "Measured data, calculated values, engineering interpretation and limitations are kept distinct. "
        "No external compliance criterion, equipment rating, tariff, saving, or confirmed root cause is introduced without supporting project evidence."
    )
    doc.add_paragraph(f"Source workbook: {report_data.traceability.get('source_workbook', d.source_file)}")

    for sec in doc.sections:
        footer = sec.footer.paragraphs[0]
        footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = footer.add_run("Automated Electrical Audit Report | Page ")
        fld = OxmlElement("w:fldSimple")
        fld.set(qn("w:instr"), "PAGE")
        run._r.addnext(fld)

    doc.save(output_path)
    return output_path
