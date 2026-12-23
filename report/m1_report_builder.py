from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from .m1_report_data_model import (
    FindingRecord, GraphReference, M1ReportData, MeasurementDetails,
    MetricTable, QAStatus, ReportDetails, ReportSection, SourceReference,
)
from .recommendation_engine import build_recommendations
from .verification_engine import build_verification_actions

MODULE_NAME = "m1_report_builder"
MODULE_VERSION = "1.3.0"

def _load(path: Path) -> Any:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))

def _duration_seconds(start: str | None, end: str | None) -> float | None:
    if not start or not end:
        return None
    try:
        return (datetime.fromisoformat(str(end)) - datetime.fromisoformat(str(start))).total_seconds()
    except Exception:
        return None

def _duration_display(seconds: float | None) -> str | None:
    if seconds is None:
        return None
    s = int(round(seconds))
    return f"{s // 3600} h {(s % 3600) // 60} min {s % 60} s"

def _findings(data: dict[str, Any] | None) -> list[FindingRecord]:
    return [FindingRecord(**x) for x in (data or {}).get("findings", [])]

def _qa(name: str, data: Any) -> QAStatus:
    if data is None:
        return QAStatus(name=name, status="NOT AVAILABLE")
    return QAStatus(
        name=name,
        status=str(data.get("overall_status", data.get("status", "UNKNOWN"))),
        checks=data.get("checks_total", data.get("checked_parameter_count", data.get("checked_phase_count", data.get("checked_finding_count")))),
        passed=data.get("checks_passed", data.get("passed_parameter_count", data.get("passed_phase_count", data.get("passed_finding_count")))),
        warnings=list(data.get("warnings", [])),
        errors=list(data.get("errors", [])),
    )

def _graphs(output_dir: Path) -> list[GraphReference]:
    """Load only manifest-declared graphs that exist in the current output set."""
    refs: list[GraphReference] = []
    seen: set[str] = set()

    def add_items(items: Any) -> None:
        if not isinstance(items, list):
            return
        for item in items:
            if not isinstance(item, dict):
                continue
            filename = item.get("file_name")
            if not filename or filename in seen:
                continue
            path = output_dir / "graphs" / str(filename)
            if not path.is_file() or path.stat().st_size <= 0:
                continue
            refs.append(GraphReference(
                graph_id=str(item.get("graph_id", filename)),
                title=str(item.get("title", filename)),
                file_name=str(filename),
                path=str(path),
                status="GENERATED",
                notes=list(item.get("notes", [])),
            ))
            seen.add(str(filename))

    # The general graph engine is the authoritative source for its 13 graphs.
    manifest = _load(output_dir / "graphs" / "graph_manifest.json")
    if isinstance(manifest, dict):
        add_items(manifest.get("generated_graphs", []))

    # Individual harmonic spectrum outputs are stored under voltage/current
    # keys, each with its own generated_graphs collection.
    hmanifest = _load(output_dir / "harmonic_graphs.json")
    if isinstance(hmanifest, dict):
        if isinstance(hmanifest.get("generated_graphs"), list):
            # Retain compatibility with an earlier flat manifest structure.
            add_items(hmanifest["generated_graphs"])
        else:
            for family in ("voltage", "current"):
                result = hmanifest.get(family)
                if isinstance(result, dict):
                    add_items(result.get("generated_graphs", []))

    return refs

def _pq_table(pq: dict[str, Any] | None) -> MetricTable | None:
    """Expose only relationship metrics actually calculated by the P-Q-S-PF engine."""
    if not pq:
        return None
    rows = []
    for phase in pq.get("phases", []):
        for metric in phase.get("metrics", []):
            name = str(metric.get("name", ""))
            value = metric.get("value")
            if value is None:
                continue
            rows.append([
                str(phase.get("phase", "")), name,
                f"{float(value):.5f}", str(metric.get("unit") or ""),
                str(metric.get("sample_count", phase.get("sample_count", ""))),
            ])
    if not rows:
        return None
    return MetricTable(
        table_id="pq_relationship_metrics",
        title="P-Q-S-PF Relationship Metrics",
        columns=["Phase / total", "Metric", "Value", "Unit", "Samples"],
        rows=rows,
        notes=["Only metrics present in the analysis artifact are shown. This artifact does not provide phase-wise mean P, Q, S, PF and DPF; these averages are not inferred."]
    )

def _series_table(data: dict[str, Any] | None, title: str, table_id: str) -> MetricTable | None:
    if not data:
        return None
    rows = []
    for item in data.get("series_results", []):
        if not item.get("valid_samples"):
            continue
        rows.append([
            str(item.get("phase") or "Overall"),
            str(item.get("connection") or ""),
            str(item.get("source_column") or item.get("normalized_parameter") or ""),
            str(item.get("unit") or ""),
            str(item.get("valid_samples", "")),
            f"{float(item['minimum']):.3f}" if item.get("minimum") is not None else "Not available",
            f"{float(item['mean']):.3f}" if item.get("mean") is not None else "Not available",
            f"{float(item['maximum']):.3f}" if item.get("maximum") is not None else "Not available",
        ])
    if not rows:
        return None
    return MetricTable(
        table_id=table_id, title=title,
        columns=["Phase", "Connection", "Source channel", "Unit", "Valid samples", "Minimum", "Mean", "Maximum"],
        rows=rows,
        notes=["Descriptive statistics are taken from the corresponding validated analysis artifact; they are not compliance assessments."]
    )

def _harmonic_table(harmonic: dict[str, Any] | None) -> MetricTable | None:
    if not harmonic:
        return None
    rows = []
    for item in harmonic.get("thd", []):
        if str(item.get("representation", "")).lower() != "percent":
            continue
        family = str(item.get("family", "")).lower()
        if family not in {"voltage", "current"}:
            continue
        rows.append([
            "Voltage THD" if family == "voltage" else "Current THD",
            str(item.get("phase", "")),
            str(item.get("connection", "")),
            f"{item.get('minimum_percent'):.3f}" if item.get("minimum_percent") is not None else "Not available",
            f"{item.get('average_percent'):.3f}" if item.get("average_percent") is not None else "Not available",
            f"{item.get('maximum_percent'):.3f}" if item.get("maximum_percent") is not None else "Not available",
            str(item.get("valid_count", "Not available")),
        ])
    if not rows:
        return None
    return MetricTable(
        table_id="harmonic_thd_summary",
        title="Calculated Harmonic Distortion Summary",
        columns=["Family", "Phase", "Connection", "Minimum (%)", "Average (%)", "Maximum (%)", "Valid samples"],
        rows=rows,
        notes=["Calculated from available individual harmonic data. No external compliance limit is applied."],
    )

def build_m1_report_data(output_dir: str | Path, source_file: str | Path) -> M1ReportData:
    output_dir = Path(output_dir)
    source_file = Path(source_file)
    structure = _load(output_dir / "m0_structure.json") or []
    validation = _load(output_dir / "m0_validation.json") or []
    findings_json = _load(output_dir / "finding_engine.json") or {}
    pq = _load(output_dir / "pq_relationship_analysis.json")
    harmonic = _load(output_dir / "harmonic_analysis.json")
    voltage = _load(output_dir / "voltage_analysis.json")
    current = _load(output_dir / "current_analysis.json")
    frequency = _load(output_dir / "frequency_analysis.json")

    measurement_start = measurement_end = None
    sampling = None
    source_sheets = []
    electrical_configuration = None

    if isinstance(validation, list):
        for item in validation:
            if item.get("first_timestamp") and measurement_start is None:
                measurement_start = str(item["first_timestamp"])
            if item.get("last_timestamp") and measurement_end is None:
                measurement_end = str(item["last_timestamp"])
            if item.get("median_sampling_seconds") is not None and sampling is None:
                sampling = float(item["median_sampling_seconds"])

    if isinstance(structure, list):
        source_sheets = [str(x.get("sheet_name")) for x in structure if x.get("sheet_name")]
        for item in structure:
            for key in ("electrical_configuration", "configuration"):
                if item.get(key):
                    electrical_configuration = str(item[key])
                    break
            if electrical_configuration:
                break

    findings = _findings(findings_json)
    graphs = _graphs(output_dir)
    sections = []

    pq_findings = [f for f in findings if f.finding_id.startswith("PQ-")]
    pq_table = _pq_table(pq)
    if pq_table:
        sections.append(ReportSection(
            section_id="main_incomer_power", title="1. Main Incomer — Power & Power Factor",
            summary="P-Q-S-PF relationship metrics available from the validated analysis artifact.",
            tables=[pq_table],
            graphs=[g for g in graphs if g.graph_id in {"active_power", "reactive_power", "apparent_power", "power_factor", "displacement_power_factor", "tan_phi"}],
        ))

    voltage_table = _series_table(voltage, "Voltage Descriptive Summary", "voltage_summary")
    voltage_ids = {"voltage_phase_phase", "voltage_phase_neutral", "voltage_thd_phase_neutral", "voltage_thd_phase_phase"}
    if voltage_table or any(g.graph_id in voltage_ids for g in graphs):
        sections.append(ReportSection(
            section_id="voltage_analysis", title="2. Voltage Analysis",
            summary="Voltage descriptive statistics and available phase/connection-specific trends.",
            tables=[voltage_table] if voltage_table else [],
            graphs=[g for g in graphs if g.graph_id in voltage_ids],
        ))

    current_table = _series_table(current, "Current Descriptive Summary", "current_summary")
    if current_table or any(g.graph_id == "current" for g in graphs):
        sections.append(ReportSection(
            section_id="current_analysis", title="3. Current Analysis",
            summary="Three phase-current channels are shown together; neutral current is excluded from the combined phase-current trend.",
            tables=[current_table] if current_table else [],
            graphs=[g for g in graphs if g.graph_id == "current"],
        ))

    frequency_table = _series_table(frequency, "Frequency Descriptive Summary", "frequency_summary")
    if frequency_table or any(g.graph_id == "frequency" for g in graphs):
        sections.append(ReportSection(
            section_id="frequency_analysis", title="4. Frequency Analysis",
            summary="Frequency statistics and trend where validated measurements are available.",
            tables=[frequency_table] if frequency_table else [],
            graphs=[g for g in graphs if g.graph_id == "frequency"],
        ))

    harmonic_findings = [f for f in findings if f.finding_id.startswith("HARM-")]
    harmonic_table = _harmonic_table(harmonic)
    harmonic_graphs = [g for g in graphs if "harmonic" in g.graph_id]
    if harmonic_table or harmonic_findings or harmonic_graphs:
        sections.append(ReportSection(
            section_id="harmonic_analysis", title="5. Harmonic Analysis",
            summary="Harmonic trends and spectra from validated harmonic data; no external harmonic limit is assumed.",
            tables=[harmonic_table] if harmonic_table else [],
            graphs=harmonic_graphs,
        ))

    if findings:
        sections.append(ReportSection(
            section_id="engineering_findings", title="6. Engineering Findings",
            summary="Each engineering finding is presented once with its evidence chain.",
            observations=findings,
        ))

    qa_files = [
        ("power_analysis_qa", "power_analysis_qa.json"),
        ("pf_analysis_qa", "pf_analysis_qa.json"),
        ("pq_relationship_analysis_qa", "pq_relationship_analysis_qa.json"),
        ("harmonic_analysis_qa", "harmonic_analysis_qa.json"),
        ("finding_engine_qa", "finding_engine_qa.json"),
    ]
    qa_status = [_qa(name, _load(output_dir / fn)) for name, fn in qa_files]

    duration = _duration_seconds(measurement_start, measurement_end)
    report = M1ReportData(
        report_details=ReportDetails(source_file=str(source_file), generated_at=datetime.now().isoformat(timespec="seconds")),
        measurement_details=MeasurementDetails(
            measurement_start=measurement_start,
            measurement_end=measurement_end,
            duration_seconds=duration,
            duration_display=_duration_display(duration),
            sampling_interval_seconds=sampling,
            electrical_configuration=electrical_configuration,
            source_sheets=source_sheets,
        ),
        executive_summary=[
            f"The supplied analyser workbook was processed through the validated M1 analysis pipeline. Measurement period: {measurement_start or 'not available'} to {measurement_end or 'not available'}.",
            f"Engineering findings generated from the available analysis evidence: {len(findings)}.",
            "The report distinguishes measured/calculated evidence from engineering interpretation and does not assign unsupported root causes or compliance conclusions.",
        ],
        sections=sections,
        findings=findings,
        recommendations=build_recommendations(findings),
        verification_actions=build_verification_actions(findings),
        qa_status=qa_status,
        limitations=[
            "No external compliance limit is applied unless a valid customer/project criterion is supplied to the analysis pipeline.",
            "Equipment ratings, tariff conditions, downstream load inventories and operating causes are not inferred from incomer measurements alone.",
            "Correlation is treated as statistical association and is not presented as proof of causation.",
            "Sections requiring unavailable validated measurements are omitted rather than populated with assumed values.",
        ],
        graph_manifest=graphs,
        source_files=[str(p) for p in sorted(output_dir.glob("*.json"))],
        traceability={
            "source_workbook": str(source_file),
            "analysis_output_directory": str(output_dir),
            "finding_source": "finding_engine.json",
            "graph_manifest": "graphs/graph_manifest.json",
        },
        source_references=[SourceReference(artifact="source_workbook", path=str(source_file))],
        overall_status="READY" if not any(q.status == "FAIL" for q in qa_status) else "QA_REVIEW_REQUIRED",
    )
    return report
