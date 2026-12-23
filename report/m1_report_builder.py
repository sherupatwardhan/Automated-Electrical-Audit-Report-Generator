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
MODULE_VERSION = "1.2.0"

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
    if not pq:
        return None
    rows = []
    for phase in pq.get("phases", []):
        metrics = {m.get("name"): m for m in phase.get("metrics", []) if isinstance(m, dict)}
        def v(name: str) -> str:
            value = metrics.get(name, {}).get("value")
            return "Not available" if value is None else f"{value:.3f}"
        if metrics:
            rows.append([str(phase.get("phase", "")), v("Mean active power"), v("Mean reactive power"), v("Mean apparent power"), v("Mean power factor"), v("Mean displacement power factor")])
    if not rows:
        return None
    return MetricTable(
        table_id="pq_phase_summary",
        title="P-Q-S-PF Phase Summary",
        columns=["Phase", "P (kW)", "Q (kVAR)", "S (kVA)", "PF", "DPF"],
        rows=rows,
        notes=["Values are taken from the validated P-Q-S-PF analysis artifact; unavailable quantities are not fabricated."],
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
    if pq_table or pq_findings:
        sections.append(ReportSection(
            section_id="main_incomer_power",
            title="1. Main Incomer — Power & Power Factor",
            summary="Measured/calculated P-Q-S-PF relationships available from the validated dataset.",
            tables=[pq_table] if pq_table else [],
            graphs=[g for g in graphs if g.graph_id in {"active_power", "reactive_power", "apparent_power", "power_factor", "displacement_power_factor", "tan_phi"}],
            observations=pq_findings,
        ))

    pq_quality_findings = [f for f in findings if any(k in f.category.lower() for k in ("voltage", "current", "frequency", "unbalance"))]
    if pq_quality_findings:
        sections.append(ReportSection(
            section_id="power_quality",
            title="2. Power Quality",
            summary="Power-quality observations are included only for parameters actually validated and analysed.",
            graphs=[g for g in graphs if g.graph_id in {
                "voltage_phase_phase", "voltage_phase_neutral", "current",
                "frequency", "voltage_thd_phase_neutral",
                "voltage_thd_phase_phase", "current_thd",
            }],
            observations=pq_quality_findings,
        ))

    harmonic_findings = [f for f in findings if f.finding_id.startswith("HARM-")]
    harmonic_table = _harmonic_table(harmonic)
    harmonic_graphs = [g for g in graphs if "harmonic" in g.graph_id]
    if harmonic_table or harmonic_findings or harmonic_graphs:
        sections.append(ReportSection(
            section_id="harmonic_analysis",
            title="3. Harmonic Analysis",
            summary="Harmonic trends and spectra are reported from validated harmonic data. No external harmonic limit is assumed.",
            tables=[harmonic_table] if harmonic_table else [],
            graphs=harmonic_graphs,
            observations=harmonic_findings,
        ))

    if findings:
        sections.append(ReportSection(
            section_id="engineering_findings",
            title="4. Engineering Findings",
            summary="Each finding retains the evidence chain generated by the engineering finding engine.",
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
