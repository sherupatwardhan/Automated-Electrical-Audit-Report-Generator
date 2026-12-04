from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from engine.workbook_metadata import extract_workbook_metadata

from .m1_report_data_model import (
    FindingRecord,
    GraphReference,
    M1ReportData,
    MeasurementDetails,
    MetricTable,
    QAStatus,
    ReportDetails,
    ReportSection,
    SourceReference,
)
from .recommendation_engine import build_recommendations
from .verification_engine import build_verification_actions

MODULE_NAME = "m1_report_builder"
MODULE_VERSION = "2.0.0"


def _load(path: Path) -> Any:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _duration_seconds(start: str | None, end: str | None) -> float | None:
    if not start or not end:
        return None
    try:
        return (
            datetime.fromisoformat(str(end))
            - datetime.fromisoformat(str(start))
        ).total_seconds()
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
        checks=data.get(
            "checks_total",
            data.get(
                "checked_parameter_count",
                data.get(
                    "checked_phase_count",
                    data.get("checked_finding_count"),
                ),
            ),
        ),
        passed=data.get(
            "checks_passed",
            data.get(
                "passed_parameter_count",
                data.get(
                    "passed_phase_count",
                    data.get("passed_finding_count"),
                ),
            ),
        ),
        warnings=list(data.get("warnings", [])),
        errors=list(data.get("errors", [])),
    )


def _graphs(output_dir: Path) -> list[GraphReference]:
    refs: list[GraphReference] = []
    seen: set[str] = set()

    def add_graph(item: dict[str, Any]) -> None:
        filename = item.get("file_name")
        graph_id = item.get("graph_id")
        if not filename or not graph_id or graph_id in seen:
            return
        path = output_dir / "graphs" / str(filename)
        if path.exists() and path.stat().st_size:
            refs.append(
                GraphReference(
                    graph_id=str(graph_id),
                    title=str(item.get("title", filename)),
                    file_name=str(filename),
                    path=str(path),
                    status="GENERATED",
                    notes=list(item.get("notes", [])),
                )
            )
            seen.add(str(graph_id))

    def walk_manifest(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("graph_id") and node.get("file_name"):
                add_graph(node)
            if isinstance(node.get("generated_graphs"), list):
                for item in node["generated_graphs"]:
                    if isinstance(item, dict):
                        add_graph(item)
            # Some manifests group generated graphs under named keys
            # (for example voltage/current/phase_comparison).
            for key, value in node.items():
                if key == "generated_graphs":
                    continue
                walk_manifest(value)
        elif isinstance(node, list):
            for item in node:
                walk_manifest(item)

    for manifest_path in (
        output_dir / "graphs" / "graph_manifest.json",
        output_dir / "harmonic_graphs.json",
    ):
        manifest = _load(manifest_path)
        if manifest is not None:
            walk_manifest(manifest)

    return refs


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "Not available"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _stat_table(
    data: dict[str, Any] | None,
    *,
    title: str,
    series_key: str = "series_results",
    columns: list[tuple[str, str]],
    row_label: str = "Series",
    include_descriptor_columns: bool = False,
) -> MetricTable | None:
    if not data:
        return None

    rows: list[list[Any]] = []
    for item in data.get(series_key, []):
        if item.get("valid_samples", item.get("valid_sample_count", 0)) == 0:
            continue
        label = item.get("phase") or item.get("source_column") or item.get("parameter_id")
        if item.get("connection") and item.get("phase") is None:
            label = item.get("source_column") or label

        row = [str(label)]
        if include_descriptor_columns:
            # Preserve the analyser's original column label in the report.
            # This makes RMS, 1/2-cycle MIN and 1/2-cycle MAX channels
            # distinguishable even if a normalized descriptor is incomplete.
            row.extend([
                str(item.get("source_column") or ""),
                str(item.get("connection") or ""),
                str(item.get("measurement") or ""),
                str(item.get("statistic") or ""),
            ])
        include = True
        for key, _ in columns:
            value = item.get(key)
            if value is None and key in {"mean", "average", "minimum", "maximum"}:
                include = False
            row.append(_fmt(value))
        if include:
            rows.append(row)

    if not rows:
        return None

    return MetricTable(
        table_id=title.lower().replace(" ", "_").replace("-", "_"),
        title=title,
        columns=(
            [row_label]
            + (
                ["Source Parameter (analyser column)", "Connection", "Measurement", "Statistic"]
                if include_descriptor_columns
                else []
            )
            + [label for _, label in columns]
        ),
        rows=rows,
        notes=["Values are calculated from validated analysis artifacts; unavailable values are not fabricated."],
    )


def _power_table(data: dict[str, Any] | None) -> MetricTable | None:
    if not data:
        return None

    rows: list[list[Any]] = []
    preferred = {
        ("active_power", "L1"),
        ("active_power", "L2"),
        ("active_power", "L3"),
        ("active_power", "total"),
        ("reactive_power", "L1"),
        ("reactive_power", "L2"),
        ("reactive_power", "L3"),
        ("reactive_power", "total"),
        ("apparent_power", "L1"),
        ("apparent_power", "L2"),
        ("apparent_power", "L3"),
        ("apparent_power", "total"),
    }

    by_phase: dict[str, dict[str, Any]] = {}
    for item in data.get("series", []):
        key = (str(item.get("quantity")), str(item.get("phase")))
        if key not in preferred:
            continue
        by_phase.setdefault(str(item.get("phase")), {})[str(item.get("quantity"))] = item

    order = ["L1", "L2", "L3", "total"]
    for phase in order:
        q = by_phase.get(phase)
        if not q:
            continue
        rows.append([
            phase,
            _fmt(q.get("active_power", {}).get("average")),
            _fmt(q.get("reactive_power", {}).get("average")),
            _fmt(q.get("apparent_power", {}).get("average")),
            _fmt(q.get("active_power", {}).get("maximum")),
            _fmt(q.get("apparent_power", {}).get("maximum")),
        ])

    if not rows:
        return None

    return MetricTable(
        table_id="power_summary",
        title="Power Measurement Summary",
        columns=["Phase", "Mean P (kW)", "Mean Q (kVAR)", "Mean S (kVA)", "Peak P (kW)", "Peak S (kVA)"],
        rows=rows,
        notes=[
            "P, Q and S are taken from the validated power-analysis artifact.",
            "Peak values refer to the maximum measured value within each validated series.",
        ],
    )


def _pf_table(data: dict[str, Any] | None) -> MetricTable | None:
    if not data:
        return None

    rows: list[list[Any]] = []
    grouped: dict[str, dict[str, Any]] = {}

    for item in data.get("series", []):
        phase = str(item.get("phase"))
        parameter = str(item.get("normalized_parameter"))
        if phase not in {"L1", "L2", "L3", "total"}:
            continue
        grouped.setdefault(phase, {})[parameter] = item

    for phase in ["L1", "L2", "L3", "total"]:
        q = grouped.get(phase)
        if not q:
            continue
        rows.append([
            phase,
            _fmt(q.get("power_factor", {}).get("average")),
            _fmt(q.get("displacement_power_factor", {}).get("average")),
            _fmt(q.get("tan_phi", {}).get("average")),
            _fmt(q.get("power_factor", {}).get("minimum")),
            _fmt(q.get("power_factor", {}).get("maximum")),
        ])

    if not rows:
        return None

    return MetricTable(
        table_id="pf_summary",
        title="Power Factor Summary",
        columns=["Phase", "Mean PF", "Mean DPF", "Mean Tan φ", "Minimum PF", "Maximum PF"],
        rows=rows,
        notes=["PF, DPF and Tan φ are measured/calculated from the validated PF analysis artifact."],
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
            _fmt(item.get("minimum_percent")),
            _fmt(item.get("average_percent")),
            _fmt(item.get("maximum_percent")),
            str(item.get("valid_count", "Not available")),
        ])
    if not rows:
        return None
    return MetricTable(
        table_id="harmonic_thd_summary",
        title="Harmonic Distortion Summary",
        columns=["Family", "Phase", "Connection", "Minimum (%)", "Average (%)", "Maximum (%)", "Valid samples"],
        rows=rows,
        notes=["Calculated from available validated harmonic data. No external compliance limit is applied."],
    )


def _graph_ids(graphs: list[GraphReference], *ids: str) -> list[GraphReference]:
    wanted = set(ids)
    return [g for g in graphs if g.graph_id in wanted]


def _section(
    section_id: str,
    title: str,
    *,
    summary: str | None = None,
    tables: list[MetricTable] | None = None,
    graphs: list[GraphReference] | None = None,
    observations: list[FindingRecord] | None = None,
    available: bool = True,
    omission_reason: str | None = None,
) -> ReportSection:
    return ReportSection(
        section_id=section_id,
        title=title,
        summary=summary,
        tables=tables or [],
        graphs=graphs or [],
        observations=observations or [],
        available=available,
        omission_reason=omission_reason,
    )


def build_m1_report_data(output_dir: str | Path, source_file: str | Path) -> M1ReportData:
    output_dir = Path(output_dir)
    source_file = Path(source_file)

    structure = _load(output_dir / "m0_structure.json") or []
    validation = _load(output_dir / "m0_validation.json") or []
    power = _load(output_dir / "power_analysis.json")
    pf = _load(output_dir / "pf_analysis.json")
    voltage = _load(output_dir / "voltage_analysis.json")
    current = _load(output_dir / "current_analysis.json")
    frequency = _load(output_dir / "frequency_analysis.json")
    pq = _load(output_dir / "pq_relationship_analysis.json")
    harmonic = _load(output_dir / "harmonic_analysis.json")
    findings_json = _load(output_dir / "finding_engine.json") or {}

    metadata = extract_workbook_metadata(source_file)

    measurement_start = measurement_end = None
    sampling = None

    if isinstance(validation, list):
        structure_by_sheet = {
            str(item.get("sheet_name")): str(item.get("classification", ""))
            for item in structure
            if isinstance(item, dict) and item.get("sheet_name")
        }

        # The report measurement period is based on the validated primary
        # measurement-timeseries data, not ancillary energy/harmonic sheets.
        primary_items = [
            item
            for item in validation
            if structure_by_sheet.get(str(item.get("sheet_name")))
            == "measurement_timeseries"
            and item.get("first_timestamp")
            and item.get("last_timestamp")
        ]
        valid_items = primary_items or [
            item
            for item in validation
            if item.get("first_timestamp") and item.get("last_timestamp")
        ]

        if valid_items:
            measurement_start = min(
                str(item["first_timestamp"])
                for item in valid_items
            )
            measurement_end = max(
                str(item["last_timestamp"])
                for item in valid_items
            )
            sampling_values = [
                item.get("median_sampling_seconds")
                for item in valid_items
                if item.get("median_sampling_seconds") is not None
            ]
            if sampling_values:
                sampling = float(
                    sorted(sampling_values)[len(sampling_values) // 2]
                )

    findings = _findings(findings_json)
    graphs = _graphs(output_dir)

    sections: list[ReportSection] = []

    # 1. Main incomer
    sections.append(_section(
        "main_incomer_voltage",
        "1.1 Voltage",
        summary="Measured RMS voltage statistics and validated voltage trends.",
        tables=[t for t in [_stat_table(
            voltage,
            title="Voltage RMS Summary",
            columns=[
                ("minimum", "Minimum (V)"),
                ("mean", "Mean (V)"),
                ("maximum", "Maximum (V)"),
            ],
            include_descriptor_columns=True,
        )] if t],
        graphs=_graph_ids(graphs, "voltage_phase_neutral", "voltage_phase_phase"),
        available=bool(voltage),
        omission_reason="Validated voltage analysis artifact is not available.",
    ))

    sections.append(_section(
        "main_incomer_current",
        "1.2 Current",
        summary="Measured RMS current statistics and validated current trend.",
        tables=[t for t in [_stat_table(
            current,
            title="Current RMS Summary",
            columns=[
                ("minimum", "Minimum (A)"),
                ("mean", "Mean (A)"),
                ("maximum", "Maximum (A)"),
            ],
            include_descriptor_columns=True,
        )] if t],
        graphs=_graph_ids(graphs, "current"),
        available=bool(current),
        omission_reason="Validated current analysis artifact is not available.",
    ))

    sections.append(_section(
        "main_incomer_frequency",
        "1.3 Frequency",
        summary="Measured frequency statistics and validated frequency trend.",
        tables=[t for t in [_stat_table(
            frequency,
            title="Frequency Summary",
            columns=[
                ("minimum", "Minimum (Hz)"),
                ("mean", "Mean (Hz)"),
                ("maximum", "Maximum (Hz)"),
            ],
        )] if t],
        graphs=_graph_ids(graphs, "frequency"),
        available=bool(frequency),
        omission_reason="Validated frequency analysis artifact is not available.",
    ))

    sections.append(_section(
        "main_incomer_power",
        "1.4 Power",
        summary="Measured active, reactive and apparent power statistics from the validated power analysis.",
        tables=[t for t in [_power_table(power)] if t],
        graphs=_graph_ids(graphs, "active_power", "reactive_power", "apparent_power"),
        available=bool(power),
        omission_reason="Validated power analysis artifact is not available.",
    ))

    sections.append(_section(
        "main_incomer_pf",
        "1.5 Power Factor",
        summary="Measured true power factor, displacement power factor and Tan φ.",
        tables=[t for t in [_pf_table(pf)] if t],
        graphs=_graph_ids(graphs, "power_factor", "displacement_power_factor", "tan_phi"),
        available=bool(pf),
        omission_reason="Validated power-factor analysis artifact is not available.",
    ))

    sections.append(_section(
        "main_incomer_demand",
        "1.6 Demand",
        available=False,
        omission_reason="A dedicated demand-analysis module is not yet part of the validated M1 pipeline.",
    ))

    sections.append(_section(
        "main_incomer_transformer",
        "1.7 Transformer Loading",
        available=False,
        omission_reason="Transformer rating and validated transformer-loading analysis are not available in the supplied project data.",
    ))

    # 2. Power quality
    sections.append(_section(
        "pq_voltage_variation",
        "2.1 Voltage Variation",
        summary="Voltage variation is reported from validated RMS measurements without applying an external compliance limit.",
        graphs=_graph_ids(graphs, "voltage_phase_neutral", "voltage_phase_phase", "voltage_thd"),
        available=bool(voltage),
        omission_reason="Validated voltage analysis artifact is not available.",
    ))

    sections.append(_section(
        "pq_voltage_imbalance",
        "2.2 Voltage Imbalance",
        summary="Voltage unbalance is not converted into a compliance conclusion without a valid project criterion.",
        available=False,
        omission_reason="A dedicated voltage-unbalance analysis artifact is not yet generated by the M1 pipeline.",
    ))

    sections.append(_section(
        "pq_current_imbalance",
        "2.3 Current Imbalance",
        summary="Current phase comparison is available from measured current statistics.",
        graphs=_graph_ids(graphs, "current"),
        available=bool(current),
        omission_reason="Validated current analysis artifact is not available.",
    ))

    sections.append(_section(
        "pq_events",
        "2.4 Events",
        available=False,
        omission_reason="No validated event dataset is available in the supplied workbook.",
    ))

    # 3. Harmonics
    sections.append(_section(
        "harmonic_analysis",
        "3. Harmonic Analysis",
        summary="Harmonic trends and spectra are reported from validated harmonic data. No external harmonic limit is assumed.",
        tables=[t for t in [_harmonic_table(harmonic)] if t],
        graphs=[g for g in graphs if "harmonic" in g.graph_id],
        available=bool(harmonic),
        omission_reason="Validated harmonic analysis artifact is not available.",
    ))

    # 4. Findings: only once.
    if findings:
        sections.append(_section(
            "engineering_findings",
            "4. Engineering Findings",
            summary="Findings are presented once, with the complete evidence chain retained for traceability.",
            observations=findings,
        ))

    root_cause_findings = [
        f for f in findings
        if f.possible_cause_or_contribution
        and str(f.possible_cause_or_contribution).strip().lower() not in {"not applicable", "none"}
    ]
    if root_cause_findings:
        root_cause_table = MetricTable(
            table_id="root_cause_contribution_summary",
            title="Possible Cause / Contribution Summary",
            columns=["Finding", "Possible cause / contribution", "Confidence", "Verification"],
            rows=[
                [
                    f.finding_id,
                    f.possible_cause_or_contribution,
                    f.confidence,
                    f.verification,
                ]
                for f in root_cause_findings
            ],
            notes=[
                "These entries are possible causes/contributions recorded by the finding engine. They are not confirmed root causes unless separately supported by evidence.",
            ],
        )
        sections.append(_section(
            "root_cause_assessment",
            "5. Root Cause / Contribution Assessment",
            summary="Possible causes and contributions are shown as hypotheses with the confidence and verification method retained from the engineering finding engine.",
            tables=[root_cause_table],
        ))

    qa_files = [
        ("voltage_analysis_qa", "voltage_analysis_qa.json"),
        ("current_analysis_qa", "current_analysis_qa.json"),
        ("frequency_analysis_qa", "frequency_analysis_qa.json"),
        ("power_analysis_qa", "power_analysis_qa.json"),
        ("pf_analysis_qa", "pf_analysis_qa.json"),
        ("pq_relationship_analysis_qa", "pq_relationship_analysis_qa.json"),
        ("harmonic_analysis_qa", "harmonic_analysis_qa.json"),
        ("finding_engine_qa", "finding_engine_qa.json"),
    ]
    qa_status = [_qa(name, _load(output_dir / fn)) for name, fn in qa_files]

    duration = _duration_seconds(measurement_start, measurement_end)

    limitations = [
        "No external compliance limit is applied unless a valid customer/project criterion is supplied to the analysis pipeline.",
        "Transformer loading percentage is not reported because transformer rating information was not supplied.",
        "Demand and event sections are omitted because dedicated validated analysis artifacts are not yet available in the M1 pipeline.",
        "Equipment ratings, tariff conditions, downstream load inventories and operating causes are not inferred from incomer measurements alone.",
        "Correlation is treated as statistical association and is not presented as proof of causation.",
        "Unavailable measurements are not fabricated; sections are omitted or explicitly marked unavailable.",
    ]

    configured_end = metadata.get("configured_end_time")
    if configured_end and measurement_end and str(configured_end) != str(measurement_end):
        limitations.append(
            "The analyser metadata contains a configured end time "
            f"({configured_end}) that differs from the last validated primary "
            f"measurement sample ({measurement_end}). The validated sample "
            "timestamp is used for the report measurement period."
        )

    report = M1ReportData(
        module=MODULE_NAME,
        module_version=MODULE_VERSION,
        report_details=ReportDetails(
            source_file=str(source_file),
            generated_at=datetime.now().isoformat(timespec="seconds"),
        ),
        measurement_details=MeasurementDetails(
            measurement_start=measurement_start,
            measurement_end=measurement_end,
            duration_seconds=duration,
            duration_display=_duration_display(duration),
            sampling_interval_seconds=sampling,
            electrical_configuration=metadata.get("electrical_configuration"),
            instrument_model=metadata.get("instrument_model"),
            instrument_serial=metadata.get("instrument_serial"),
            firmware=metadata.get("firmware"),
            hardware=metadata.get("hardware"),
            probe_information=metadata.get("probe_information"),
            source_sheets=metadata.get("source_sheets", []),
        ),
        executive_summary=[
            f"The supplied analyser workbook was processed through the validated M1 analysis pipeline for {duration and _duration_display(duration) or 'the available measurement period'}.",
            f"The validated recording contains {len(findings)} engineering findings; these are reported once and remain traceable to their source analysis artifacts.",
            "Measured data, calculated results and engineering interpretation are kept distinct. No unsupported compliance conclusion, equipment rating or confirmed root cause is introduced.",
        ],
        sections=sections,
        findings=findings,
        recommendations=build_recommendations(findings),
        verification_actions=build_verification_actions(findings),
        qa_status=qa_status,
        limitations=limitations,
        graph_manifest=graphs,
        source_files=[str(p) for p in sorted(output_dir.glob("*.json"))],
        traceability={
            "source_workbook": str(source_file),
            "analysis_output_directory": str(output_dir),
            "analysis_artifacts": [
                "m0_structure.json",
                "m0_validation.json",
                "m0_parameter_mapping.json",
                "m0_normalized_dataset.json",
                "voltage_analysis.json",
                "current_analysis.json",
                "frequency_analysis.json",
                "power_analysis.json",
                "pf_analysis.json",
                "pq_relationship_analysis.json",
                "harmonic_analysis.json",
                "finding_engine.json",
                "graphs/graph_manifest.json",
            ],
            "finding_source": "finding_engine.json",
            "graph_manifest": "graphs/graph_manifest.json",
            "validated_measurement_period_basis": "primary measurement_timeseries validation artifact(s)",
            "configured_end_time": metadata.get("configured_end_time"),
        },
        source_references=[
            SourceReference(artifact="source_workbook", path=str(source_file))
        ],
        overall_status="READY" if not any(q.status == "FAIL" for q in qa_status) else "QA_REVIEW_REQUIRED",
    )

    return report
