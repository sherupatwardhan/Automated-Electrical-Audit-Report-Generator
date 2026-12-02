from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional

MODULE_NAME = "m1_report_data_model"
MODULE_VERSION = "1.2.0"

@dataclass
class SourceReference:
    artifact: str
    path: Optional[str] = None
    sheet: Optional[str] = None
    parameter_id: Optional[str] = None
    source_column: Optional[str] = None
    notes: list[str] = field(default_factory=list)

@dataclass
class ReportDetails:
    report_type: str = "Power Quality Report"
    report_title: str = "Power Quality Audit Report"
    source_file: str = ""
    generated_at: str = ""
    site_name: Optional[str] = None
    meter_name: Optional[str] = None
    customer_name: Optional[str] = None
    prepared_for: Optional[str] = None
    prepared_by: Optional[str] = None

@dataclass
class MeasurementDetails:
    measurement_start: Optional[str] = None
    measurement_end: Optional[str] = None
    duration_seconds: Optional[float] = None
    duration_display: Optional[str] = None
    sampling_interval_seconds: Optional[float] = None
    electrical_configuration: Optional[str] = None
    instrument_model: Optional[str] = None
    instrument_serial: Optional[str] = None
    firmware: Optional[str] = None
    hardware: Optional[str] = None
    probe_information: Optional[str] = None
    source_sheets: list[str] = field(default_factory=list)

@dataclass
class Metric:
    metric_id: str
    label: str
    value: Any
    unit: Optional[str] = None
    reference_time: Optional[str] = None
    phase: Optional[str] = None
    status: str = "AVAILABLE"
    basis: str = "calculated"
    source_artifact: Optional[str] = None
    source_parameter: Optional[str] = None
    notes: list[str] = field(default_factory=list)

@dataclass
class MetricTable:
    table_id: str
    title: str
    columns: list[str]
    rows: list[list[Any]]
    notes: list[str] = field(default_factory=list)

@dataclass
class GraphReference:
    graph_id: str
    title: str
    file_name: str
    path: str
    status: str = "GENERATED"
    notes: list[str] = field(default_factory=list)
    source_references: list[SourceReference] = field(default_factory=list)

@dataclass
class FindingRecord:
    finding_id: str
    category: str
    severity: str
    status: str
    parameter: str
    scope: str
    observation: str
    evidence: list[str]
    correlation: list[str]
    engineering_interpretation: str
    possible_cause_or_contribution: str
    confidence: str
    impact: str
    recommendation: str
    verification: str
    limitation: str
    source_analysis: list[str]

@dataclass
class RecommendationAction:
    recommendation_id: str
    finding_id: str
    recommendation: str
    priority: str = "Review / verify"
    basis: str = ""

@dataclass
class VerificationAction:
    verification_id: str
    finding_id: str
    verification: str
    trigger: str = ""
    evidence_required: list[str] = field(default_factory=list)

@dataclass
class QAStatus:
    name: str
    status: str
    checks: Optional[int] = None
    passed: Optional[int] = None
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

@dataclass
class ReportSection:
    section_id: str
    title: str
    summary: Optional[str] = None
    metrics: list[Metric] = field(default_factory=list)
    tables: list[MetricTable] = field(default_factory=list)
    graphs: list[GraphReference] = field(default_factory=list)
    observations: list[FindingRecord] = field(default_factory=list)
    available: bool = True
    omission_reason: Optional[str] = None

@dataclass
class M1ReportData:
    module: str = MODULE_NAME
    module_version: str = MODULE_VERSION
    report_details: ReportDetails = field(default_factory=ReportDetails)
    measurement_details: MeasurementDetails = field(default_factory=MeasurementDetails)
    executive_summary: list[str] = field(default_factory=list)
    sections: list[ReportSection] = field(default_factory=list)
    findings: list[FindingRecord] = field(default_factory=list)
    recommendations: list[RecommendationAction] = field(default_factory=list)
    verification_actions: list[VerificationAction] = field(default_factory=list)
    qa_status: list[QAStatus] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    graph_manifest: list[GraphReference] = field(default_factory=list)
    traceability: dict[str, Any] = field(default_factory=dict)
    source_references: list[SourceReference] = field(default_factory=list)
    source_files: list[str] = field(default_factory=list)
    overall_status: str = "READY"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str) -> None:
        import json
        from pathlib import Path
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False, default=str), encoding="utf-8")
