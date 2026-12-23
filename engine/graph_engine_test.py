from __future__ import annotations

"""
M1 GRAPH ENGINE TEST

Uses the same workbook discovery, structure detection, validation,
parameter mapping, and normalized-dataset builder as main.py.
The graph engine is therefore tested against the production dataset
rather than a separate, simplified workbook parser.
"""

from pathlib import Path
import json
import sys
import math

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
WORKBOOK = PROJECT_ROOT / "input" / "M1.xlsx"
OUTPUT = ROOT / "graph_test_output"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.workbook_reader import WorkbookReader
from engine.structure_detector import StructureDetector
from engine.data_validator import DataValidator
from engine.parameter_mapper import ParameterMapper
from engine.normalized_data import NormalizedDatasetBuilder
from engine.graph_engine import run_graph_generation, _power_unit_conversion
from engine.graph_engine_qa import run_graph_engine_qa


MEASUREMENT_CLASSIFICATIONS = {
    "measurement_timeseries",
    "energy_timeseries",
    "harmonic_timeseries",
}


def build_production_dataset(workbook: Path):
    """Reproduce the dataset-construction sequence used by main.py."""

    reader = WorkbookReader(workbook)
    detector = StructureDetector()
    structures = []
    validation_results = []

    for sheet_name in reader.sheet_names:
        structure = detector.detect(
            sheet_name=sheet_name,
            preview=reader.read_preview(sheet_name=sheet_name),
        )
        structures.append(structure)

    validator = DataValidator()

    for structure in structures:
        if structure.classification not in MEASUREMENT_CLASSIFICATIONS:
            continue

        if (
            structure.header_row is None
            or structure.data_start_row is None
        ):
            continue

        data = reader.read_data(
            sheet_name=structure.sheet_name,
            header_row=structure.header_row,
            data_start_row=structure.data_start_row,
        )

        validation_results.append(
            validator.validate(
                sheet_name=structure.sheet_name,
                data=data,
                date_column=structure.date_column,
                time_column=structure.time_column,
                timestamp_column=structure.timestamp_column,
            )
        )

    mapper = ParameterMapper()
    all_mappings = []

    for structure in structures:
        if structure.classification not in MEASUREMENT_CLASSIFICATIONS:
            continue

        if structure.header_row is None:
            continue

        raw = reader.read_raw(structure.sheet_name)
        columns = raw.iloc[structure.header_row].tolist()

        units = None
        if structure.unit_row is not None and structure.unit_row < len(raw):
            units = raw.iloc[structure.unit_row].tolist()

        all_mappings.extend(
            mapper.map_sheet(
                sheet_name=structure.sheet_name,
                columns=columns,
                unit_row=units,
            )
        )

    dataset = NormalizedDatasetBuilder(
        reader=reader,
        structures=structures,
        validation_results=validation_results,
        mappings=all_mappings,
    ).build()

    return dataset


def main():
    if not WORKBOOK.exists():
        raise FileNotFoundError(
            f"M1 test workbook not found: {WORKBOOK}"
        )

    assert _power_unit_conversion("active_power", "W") == (0.001, "kW")
    assert _power_unit_conversion("reactive_power", "var") == (0.001, "kVAR")
    assert _power_unit_conversion("apparent_power", "VA") == (0.001, "kVA")
    assert _power_unit_conversion("active_power", "kW") == (1.0, "kW")
    assert math.isnan(_power_unit_conversion("active_power", "unknown")[0])

    dataset = build_production_dataset(WORKBOOK)
    dataset_summary = dataset.summary()

    result = run_graph_generation(
        dataset=dataset,
        output_path=OUTPUT,
    )

    qa = run_graph_engine_qa(
        source_file=WORKBOOK,
        manifest_file=OUTPUT / "graph_manifest.json",
        output_path=OUTPUT / "graph_engine_qa.json",
    )

    summary = {
        "dataset_summary": dataset_summary,
        "graph_generation_status": result.overall_status,
        "graphs_generated": result.graph_count,
        "graphs_skipped": len(result.skipped_graphs),
        "graph_qa_status": qa.overall_status,
        "qa_checked": qa.checked_graph_count,
        "qa_passed": qa.passed_graph_count,
        "qa_failed": qa.failed_graph_count,
        "qa_warnings": qa.warning_graph_count,
        "qa_errors": qa.errors,
        "power_unit_conversion_checks": "PASS",
    }

    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "test_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("=" * 72)
    print("M1 GRAPH ENGINE TEST — PRODUCTION DATA PIPELINE")
    print("=" * 72)
    print(f"Detected parameters: {dataset_summary['parameter_count']}")
    print(f"Validated sheets   : {dataset_summary['sheet_count']}")
    print(f"Graph generation   : {result.overall_status}")
    print(f"Graphs generated   : {result.graph_count}")
    print(f"Graphs skipped     : {len(result.skipped_graphs)}")
    print(f"Graph QA           : {qa.overall_status}")
    print(f"QA checked         : {qa.checked_graph_count}")
    print(f"QA passed          : {qa.passed_graph_count}")
    print(f"QA failed          : {qa.failed_graph_count}")
    print(f"QA warnings        : {qa.warning_graph_count}")
    print(f"Output directory   : {OUTPUT}")
    print("=" * 72)

    if result.overall_status != "PASS" or qa.overall_status != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
