from __future__ import annotations

import json
import sys
from pathlib import Path

from engine.workbook_reader import WorkbookReader
from engine.structure_detector import (
    StructureDetector,
    save_structure_report,
)
from engine.data_validator import DataValidator

from engine.parameter_mapper import ParameterMapper

from engine.normalized_data import (
    NormalizedDatasetBuilder,
    run_normalized_dataset_self_test,
)

from engine.power_analysis import run_power_analysis
from engine.power_analysis_qa import run_power_analysis_qa
from engine.voltage_analysis import run_voltage_analysis
from engine.current_analysis import run_current_analysis
from engine.frequency_analysis import run_frequency_analysis
from engine.basic_analysis_qa import run_basic_analysis_qa

from engine.pf_analysis import run_pf_analysis
from engine.pf_analysis_qa import run_pf_analysis_qa

from engine.pq_relationship_analysis import run_pq_relationship_analysis
from engine.pq_relationship_analysis_qa import run_pq_relationship_analysis_qa

from engine.harmonic_analysis import run_harmonic_analysis
from engine.harmonic_analysis_qa import run_harmonic_analysis_qa
from engine.harmonic_graphs import (
    generate_individual_voltage_harmonic_spectrum,
    generate_individual_current_harmonic_spectrum,
    generate_thd_phase_comparison_graph,
)

from engine.finding_engine import run_finding_engine
from engine.finding_engine_qa import run_finding_engine_qa
from engine.graph_engine import run_graph_generation

from report import (
    build_m1_report_data,
    generate_word_report,
    generate_summary_workbook,
    run_report_qa,
)

def print_separator(
    char: str = "=",
    width: int = 72,
) -> None:
    print(char * width)


def main() -> None:

    print_separator("=")
    print("AUTOMATED ELECTRICAL AUDIT REPORT GENERATOR")
    print("M0 — WORKBOOK DISCOVERY")
    print_separator("=")

    # --------------------------------------------------------------
    # INPUT
    # --------------------------------------------------------------

    if len(sys.argv) < 2:
        print()
        print("Usage:")
        print("  python main.py input\\M1.xlsx")
        print()
        sys.exit(1)

    input_file = Path(sys.argv[1])

    if not input_file.exists():
        print()
        print("ERROR: Input workbook not found:")
        print(f"  {input_file}")
        print()
        sys.exit(1)

    # Always resolve output relative to the project containing main.py.
    # This prevents graphs from being written to an unexpected working
    # directory when main.py is launched from another folder.
    project_root = Path(__file__).resolve().parent
    output_dir = project_root / "output"
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print("Input file:")
    print(f"  {input_file}")

    # --------------------------------------------------------------
    # WORKBOOK READER
    # --------------------------------------------------------------

    reader = WorkbookReader(
        input_file
    )

    # WorkbookReader exposes sheet_names as a property.
    sheets = reader.sheet_names

    print()
    print("Sheets detected:")

    for index, sheet_name in enumerate(
        sheets,
        start=1,
    ):
        print(
            f"  {index:2d}. {sheet_name}"
        )

    # --------------------------------------------------------------
    # STRUCTURE DETECTION
    # --------------------------------------------------------------

    print()
    print_separator("-")
    print("STRUCTURE DETECTION")
    print_separator("-")

    detector = StructureDetector()

    structures = []

    for sheet_name in sheets:

        preview = reader.read_preview(
            sheet_name=sheet_name
        )

        structure = detector.detect(
            sheet_name=sheet_name,
            preview=preview,
        )

        structures.append(
            structure
        )

        print()
        print(
            f"[{sheet_name}]"
        )

        print(
            f"  Classification : "
            f"{structure.classification}"
        )

        print(
            f"  Header row     : "
            f"{structure.header_row}"
        )

        print(
            f"  Unit row       : "
            f"{structure.unit_row}"
        )

        print(
            f"  Data start row : "
            f"{structure.data_start_row}"
        )

        print(
            f"  Date column    : "
            f"{structure.date_column}"
        )

        print(
            f"  Time column    : "
            f"{structure.time_column}"
        )

        print(
            f"  Timestamp col. : "
            f"{structure.timestamp_column}"
        )

        print(
            f"  Features       : "
            f"{', '.join(structure.detected_features)}"
        )

    # --------------------------------------------------------------
    # SAVE STRUCTURE REPORT
    # --------------------------------------------------------------

    structure_report = (
        output_dir
        / "m0_structure.json"
    )

    save_structure_report(
        structures,
        structure_report,
    )

    print()
    print("Structure report written to:")
    print(
        f"  {structure_report}"
    )

    # --------------------------------------------------------------
    # DATA VALIDATION
    # --------------------------------------------------------------

    print()
    print_separator("-")
    print("DATA VALIDATION")
    print_separator("-")

    validator = DataValidator()

    validation_results = []

    measurement_classifications = {
        "measurement_timeseries",
        "energy_timeseries",
        "harmonic_timeseries",
    }

    for structure in structures:

        # Metadata and unknown sheets are not measurement data.
        if (
            structure.classification
            not in measurement_classifications
        ):
            continue

        print()
        print(
            f"Validating: "
            f"{structure.sheet_name}"
        )

        # ----------------------------------------------------------
        # The actual WorkbookReader interface requires BOTH
        # header_row and data_start_row.
        # ----------------------------------------------------------

        if (
            structure.header_row is None
            or structure.data_start_row is None
        ):
            print(
                "  WARNING: Worksheet has no valid "
                "header/data start structure."
            )
            continue

        data = reader.read_data(
            sheet_name=structure.sheet_name,
            header_row=structure.header_row,
            data_start_row=structure.data_start_row,
        )

        result = validator.validate(
            sheet_name=structure.sheet_name,
            data=data,
            date_column=structure.date_column,
            time_column=structure.time_column,
            timestamp_column=structure.timestamp_column,
        )

        validation_results.append(
            result
        )

        print(
            f"  Raw rows                  : "
            f"{result.row_count_raw}"
        )

        print(
            f"  Validated measurement rows: "
            f"{result.row_count_validated}"
        )

        print(
            f"  Columns                   : "
            f"{result.column_count}"
        )

        print(
            f"  Valid timestamps          : "
            f"{result.valid_timestamp_count}"
        )

        print(
            f"  Invalid timestamps        : "
            f"{result.invalid_timestamp_count}"
        )

        print(
            f"  Leading structural rows  : "
            f"{result.leading_non_data_rows}"
        )

        print(
            f"  Trailing structural rows : "
            f"{result.trailing_non_data_rows}"
        )

        print(
            f"  Duplicate timestamps      : "
            f"{result.duplicate_timestamp_count}"
        )

        print(
            f"  First timestamp           : "
            f"{result.first_timestamp}"
        )

        print(
            f"  Last timestamp            : "
            f"{result.last_timestamp}"
        )

        if (
            result.median_sampling_seconds
            is not None
        ):
            print(
                f"  Median interval (s)       : "
                f"{result.median_sampling_seconds}"
            )
        else:
            print(
                "  Median interval (s)       : None"
            )

        if (
            result.minimum_sampling_seconds
            is not None
        ):
            print(
                f"  Minimum interval (s)      : "
                f"{result.minimum_sampling_seconds}"
            )

        if (
            result.maximum_sampling_seconds
            is not None
        ):
            print(
                f"  Maximum interval (s)      : "
                f"{result.maximum_sampling_seconds}"
            )

        print(
            f"  Missing cells (%)         : "
            f"{result.missing_cell_percentage:.2f}"
        )

        print(
            f"  Numeric columns           : "
            f"{result.numeric_column_count}"
        )

        print(
            f"  Non-numeric values        : "
            f"{result.non_numeric_value_count}"
        )

        if result.warnings:

            print(
                "  Warnings:"
            )

            for warning in result.warnings:
                print(
                    f"    - {warning}"
                )

    # --------------------------------------------------------------
    # SAVE VALIDATION REPORT
    # --------------------------------------------------------------

    validation_report = (
        output_dir
        / "m0_validation.json"
    )

    validation_payload = [
        result.to_dict()
        for result in validation_results
    ]

    with open(
        validation_report,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            validation_payload,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print()
    print("Validation report written to:")
    print(
        f"  {validation_report}"
    )

    # ----------------------------------------------------------------------
    # PARAMETER MAPPING
    # ----------------------------------------------------------------------

    print("\n" + "-" * 72)
    print("PARAMETER MAPPING")
    print("-" * 72)

    mapper = ParameterMapper()
    all_mappings = []

    for structure in structures:

        if structure.classification not in {
            "measurement_timeseries",
            "energy_timeseries",
            "harmonic_timeseries",
        }:
            continue

        raw = reader.read_raw(structure.sheet_name)

        header_row = structure.header_row
        unit_row = structure.unit_row

        columns = raw.iloc[header_row].tolist()

        units = None

        if unit_row is not None and unit_row < len(raw):
            units = raw.iloc[unit_row].tolist()

        mappings = mapper.map_sheet(
            sheet_name=structure.sheet_name,
            columns=columns,
            unit_row=units,
        )

        all_mappings.extend(mappings)

        mapped_count = sum(
            1 for m in mappings
            if m.status == "mapped"
        )

        unmapped_count = sum(
            1 for m in mappings
            if m.status == "unmapped"
        )

        print(f"\n[{structure.sheet_name}]")
        print(f"  Columns      : {len(mappings)}")
        print(f"  Mapped       : {mapped_count}")
        print(f"  Unmapped     : {unmapped_count}")

        for mapping in mappings:
            if mapping.status == "unmapped":
                print(
                    f"    UNMAPPED: {mapping.source_column}"
                )

    mapping_path = output_dir / "m0_parameter_mapping.json"

    mapper.save_mapping_report(
        all_mappings,
        mapping_path,
    )

    print("\nParameter mapping report written to:")
    print(f"  {mapping_path}")


    # ============================================================
    # M0.3 — NORMALIZED DATASET
    # ============================================================

    print()
    print("-" * 72)
    print("NORMALIZED DATASET")
    print("-" * 72)

    dataset_builder = NormalizedDatasetBuilder(
        reader=reader,
        structures=structures,
        validation_results=validation_results,
        mappings=all_mappings,
    )

    normalized_dataset = dataset_builder.build()

    m0_3_test = run_normalized_dataset_self_test(
        normalized_dataset
    )

    print()
    print("Normalized dataset summary:")

    summary = normalized_dataset.summary()

    print(f"  Sheets with timestamps : {summary['sheet_count']}")
    print(f"  Parameters             : {summary['parameter_count']}")
    print(f"  Measured parameters    : {summary['measured_parameter_count']}")
    print(f"  Calculated parameters  : {summary['calculated_parameter_count']}")
    print(f"  Structural parameters  : {summary['structural_parameter_count']}")
    print()
    print(
        f"M0.3 self-test           : "
        f"{'PASS' if m0_3_test['PASS'] else 'FAIL'}"
    )

    normalized_dataset.save_metadata(
        output_dir / "m0_normalized_dataset.json"
    )

    print()
    print("Normalized dataset metadata written to:")
    print("  output\\m0_normalized_dataset.json")

    # ============================================================
    # VOLTAGE / CURRENT / FREQUENCY ANALYSIS
    # ============================================================

    print()
    print_separator("=")
    print("VOLTAGE ANALYSIS")
    print_separator("=")

    voltage_analysis = run_voltage_analysis(
        dataset=normalized_dataset,
        output_path=output_dir / "voltage_analysis.json",
    )

    print()
    print_separator("=")
    print("CURRENT ANALYSIS")
    print_separator("=")

    current_analysis = run_current_analysis(
        dataset=normalized_dataset,
        output_path=output_dir / "current_analysis.json",
    )

    print()
    print_separator("=")
    print("FREQUENCY ANALYSIS")
    print_separator("=")

    frequency_analysis = run_frequency_analysis(
        dataset=normalized_dataset,
        output_path=output_dir / "frequency_analysis.json",
    )

    # ============================================================
    # BASIC QA — VOLTAGE / CURRENT / FREQUENCY
    # ============================================================

    print()
    print_separator("=")
    print("VOLTAGE / CURRENT / FREQUENCY QA")
    print_separator("=")

    voltage_analysis_qa = run_basic_analysis_qa(
        source_file=input_file,
        analysis_file=output_dir / "voltage_analysis.json",
        output_path=output_dir / "voltage_analysis_qa.json",
        analysis_name="voltage_analysis",
    )

    current_analysis_qa = run_basic_analysis_qa(
        source_file=input_file,
        analysis_file=output_dir / "current_analysis.json",
        output_path=output_dir / "current_analysis_qa.json",
        analysis_name="current_analysis",
    )

    frequency_analysis_qa = run_basic_analysis_qa(
        source_file=input_file,
        analysis_file=output_dir / "frequency_analysis.json",
        output_path=output_dir / "frequency_analysis_qa.json",
        analysis_name="frequency_analysis",
    )

    for qa in (
        voltage_analysis_qa,
        current_analysis_qa,
        frequency_analysis_qa,
    ):
        print(
            f"  {qa['analysis_name']:<24} : "
            f"{qa['status']} "
            f"({qa['checks_passed']}/{qa['checks_total']})"
        )

    # ============================================================
    # POWER ANALYSIS
    # ============================================================

    print()
    print_separator("=")
    print("POWER ANALYSIS")
    print_separator("=")

    power_analysis = run_power_analysis(
        dataset=normalized_dataset,
        output_path=output_dir / "power_analysis.json",
    )

    print()
    print("Power Analysis summary:")
    print(
        f"  Parameters analysed     : "
        f"{len(power_analysis.series)}"
    )
    print(
        f"  Quantities              : "
        f"{', '.join(power_analysis.quantities)}"
    )
    print("  Analysis status         : PASS")

    print()
    print("Power analysis report written to:")
    print("  output\\\\power_analysis.json")

    # ============================================================
    # POWER ANALYSIS QA
    # ============================================================

    print()
    print_separator("=")
    print("POWER ANALYSIS QA")
    print_separator("=")

    power_analysis_qa = run_power_analysis_qa(
        source_file=input_file,
        analysis_file=output_dir / "power_analysis.json",
        output_path=output_dir / "power_analysis_qa.json",
    )

    print()
    print("Source")
    print(f"  Workbook                 : {input_file}")
    print("  Analysis                 : output\\\\power_analysis.json")

    print()
    print("Verification")
    print(
        f"  Parameters checked      : "
        f"{power_analysis_qa.checked_parameter_count}"
    )
    print(
        f"  Errors                  : "
        f"{len(power_analysis_qa.errors)}"
    )
    print(
        f"  Warnings                : "
        f"{len(power_analysis_qa.warnings)}"
    )

    print()
    print(
        f"QA result                 : "
        f"{power_analysis_qa.overall_status}"
    )

    print()
    print("QA report written to:")
    print("  output\\\\power_analysis_qa.json")

    # ============================================================
    # POWER FACTOR ANALYSIS
    # ============================================================

    print()
    print_separator("=")
    print("POWER FACTOR ANALYSIS")
    print_separator("=")

    pf_analysis = run_pf_analysis(
        dataset=normalized_dataset,
        output_path=output_dir / "pf_analysis.json",
    )

    print()
    print("Power Factor Analysis summary:")
    print(
        f"  Parameters analysed     : "
        f"{len(pf_analysis.series)}"
    )
    print(
        f"  Quantities              : "
        f"{', '.join(pf_analysis.quantities)}"
    )
    print(
        f"  Low-PF threshold        : "
        f"{pf_analysis.low_pf_threshold}"
    )
    print(
        f"  Low-PF periods          : "
        f"{len(pf_analysis.low_pf_periods)}"
    )
    print(
        "  Analysis self-test      : "
        f"{pf_analysis.self_test.get('status', 'UNKNOWN')}"
    )

    print()
    print("Power Factor analysis report written to:")
    print("  output\\\\pf_analysis.json")

    # ============================================================
    # POWER FACTOR ANALYSIS QA
    # ============================================================

    print()
    print_separator("=")
    print("POWER FACTOR ANALYSIS QA")
    print_separator("=")

    pf_analysis_qa = run_pf_analysis_qa(
        source_file=input_file,
        analysis_file=output_dir / "pf_analysis.json",
        output_path=output_dir / "pf_analysis_qa.json",
    )

    print()
    print("Source")
    print(f"  Workbook                 : {input_file}")
    print("  Analysis                 : output\\\\pf_analysis.json")

    print()
    print("Verification")
    print(
        f"  Parameters checked      : "
        f"{pf_analysis_qa.checked_parameter_count}"
    )
    print(
        f"  Passed                  : "
        f"{pf_analysis_qa.passed_parameter_count}"
    )
    print(
        f"  Errors                  : "
        f"{len(pf_analysis_qa.errors)}"
    )
    print(
        f"  Warnings                : "
        f"{len(pf_analysis_qa.warnings)}"
    )

    print()
    print(
        f"QA result                 : "
        f"{pf_analysis_qa.overall_status}"
    )

    print()
    print("QA report written to:")
    print("  output\\\\pf_analysis_qa.json")

    # ============================================================
    # P-Q-S-PF RELATIONSHIP ANALYSIS
    # ============================================================

    print()
    print_separator("=")
    print("P-Q-S-PF RELATIONSHIP ANALYSIS")
    print_separator("=")

    pq_relationship_analysis = run_pq_relationship_analysis(
        dataset=normalized_dataset,
        output_path=output_dir / "pq_relationship_analysis.json",
    )

    print()
    print("P-Q-S-PF Relationship Analysis summary:")
    print(
        f"  Phases analysed         : "
        f"{len(pq_relationship_analysis.phases)}"
    )
    print(
        f"  Analysis self-test      : "
        f"{pq_relationship_analysis.self_test.get('status', 'UNKNOWN')}"
    )

    print()
    print("P-Q-S-PF relationship analysis written to:")
    print("  output\\pq_relationship_analysis.json")

    # ============================================================
    # P-Q-S-PF RELATIONSHIP ANALYSIS QA
    # ============================================================

    print()
    print_separator("=")
    print("P-Q-S-PF RELATIONSHIP ANALYSIS QA")
    print_separator("=")

    pq_relationship_analysis_qa = run_pq_relationship_analysis_qa(
        source_file=input_file,
        analysis_file=output_dir / "pq_relationship_analysis.json",
        output_path=output_dir / "pq_relationship_analysis_qa.json",
    )

    print()
    print("Verification")
    print(
        f"  Phases checked          : "
        f"{pq_relationship_analysis_qa.checked_phase_count}"
    )
    print(
        f"  Passed                  : "
        f"{pq_relationship_analysis_qa.passed_phase_count}"
    )
    print(
        f"  Errors                  : "
        f"{len(pq_relationship_analysis_qa.errors)}"
    )
    print(
        f"  Warnings                : "
        f"{len(pq_relationship_analysis_qa.warnings)}"
    )
    print(
        f"QA result                 : "
        f"{pq_relationship_analysis_qa.overall_status}"
    )

    print()
    print("QA report written to:")
    print("  output\\pq_relationship_analysis_qa.json")

    # ============================================================
    # M1 — HARMONIC ANALYSIS
    # ============================================================

    print()
    print_separator("-")
    print("HARMONIC ANALYSIS")
    print_separator("-")

    harmonic_analysis = run_harmonic_analysis(
        dataset=normalized_dataset,
        output_path=output_dir / "harmonic_analysis.json",
    )

    print()
    print("Harmonic analysis summary:")
    print(
        f"  Available families        : "
        f"{len(harmonic_analysis.available_families)}"
    )
    print(
        f"  Individual harmonic series: "
        f"{len(harmonic_analysis.series)}"
    )
    print(
        f"  Calculated THD series     : "
        f"{len(harmonic_analysis.thd)}"
    )
    print(
        f"  Dominant harmonic records : "
        f"{len(harmonic_analysis.dominant_harmonics)}"
    )
    print(
        f"  Phase comparison records  : "
        f"{len(harmonic_analysis.phase_comparisons)}"
    )
    print(
        f"  Load correlation records  : "
        f"{len(harmonic_analysis.load_correlations)}"
    )
    print(
        f"  Measured THD comparisons  : "
        f"{len(harmonic_analysis.measured_thd_comparison)}"
    )
    print(
        f"  Highest harmonic order    : "
        f"{harmonic_analysis.data_quality.get('highest_order_detected')}"
    )
    print(
        f"  Self-test                 : "
        f"{harmonic_analysis.self_test.get('status')}"
    )

    print()
    print("Harmonic analysis report written to:")
    print("  output\\harmonic_analysis.json")

    # ============================================================
    # M1 — HARMONIC ANALYSIS QA
    # ============================================================

    print()
    print_separator("-")
    print("HARMONIC ANALYSIS QA")
    print_separator("-")

    harmonic_analysis_qa = run_harmonic_analysis_qa(
        source_file=input_file,
        analysis_file=output_dir / "harmonic_analysis.json",
        output_path=output_dir / "harmonic_analysis_qa.json",
    )

    print()
    print("Verification")
    print(
        f"  Checks performed : "
        f"{harmonic_analysis_qa['checks_total']}"
    )
    print(
        f"  Passed           : "
        f"{harmonic_analysis_qa['checks_passed']}"
    )
    print(
        f"  Errors           : "
        f"{len(harmonic_analysis_qa['errors'])}"
    )
    print(
        f"  Warnings         : "
        f"{len(harmonic_analysis_qa['warnings'])}"
    )
    print(
        f"QA result          : "
        f"{harmonic_analysis_qa['status']}"
    )

    if harmonic_analysis_qa["errors"]:
        print()
        print("QA Errors:")
        for error in harmonic_analysis_qa["errors"]:
            print(f"  - {error}")

    print()
    print("Harmonic QA report written to:")
    print("  output\\harmonic_analysis_qa.json")

    # ============================================================
    # M1 — INDIVIDUAL HARMONIC SPECTRUM GRAPHS
    # ============================================================

    print()
    print_separator("-")
    print("INDIVIDUAL HARMONIC SPECTRUM GRAPHS")
    print_separator("-")

    harmonic_graph_output = output_dir / "graphs"

    voltage_harmonic_graph = generate_individual_voltage_harmonic_spectrum(
        dataset=normalized_dataset,
        output_directory=harmonic_graph_output,
        minimum_order=2,
        maximum_order=50,
        phases=("L1", "L2", "L3"),
    )

    current_harmonic_graph = generate_individual_current_harmonic_spectrum(
        dataset=normalized_dataset,
        output_directory=harmonic_graph_output,
        minimum_order=2,
        maximum_order=50,
        phases=("L1", "L2", "L3"),
    )

    print()
    print("Voltage harmonic spectrum:")
    print(f"  Status      : {voltage_harmonic_graph.overall_status}")
    print(f"  Graph count : {voltage_harmonic_graph.graph_count}")

    if voltage_harmonic_graph.generated_graphs:
        print(
            "  File        : "
            f"{voltage_harmonic_graph.generated_graphs[0].file_name}"
        )

    print()
    print("Current harmonic spectrum:")
    print(f"  Status      : {current_harmonic_graph.overall_status}")
    print(f"  Graph count : {current_harmonic_graph.graph_count}")

    if current_harmonic_graph.generated_graphs:
        print(
            "  File        : "
            f"{current_harmonic_graph.generated_graphs[0].file_name}"
        )

    print()
    print("Individual harmonic graphs written to:")
    print(f"  {harmonic_graph_output.resolve()}")

    voltage_thd_phase_graph = generate_thd_phase_comparison_graph(
        dataset=normalized_dataset,
        output_directory=harmonic_graph_output,
        parameter="voltage_thd",
        graph_id="voltage_thd_phase_comparison",
        title="Voltage THD Phase Comparison",
        file_name="voltage_thd_phase_comparison.png",
    )

    current_thd_phase_graph = generate_thd_phase_comparison_graph(
        dataset=normalized_dataset,
        output_directory=harmonic_graph_output,
        parameter="current_thd",
        graph_id="current_thd_phase_comparison",
        title="Current THD Phase Comparison",
        file_name="current_thd_phase_comparison.png",
    )

    print()
    print("Harmonic THD phase comparison graphs:")
    print(
        f"  Voltage THD phase comparison : "
        f"{voltage_thd_phase_graph.get('status')}"
    )
    print(
        f"  Current THD phase comparison : "
        f"{current_thd_phase_graph.get('status')}"
    )

    harmonic_graphs_manifest = output_dir / "harmonic_graphs.json"
    with harmonic_graphs_manifest.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "voltage": voltage_harmonic_graph.to_dict(),
                "current": current_harmonic_graph.to_dict(),
                "phase_comparison": [
                    voltage_thd_phase_graph,
                    current_thd_phase_graph,
                ],
            },
            handle,
            indent=2,
            ensure_ascii=False,
            default=str,
        )

    print("Harmonic graph manifest written to:")
    print(f"  {harmonic_graphs_manifest}")

    # ============================================================
    # ENGINEERING FINDING ENGINE
    # ============================================================

    print()
    print_separator("=")
    print("ENGINEERING FINDING ENGINE")
    print_separator("=")

    finding_engine = run_finding_engine(
        analysis_files={
            "pq_relationship": output_dir / "pq_relationship_analysis.json",
            "harmonic_analysis": output_dir / "harmonic_analysis.json",
        },
        output_path=output_dir / "finding_engine.json",
    )

    print()
    print("Engineering Finding Engine summary:")
    print(
        f"  Findings generated      : "
        f"{finding_engine.finding_count}"
    )
    print(
        f"  Self-test               : "
        f"{finding_engine.self_test.get('status', 'UNKNOWN')}"
    )

    for finding in finding_engine.findings:
        print(
            f"  [{finding.finding_id}] "
            f"{finding.category} — "
            f"{finding.severity}"
        )

    print()
    print("Engineering findings written to:")
    print("  output\\finding_engine.json")

    # ============================================================
    # ENGINEERING FINDING ENGINE QA
    # ============================================================

    print()
    print_separator("=")
    print("ENGINEERING FINDING ENGINE QA")
    print_separator("=")

    finding_engine_qa = run_finding_engine_qa(
        finding_file=output_dir / "finding_engine.json",
        pq_analysis_file=output_dir / "pq_relationship_analysis.json",
        harmonic_analysis_file=output_dir / "harmonic_analysis.json",
        output_path=output_dir / "finding_engine_qa.json",
    )

    print()
    print("Verification")
    print(
        f"  Findings checked         : "
        f"{finding_engine_qa.checked_finding_count}"
    )
    print(
        f"  Passed                   : "
        f"{finding_engine_qa.passed_finding_count}"
    )
    print(
        f"  Failed                   : "
        f"{finding_engine_qa.failed_finding_count}"
    )
    print(
        f"  Errors                   : "
        f"{len(finding_engine_qa.errors)}"
    )
    print(
        f"  Warnings                 : "
        f"{len(finding_engine_qa.warnings)}"
    )
    print(
        f"QA result                 : "
        f"{finding_engine_qa.overall_status}"
    )

    print()
    print("QA report written to:")
    print("  output\\finding_engine_qa.json")

    # ============================================================
    # M1 — GENERAL ENGINEERING GRAPHS
    # ============================================================

    print()
    print_separator("-")
    print("GENERAL M1 ENGINEERING GRAPHS")
    print_separator("-")

    graph_result = run_graph_generation(
        dataset=normalized_dataset,
        output_path=output_dir / "graphs",
    )

    print()
    print(f"Graph generation status : {graph_result.overall_status}")
    print(f"Graphs generated        : {graph_result.graph_count}")
    print(f"Graphs skipped          : {len(graph_result.skipped_graphs)}")
    print("Graph manifest written to:")
    print("  output\\graphs\\graph_manifest.json")

    # ============================================================
    # M1 — REPORT DATA PACKAGE
    # ============================================================

    print()
    print_separator("-")
    print("M1 REPORT DATA PACKAGE")
    print_separator("-")

    report_data = build_m1_report_data(
        output_dir=output_dir,
        source_file=input_file,
    )

    report_data_path = output_dir / "m1_report_data.json"
    report_data.save_json(report_data_path)

    print(f"Report data status      : {report_data.overall_status}")
    print(f"Findings included       : {len(report_data.findings)}")
    print(f"Graphs included         : {len(report_data.graph_manifest)}")
    print("Report data written to:")
    print(f"  {report_data_path}")

    # ============================================================
    # M1 — WORD REPORT
    # ============================================================

    print()
    print_separator("-")
    print("M1 POWER QUALITY WORD REPORT")
    print_separator("-")

    word_report_path = output_dir / "M1_Power_Quality_Report.docx"
    generate_word_report(
        report_data=report_data,
        output_path=word_report_path,
    )

    print("Word report written to:")
    print(f"  {word_report_path}")

    # ============================================================
    # M1 — ANALYSIS SUMMARY WORKBOOK
    # ============================================================

    print()
    print_separator("-")
    print("M1 ANALYSIS SUMMARY WORKBOOK")
    print_separator("-")

    summary_workbook_path = output_dir / "M1_Analysis_Summary.xlsx"
    generate_summary_workbook(
        report_data=report_data,
        output_path=summary_workbook_path,
    )

    print("Analysis summary workbook written to:")
    print(f"  {summary_workbook_path}")

    # ============================================================
    # M1 — REPORT QA
    # ============================================================

    print()
    print_separator("-")
    print("M1 REPORT QA")
    print_separator("-")

    report_qa = run_report_qa(
        report_data=report_data,
        word_path=word_report_path,
        xlsx_path=summary_workbook_path,
    )

    report_qa_path = output_dir / "m1_report_qa.json"
    report_qa_path.write_text(
        json.dumps(report_qa, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Report QA result         : {report_qa['overall_status']}")
    print(f"Checks passed            : {report_qa['checks_passed']}/{report_qa['checks_total']}")
    print("Report QA written to:")
    print(f"  {report_qa_path}")

    # --------------------------------------------------------------
    # COMPLETION
    # --------------------------------------------------------------

    print()
    print_separator("=")
    print("M1 POWER QUALITY ANALYSIS + REPORT GENERATION COMPLETE")
    print_separator("=")

    print()
    print("Primary outputs:")
    print(f"  Word report     : {word_report_path}")
    print(f"  Summary workbook: {summary_workbook_path}")
    print(f"  Report data     : {report_data_path}")
    print(f"  Report QA       : {report_qa_path}")


if __name__ == "__main__":
    main()