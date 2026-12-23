from __future__ import annotations

"""
M1 GRAPH ENGINE QA
==================

Independent verification of graph-generation output.

The QA module does not trust the graph engine's calculations to establish
whether a plotted series exists. It independently opens the original
workbook and verifies:

- referenced source worksheet exists;
- referenced source column exists;
- generated graph file exists and is non-empty;
- graph manifest contains no fabricated source series;
- graph series correspond to source columns;
- reported source sample counts are consistent;
- no graph references a missing source parameter.

The QA module intentionally does not judge engineering limits or conclusions.
"""

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any
import json

import pandas as pd


MODULE_NAME = "graph_engine_qa"
MODULE_VERSION = "1.2.0"


@dataclass
class GraphQAItem:
    graph_id: str
    file_check: str
    source_sheet_check: str
    source_column_check: str
    sample_count_check: str
    status: str
    errors: list[str]
    warnings: list[str]


@dataclass
class GraphQAResult:
    module: str
    module_version: str
    source_file: str
    manifest_file: str
    graph_count: int
    checked_graph_count: int
    passed_graph_count: int
    warning_graph_count: int
    failed_graph_count: int
    overall_status: str
    results: list[GraphQAItem]
    errors: list[str]
    warnings: list[str]


def _load_workbook_sheets(source_file: Path) -> dict[str, pd.DataFrame]:
    workbook = pd.ExcelFile(source_file)
    return {
        sheet: pd.read_excel(
            source_file,
            sheet_name=sheet,
            header=1,
        )
        for sheet in workbook.sheet_names
        if sheet != "Config Info"
    }


def run_graph_engine_qa(
    source_file: Path | str,
    manifest_file: Path | str,
    output_path: Path | str | None = None,
) -> GraphQAResult:
    source_file = Path(source_file)
    manifest_file = Path(manifest_file)

    errors: list[str] = []
    warnings: list[str] = []

    if not source_file.exists():
        result = GraphQAResult(
            module=MODULE_NAME,
            module_version=MODULE_VERSION,
            source_file=str(source_file),
            manifest_file=str(manifest_file),
            graph_count=0,
            checked_graph_count=0,
            passed_graph_count=0,
            warning_graph_count=0,
            failed_graph_count=1,
            overall_status="FAIL",
            results=[],
            errors=[f"Source workbook does not exist: {source_file}"],
            warnings=[],
        )
        if output_path:
            Path(output_path).write_text(
                json.dumps(asdict(result), indent=2),
                encoding="utf-8",
            )
        return result

    if not manifest_file.exists():
        result = GraphQAResult(
            module=MODULE_NAME,
            module_version=MODULE_VERSION,
            source_file=str(source_file),
            manifest_file=str(manifest_file),
            graph_count=0,
            checked_graph_count=0,
            passed_graph_count=0,
            warning_graph_count=0,
            failed_graph_count=1,
            overall_status="FAIL",
            results=[],
            errors=[f"Graph manifest does not exist: {manifest_file}"],
            warnings=[],
        )
        if output_path:
            Path(output_path).write_text(
                json.dumps(asdict(result), indent=2),
                encoding="utf-8",
            )
        return result

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    graphs = manifest.get("generated_graphs", [])

    try:
        sheets = _load_workbook_sheets(source_file)
    except Exception as exc:
        errors.append(f"Unable to read source workbook: {exc}")
        sheets = {}

    results: list[GraphQAItem] = []

    for graph in graphs:
        graph_id = str(graph.get("graph_id", ""))
        graph_errors: list[str] = []
        graph_warnings: list[str] = []

        graph_path = manifest_file.parent / str(graph.get("file_name", ""))

        file_check = "PASS"
        if not graph_path.exists():
            file_check = "FAIL"
            graph_errors.append(
                f"Graph file missing: {graph_path}"
            )
        elif graph_path.stat().st_size <= 0:
            file_check = "FAIL"
            graph_errors.append(
                f"Graph file is empty: {graph_path}"
            )

        source_sheet_check = "PASS"
        source_column_check = "PASS"
        sample_count_check = "PASS"

        alignment = graph.get("timestamp_alignment")
        if not isinstance(alignment, dict):
            graph_warnings.append("Timestamp alignment metadata is absent.")
        else:
            required_alignment_fields = {
                "series_count", "union_timestamp_count",
                "common_timestamp_count", "fully_aligned",
                "per_series_timestamp_counts",
            }
            missing_fields = required_alignment_fields.difference(alignment)
            if missing_fields:
                graph_errors.append(
                    "Timestamp alignment metadata is incomplete: "
                    + ", ".join(sorted(missing_fields))
                )
            counts = alignment.get("per_series_timestamp_counts", [])
            if len(counts) != len(graph.get("series", [])):
                graph_errors.append(
                    "Timestamp alignment series count does not match manifest series."
                )
            if alignment.get("common_timestamp_count", 0) > alignment.get("union_timestamp_count", 0):
                graph_errors.append(
                    "Common timestamp count exceeds union timestamp count."
                )

        for series in graph.get("series", []):
            source_unit = (series.get("unit") or "").strip().lower().replace(" ", "")
            plotted_unit = series.get("plotted_unit")
            parameter = str(series.get("normalized_parameter", ""))
            expected_units = {
                "active_power": {"w": "kW", "kw": "kW"},
                "reactive_power": {"var": "kVAR", "kvar": "kVAR"},
                "apparent_power": {"va": "kVA", "kva": "kVA"},
            }
            if parameter in expected_units and expected_units[parameter].get(source_unit) != plotted_unit:
                graph_errors.append(f"Invalid plotting-unit metadata for {parameter}: source={source_unit!r}, plotted={plotted_unit!r}")

            source_sheet = str(series.get("source_sheet", ""))
            source_column = str(series.get("source_column", ""))

            if source_sheet not in sheets:
                source_sheet_check = "FAIL"
                graph_errors.append(
                    f"Source sheet not found: {source_sheet!r}"
                )
                continue

            dataframe = sheets[source_sheet]

            if source_column not in dataframe.columns:
                source_column_check = "FAIL"
                graph_errors.append(
                    f"Source column not found in {source_sheet!r}: "
                    f"{source_column!r}"
                )
                continue

            source_values = pd.to_numeric(
                dataframe[source_column],
                errors="coerce",
            )

            source_valid_count = int(source_values.notna().sum())
            reported_count = int(
                series.get("valid_sample_count", -1)
            )

            if source_valid_count != reported_count:
                sample_count_check = "FAIL"
                graph_errors.append(
                    f"Sample-count mismatch for "
                    f"{source_sheet}/{source_column}: "
                    f"manifest={reported_count}, "
                    f"source={source_valid_count}"
                )

        if graph_id.startswith("voltage_thd"):
            connections = {s.get("connection") for s in graph.get("series", [])}
            if len(connections) > 1:
                graph_errors.append("Voltage THD graph mixes connection types.")

        status = (
            "FAIL"
            if graph_errors
            else "WARNING"
            if graph_warnings
            else "PASS"
        )

        results.append(
            GraphQAItem(
                graph_id=graph_id,
                file_check=file_check,
                source_sheet_check=source_sheet_check,
                source_column_check=source_column_check,
                sample_count_check=sample_count_check,
                status=status,
                errors=graph_errors,
                warnings=graph_warnings,
            )
        )

    for graph in graphs:
        if str(graph.get("graph_id", "")).startswith("voltage_thd"):
            connections = {s.get("connection") for s in graph.get("series", [])}
            if len(connections) > 1:
                errors.append(f"Voltage THD graph {graph.get('graph_id')} mixes connection types.")

    passed = sum(item.status == "PASS" for item in results)
    warnings_count = sum(item.status == "WARNING" for item in results)
    failed = sum(item.status == "FAIL" for item in results)

    if failed:
        overall_status = "FAIL"
    elif warnings_count:
        overall_status = "WARNING"
    elif results:
        overall_status = "PASS"
    else:
        overall_status = "FAIL"
        errors.append("No generated graphs were available for QA.")

    result = GraphQAResult(
        module=MODULE_NAME,
        module_version=MODULE_VERSION,
        source_file=str(source_file),
        manifest_file=str(manifest_file),
        graph_count=len(graphs),
        checked_graph_count=len(results),
        passed_graph_count=passed,
        warning_graph_count=warnings_count,
        failed_graph_count=failed,
        overall_status=overall_status,
        results=results,
        errors=errors,
        warnings=warnings,
    )

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(asdict(result), indent=2, default=str),
            encoding="utf-8",
        )

    return result
