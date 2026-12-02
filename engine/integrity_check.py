from __future__ import annotations

r"""
Normalized Dataset Integrity Audit

Purpose
-------
Run the existing discovery/validation/mapping/normalization pipeline and
perform deeper integrity checks before analysis begins.

This module does NOT perform electrical interpretation. It verifies that the
normalized dataset faithfully represents the validated source workbook.

Run from the project root:

    python -m engine.integrity_check input\M1.xlsx

The script intentionally derives expected counts from the detected mappings;
it does not hard-code analyser-specific sheet names, column names, or counts.
"""

import json
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from engine.workbook_reader import WorkbookReader
from engine.structure_detector import StructureDetector
from engine.data_validator import DataValidator
from engine.parameter_mapper import ParameterMapper
from engine.normalized_data import NormalizedDatasetBuilder


@dataclass
class IntegrityCheck:
    name: str
    status: str
    detail: str


class IntegrityAuditor:
    """Deep integrity audit for the normalized dataset."""

    def __init__(self, input_file: Path) -> None:
        self.input_file = Path(input_file)
        self.checks: list[IntegrityCheck] = []
        self.reader = WorkbookReader(self.input_file)

    def add(self, name: str, status: str, detail: str) -> None:
        self.checks.append(
            IntegrityCheck(
                name=name,
                status=status,
                detail=detail,
            )
        )

    def run(self) -> dict[str, Any]:
        structures = self._detect_structures()
        validations = self._validate(structures)
        mappings = self._map(structures)

        dataset = NormalizedDatasetBuilder(
            reader=self.reader,
            structures=structures,
            validation_results=validations,
            mappings=mappings,
        ).build()

        self._check_global_counts(structures, mappings, dataset)
        self._check_mapping_resolution(structures, mappings, dataset)
        self._check_parameter_identity(dataset)
        self._check_series_integrity(dataset)
        self._check_timestamp_integrity(structures, validations, dataset)
        self._check_source_value_traceability(structures, mappings, dataset)
        self._check_harmonic_identity(dataset)

        passed = all(check.status == "PASS" for check in self.checks)

        result = {
            "input_file": str(self.input_file),
            "passed": passed,
            "checks": [asdict(check) for check in self.checks],
            "summary": {
                "check_count": len(self.checks),
                "passed": sum(
                    check.status == "PASS" for check in self.checks
                ),
                "failed": sum(
                    check.status == "FAIL" for check in self.checks
                ),
                "warnings": sum(
                    check.status == "WARNING" for check in self.checks
                ),
                "normalized_parameter_count": len(dataset.parameters),
                "timestamp_sheet_count": len(dataset.timestamps),
            },
        }

        return result

    # ------------------------------------------------------------------
    # PIPELINE
    # ------------------------------------------------------------------

    def _detect_structures(self) -> list[Any]:
        detector = StructureDetector()
        structures = []

        for sheet_name in self.reader.sheet_names:
            preview = self.reader.read_preview(sheet_name=sheet_name)
            structures.append(
                detector.detect(
                    sheet_name=sheet_name,
                    preview=preview,
                )
            )

        self.add(
            "structure_detection_completed",
            "PASS",
            f"Detected {len(structures)} worksheet structures.",
        )
        return structures

    def _validate(
        self,
        structures: list[Any],
    ) -> list[Any]:
        validator = DataValidator()
        results = []

        # Use the same validated interface as main.py. Validation is
        # intentionally performed on the detected data region rather than
        # on the raw worksheet.
        measurement_classifications = {
            "measurement_timeseries",
            "energy_timeseries",
            "harmonic_timeseries",
        }

        for structure in structures:
            if structure.classification not in measurement_classifications:
                continue

            if (
                structure.header_row is None
                or structure.data_start_row is None
            ):
                self.add(
                    "validation_structure_completeness",
                    "FAIL",
                    f"{structure.sheet_name}: missing header/data start row.",
                )
                continue

            data = self.reader.read_data(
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

            results.append(result)

        self.add(
            "validation_completed",
            "PASS",
            f"Validated {len(results)} worksheet results.",
        )
        return results

    def _map(
        self,
        structures: list[Any],
    ) -> list[Any]:
        mapper = ParameterMapper()
        mappings: list[Any] = []

        for structure in structures:
            if structure.classification not in {
                "measurement_timeseries",
                "energy_timeseries",
                "harmonic_timeseries",
            }:
                continue

            raw = self.reader.read_raw(structure.sheet_name)

            columns = raw.iloc[structure.header_row].tolist()

            units = None
            if (
                structure.unit_row is not None
                and structure.unit_row < len(raw)
            ):
                units = raw.iloc[structure.unit_row].tolist()

            sheet_mappings = mapper.map_sheet(
                sheet_name=structure.sheet_name,
                columns=columns,
                unit_row=units,
            )
            mappings.extend(sheet_mappings)

        self.add(
            "mapping_completed",
            "PASS",
            f"Generated {len(mappings)} mappings across measurement sheets.",
        )
        return mappings

    # ------------------------------------------------------------------
    # GLOBAL CHECKS
    # ------------------------------------------------------------------

    def _check_global_counts(
        self,
        structures: list[Any],
        mappings: list[Any],
        dataset: Any,
    ) -> None:
        expected = sum(
            1
            for mapping in mappings
            if mapping.status != "structural"
        )
        actual = len(dataset.parameters)

        if expected == actual:
            self.add(
                "mapping_to_normalized_count",
                "PASS",
                f"Expected {expected} non-structural mappings; "
                f"normalized {actual} parameters.",
            )
        else:
            self.add(
                "mapping_to_normalized_count",
                "FAIL",
                f"Expected {expected} non-structural mappings; "
                f"normalized {actual} parameters.",
            )

        sheet_counts: dict[str, int] = {}
        for mapping in mappings:
            if mapping.status == "structural":
                continue
            sheet_counts[mapping.source_sheet] = (
                sheet_counts.get(mapping.source_sheet, 0) + 1
            )

        normalized_sheet_counts: dict[str, int] = {}
        for descriptor in dataset.parameters.values():
            normalized_sheet_counts[descriptor.source_sheet] = (
                normalized_sheet_counts.get(
                    descriptor.source_sheet,
                    0,
                )
                + 1
            )

        if sheet_counts == normalized_sheet_counts:
            self.add(
                "per_sheet_parameter_counts",
                "PASS",
                f"Per-sheet counts reconcile: {sheet_counts}",
            )
        else:
            self.add(
                "per_sheet_parameter_counts",
                "FAIL",
                "Mapping and normalized per-sheet counts differ. "
                f"Mappings={sheet_counts}; "
                f"Normalized={normalized_sheet_counts}",
            )

    def _check_mapping_resolution(
        self,
        structures: list[Any],
        mappings: list[Any],
        dataset: Any,
    ) -> None:
        source_identity_counts: dict[tuple[str, str], int] = {}

        for mapping in mappings:
            if mapping.status == "structural":
                continue

            key = (
                mapping.source_sheet,
                mapping.source_column,
            )
            source_identity_counts[key] = (
                source_identity_counts.get(key, 0) + 1
            )

        collisions = [
            key
            for key, count in source_identity_counts.items()
            if count > 1
        ]

        if collisions:
            self.add(
                "source_sheet_column_mapping_uniqueness",
                "FAIL",
                f"Duplicate mapping identities found: {collisions[:10]}",
            )
        else:
            self.add(
                "source_sheet_column_mapping_uniqueness",
                "PASS",
                f"All {sum(source_identity_counts.values())} mapped "
                "source columns are unique by (sheet, source column).",
            )

        missing = []
        for mapping in mappings:
            if mapping.status == "structural":
                continue

            if mapping.source_sheet not in {
                descriptor.source_sheet
                for descriptor in dataset.parameters.values()
            }:
                missing.append(
                    f"{mapping.source_sheet}/{mapping.source_column}"
                )
                continue

            found = any(
                descriptor.source_sheet == mapping.source_sheet
                and descriptor.source_column == mapping.source_column
                for descriptor in dataset.parameters.values()
            )
            if not found:
                missing.append(
                    f"{mapping.source_sheet}/{mapping.source_column}"
                )

        if missing:
            self.add(
                "every_mapping_has_normalized_parameter",
                "FAIL",
                f"{len(missing)} mapped source columns have no normalized "
                f"parameter. Examples: {missing[:10]}",
            )
        else:
            self.add(
                "every_mapping_has_normalized_parameter",
                "PASS",
                "Every non-structural mapping has a corresponding normalized "
                "parameter.",
            )

    def _check_parameter_identity(self, dataset: Any) -> None:
        ids = list(dataset.parameters.keys())

        if len(ids) == len(set(ids)):
            self.add(
                "parameter_id_uniqueness",
                "PASS",
                f"{len(ids)} normalized parameter IDs are unique.",
            )
        else:
            self.add(
                "parameter_id_uniqueness",
                "FAIL",
                "Duplicate normalized parameter IDs detected.",
            )

        key_sets_match = (
            set(dataset.parameters.keys())
            == set(dataset.values.keys())
        )

        self.add(
            "parameter_value_key_integrity",
            "PASS" if key_sets_match else "FAIL",
            "Parameter metadata keys and value-series keys "
            + ("match." if key_sets_match else "do not match."),
        )

        missing_source_metadata = [
            descriptor.parameter_id
            for descriptor in dataset.parameters.values()
            if not descriptor.source_sheet
            or not descriptor.source_column
            or not descriptor.original_parameter
            or not descriptor.normalized_parameter
        ]

        self.add(
            "source_metadata_completeness",
            "PASS" if not missing_source_metadata else "FAIL",
            (
                "All normalized parameters retain source sheet, source column, "
                "original parameter and normalized parameter."
                if not missing_source_metadata
                else
                f"{len(missing_source_metadata)} parameters have incomplete "
                f"source metadata. Examples: {missing_source_metadata[:10]}"
            ),
        )

    # ------------------------------------------------------------------
    # SERIES CHECKS
    # ------------------------------------------------------------------

    def _check_series_integrity(self, dataset: Any) -> None:
        failures: list[str] = []

        for parameter_id, descriptor in dataset.parameters.items():
            series = dataset.values.get(parameter_id)

            if series is None:
                failures.append(
                    f"{parameter_id}: missing series"
                )
                continue

            if not isinstance(series.index, pd.DatetimeIndex):
                failures.append(
                    f"{parameter_id}: index is not DatetimeIndex"
                )
                continue

            if series.index.has_duplicates:
                failures.append(
                    f"{parameter_id}: duplicate timestamps"
                )

            if len(series) == 0:
                failures.append(
                    f"{parameter_id}: empty series"
                )

            if descriptor.valid_value_count != int(series.notna().sum()):
                failures.append(
                    f"{parameter_id}: valid_value_count mismatch"
                )

            if descriptor.missing_value_count != int(series.isna().sum()):
                failures.append(
                    f"{parameter_id}: missing_value_count mismatch"
                )

            if len(series) > 0:
                if (
                    descriptor.first_timestamp
                    != series.index.min().isoformat()
                ):
                    failures.append(
                        f"{parameter_id}: first_timestamp mismatch"
                    )

                if (
                    descriptor.last_timestamp
                    != series.index.max().isoformat()
                ):
                    failures.append(
                        f"{parameter_id}: last_timestamp mismatch"
                    )

        self.add(
            "series_integrity",
            "PASS" if not failures else "FAIL",
            (
                f"All {len(dataset.parameters)} normalized series have "
                "consistent metadata, DatetimeIndex and value counts."
                if not failures
                else
                f"{len(failures)} series integrity failures. "
                f"Examples: {failures[:10]}"
            ),
        )

    def _check_timestamp_integrity(
        self,
        structures: list[Any],
        validations: list[Any],
        dataset: Any,
    ) -> None:
        validation_by_sheet = {
            getattr(result, "sheet_name", ""): result
            for result in validations
        }

        failures: list[str] = []

        for sheet_name, timestamps in dataset.timestamps.items():
            if not isinstance(timestamps.index, pd.RangeIndex):
                # Timestamp storage is a Series; its own index is not the
                # electrical timestamp index, so this is informational only.
                pass

            parsed = pd.to_datetime(
                timestamps,
                errors="coerce",
                dayfirst=True,
            )

            if parsed.isna().any():
                failures.append(
                    f"{sheet_name}: {int(parsed.isna().sum())} invalid timestamps"
                )

            if parsed.duplicated().any():
                failures.append(
                    f"{sheet_name}: duplicate timestamps"
                )

            validation = validation_by_sheet.get(sheet_name)
            if validation is not None:
                expected_count = getattr(
                    validation,
                    "valid_timestamp_count",
                    None,
                )
                if (
                    expected_count is not None
                    and len(parsed) != int(expected_count)
                ):
                    failures.append(
                        f"{sheet_name}: timestamp count "
                        f"{len(parsed)} != validator "
                        f"{expected_count}"
                    )

        self.add(
            "timestamp_integrity",
            "PASS" if not failures else "FAIL",
            (
                "Normalized timestamp series reconcile with validation "
                "counts and contain no invalid/duplicate timestamps."
                if not failures
                else
                f"Timestamp integrity failures: {failures[:10]}"
            ),
        )

    # ------------------------------------------------------------------
    # SOURCE VALUE TRACEABILITY
    # ------------------------------------------------------------------

    def _check_source_value_traceability(
        self,
        structures: list[Any],
        mappings: list[Any],
        dataset: Any,
    ) -> None:
        """
        Deterministically compare first/middle/last source values for a
        sample of mapped columns on every measurement sheet.

        This catches column shifts and accidental value-series substitution.
        """

        failures: list[str] = []
        checked = 0

        mappings_by_sheet: dict[str, list[Any]] = {}
        for mapping in mappings:
            if mapping.status == "structural":
                continue
            mappings_by_sheet.setdefault(
                mapping.source_sheet,
                [],
            ).append(mapping)

        for sheet_name, sheet_mappings in mappings_by_sheet.items():
            structure = next(
                (
                    s
                    for s in structures
                    if s.sheet_name == sheet_name
                ),
                None,
            )
            if structure is None:
                continue

            data = self.reader.read_data(
                sheet_name=sheet_name,
                header_row=structure.header_row,
                data_start_row=structure.data_start_row,
            )

            # Deterministic sample: first, middle and last mapping.
            ordered = sorted(
                sheet_mappings,
                key=lambda m: str(m.source_column),
            )

            sample = ordered[:1]
            if len(ordered) > 1:
                sample.append(ordered[len(ordered) // 2])
            if len(ordered) > 2:
                sample.append(ordered[-1])

            for mapping in sample:
                parameter_id = self._find_parameter_id(
                    dataset,
                    mapping,
                )

                if parameter_id is None:
                    failures.append(
                        f"{sheet_name}/{mapping.source_column}: "
                        "normalized parameter not found"
                    )
                    continue

                normalized = dataset.values[parameter_id]

                source_values = pd.to_numeric(
                    data[mapping.source_column],
                    errors="coerce",
                )

                # The normalized builder intentionally removes rows with
                # invalid timestamps and de-duplicates timestamps. Therefore
                # source and normalized series must NOT be compared by raw
                # positional index. Align them by the validated timestamp.
                date_column = getattr(structure, "date_column", None)
                time_column = getattr(structure, "time_column", None)
                timestamp_column = getattr(
                    structure, "timestamp_column", None
                )

                if timestamp_column is not None:
                    source_timestamp = pd.to_datetime(
                        data[timestamp_column],
                        errors="coerce",
                        dayfirst=True,
                    )
                elif (
                    date_column is not None
                    and time_column is not None
                    and date_column in data.columns
                    and time_column in data.columns
                ):
                    combined = (
                        data[date_column].astype(str).str.strip()
                        + " "
                        + data[time_column].astype(str).str.strip()
                    )
                    source_timestamp = pd.to_datetime(
                        combined,
                        errors="coerce",
                        dayfirst=True,
                    )
                else:
                    failures.append(
                        f"{sheet_name}/{mapping.source_column}: "
                        "timestamp columns unavailable for traceability"
                    )
                    continue

                source_series = pd.Series(
                    source_values.to_numpy(),
                    index=source_timestamp,
                    name=mapping.source_column,
                )
                source_series = source_series.loc[
                    source_series.index.notna()
                ]
                source_series = source_series[
                    ~source_series.index.duplicated(keep="first")
                ]

                common_timestamps = source_series.index.intersection(
                    normalized.index
                )

                if len(common_timestamps) == 0:
                    failures.append(
                        f"{sheet_name}/{mapping.source_column}: "
                        "no common timestamps between source and normalized series"
                    )
                    continue

                # Deterministic first/middle/last timestamp samples.
                sample_positions = [
                    0,
                    len(common_timestamps) // 2,
                    len(common_timestamps) - 1,
                ]
                sample_timestamps = [
                    common_timestamps[position]
                    for position in dict.fromkeys(sample_positions)
                ]

                for timestamp_value in sample_timestamps:
                    source_value = source_series.loc[timestamp_value]
                    normalized_value = normalized.loc[timestamp_value]

                    if pd.isna(source_value) and pd.isna(normalized_value):
                        continue

                    if pd.isna(source_value) != pd.isna(normalized_value):
                        failures.append(
                            f"{sheet_name}/{mapping.source_column} "
                            f"timestamp {timestamp_value}: "
                            "source/normalized NaN mismatch"
                        )
                        continue

                    if not np.isclose(
                        float(source_value),
                        float(normalized_value),
                        rtol=1e-10,
                        atol=1e-12,
                    ):
                        failures.append(
                            f"{sheet_name}/{mapping.source_column} "
                            f"timestamp {timestamp_value}: "
                            f"source={source_value}, normalized={normalized_value}"
                        )

                    checked += 1

        self.add(
            "source_value_traceability",
            "PASS" if not failures else "FAIL",
            (
                f"Checked {checked} deterministic source-to-normalized "
                "values across measurement sheets."
                if not failures
                else
                f"{len(failures)} source-to-normalized mismatches. "
                f"Examples: {failures[:10]}"
            ),
        )

    # ------------------------------------------------------------------
    # HARMONIC IDENTITY
    # ------------------------------------------------------------------

    def _check_harmonic_identity(self, dataset: Any) -> None:
        """
        Verify that harmonic parameters retain an identifiable harmonic
        order in their source/original parameter identity.

        This does not assume a particular maximum harmonic order.
        """

        missing_order: list[str] = []
        harmonic_count = 0

        for descriptor in dataset.parameters.values():
            text = (
                f"{descriptor.original_parameter} "
                f"{descriptor.normalized_parameter}"
            )

            # H0, H1, H2 ... H50, etc.
            match = pd.Series([text]).str.extract(
                r"\bH(\d+)\b",
                expand=False,
            ).iloc[0]

            if pd.notna(match):
                harmonic_count += 1
                try:
                    order = int(match)
                    if order < 0:
                        missing_order.append(
                            descriptor.parameter_id
                        )
                except ValueError:
                    missing_order.append(
                        descriptor.parameter_id
                    )

        self.add(
            "harmonic_order_identity",
            "PASS" if not missing_order else "FAIL",
            (
                f"Verified harmonic-order identity for {harmonic_count} "
                "harmonic parameter series."
                if not missing_order
                else
                f"{len(missing_order)} harmonic series have invalid "
                f"harmonic-order identity. Examples: {missing_order[:10]}"
            ),
        )

    @staticmethod
    def _find_parameter_id(
        dataset: Any,
        mapping: Any,
    ) -> str | None:
        for parameter_id, descriptor in dataset.parameters.items():
            if (
                descriptor.source_sheet == mapping.source_sheet
                and descriptor.source_column == mapping.source_column
            ):
                return parameter_id
        return None

    @staticmethod
    def _duplicate_counts(values: dict[Any, Any]) -> dict[Any, int]:
        # Kept as a helper for clarity; source identities are checked
        # directly below because dict keys are already unique.
        counts: dict[Any, int] = {}
        for key in values:
            counts[key] = counts.get(key, 0) + 1
        return counts


def main() -> int:
    if len(sys.argv) != 2:
        print(
            "Usage:\n"
            "  python -m engine.integrity_check input\\M1.xlsx"
        )
        return 2

    input_file = Path(sys.argv[1])

    if not input_file.exists():
        print(f"ERROR: Input workbook not found: {input_file}")
        return 2

    auditor = IntegrityAuditor(input_file)
    result = auditor.run()

    print()
    print("=" * 72)
    print("NORMALIZED DATASET INTEGRITY AUDIT")
    print("=" * 72)

    for check in result["checks"]:
        print()
        print(f"[{check['status']}] {check['name']}")
        print(f"  {check['detail']}")

    print()
    print("-" * 72)
    print(
        "RESULT : "
        + ("PASS" if result["passed"] else "FAIL")
    )
    print("-" * 72)

    output_dir = Path("output")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "integrity_audit.json"
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(
            result,
            handle,
            indent=2,
            ensure_ascii=False,
        )

    print()
    print("Integrity audit report written to:")
    print(f"  {output_path}")

    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
