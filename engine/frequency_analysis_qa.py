from __future__ import annotations

"""
Frequency Analysis QA

Independent verification of frequency_analysis.json
against the original analyser workbook.

The QA module intentionally does NOT use the calculations from
frequency_analysis.py as its source of truth.

It independently:
1. reads the original Recording sheet,
2. detects the frequency measurement column,
3. builds the timestamp series,
4. recalculates all statistics,
5. reads frequency_analysis.json,
6. compares source-derived results with the analysis output.

This module verifies calculation and traceability integrity only.

It does NOT:
- apply frequency limits,
- determine compliance,
- determine abnormality,
- infer causes,
- infer equipment impact,
- make recommendations.
"""

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Optional
import json
import math

import numpy as np
import pandas as pd


# ============================================================
# DATA MODEL
# ============================================================


@dataclass
class QAIssue:
    severity: str
    parameter_id: Optional[str]
    field: Optional[str]
    expected: Any
    actual: Any
    message: str


@dataclass
class FrequencyAnalysisQA:
    source_file: str
    analysis_file: str

    parameters_checked: int
    errors: int
    warnings: int

    issues: list[QAIssue]

    result: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_file": self.source_file,
            "analysis_file": self.analysis_file,
            "verification": {
                "parameters_checked": self.parameters_checked,
                "errors": self.errors,
                "warnings": self.warnings,
            },
            "issues": [
                asdict(issue)
                for issue in self.issues
            ],
            "result": self.result,
        }

    def save(
        self,
        output_path: Path | str,
    ) -> None:

        output_path = Path(output_path)
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with output_path.open(
            "w",
            encoding="utf-8",
        ) as handle:

            json.dump(
                self.to_dict(),
                handle,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )


# ============================================================
# HELPERS
# ============================================================


def _normalise_text(value: Any) -> str:
    if value is None:
        return ""

    if isinstance(value, float) and math.isnan(value):
        return ""

    return str(value).strip()


def _values_equal(
    expected: Any,
    actual: Any,
    tolerance: float = 1e-9,
) -> bool:

    if expected is None or actual is None:
        return (
            expected is None
            and actual is None
        )

    if isinstance(expected, str) or isinstance(actual, str):
        return (
            str(expected)
            == str(actual)
        )

    try:
        expected_float = float(expected)
        actual_float = float(actual)

        if (
            math.isnan(expected_float)
            and math.isnan(actual_float)
        ):
            return True

        return math.isclose(
            expected_float,
            actual_float,
            rel_tol=tolerance,
            abs_tol=tolerance,
        )

    except (
        TypeError,
        ValueError,
    ):
        return expected == actual


def _parse_timestamp_series(
    raw: pd.DataFrame,
    date_column: str,
    time_column: str,
) -> pd.Series:

    date_values = raw[date_column]
    time_values = raw[time_column]

    combined = (
        date_values.astype(str).str.strip()
        + " "
        + time_values.astype(str).str.strip()
    )

    timestamps = pd.to_datetime(
        combined,
        errors="coerce",
        dayfirst=True,
    )

    valid = timestamps.notna()

    timestamps = timestamps.loc[
        valid
    ]

    timestamps = timestamps[
        ~timestamps.duplicated()
    ]

    return timestamps.reset_index(
        drop=True
    )


def _detect_header_row(
    raw_preview: pd.DataFrame,
) -> int:

    for index, row in raw_preview.iterrows():

        values = [
            _normalise_text(value)
            for value in row.tolist()
        ]

        if (
            "Date:" in values
            and "Time:" in values
        ):
            return int(index)

    raise ValueError(
        "Could not detect the Recording "
        "header row containing Date: and Time:."
    )


def _detect_frequency_column(
    raw: pd.DataFrame,
    header_row: int,
) -> str:

    headers = [
        _normalise_text(value)
        for value in raw.iloc[
            header_row
        ].tolist()
    ]

    candidates = [
        header
        for header in headers
        if header.lower() == "hz"
    ]

    if len(candidates) == 1:
        return candidates[0]

    if len(candidates) == 0:
        raise ValueError(
            "Could not identify the frequency "
            "measurement column 'Hz' in the "
            "Recording sheet."
        )

    raise ValueError(
        "Multiple frequency columns named "
        "'Hz' were detected."
    )


def _independent_statistics(
    raw: pd.DataFrame,
    header_row: int,
    frequency_column: str,
) -> dict[str, Any]:

    data = raw.iloc[
        header_row + 1:
    ].copy()

    data.columns = [
        _normalise_text(value)
        for value in raw.iloc[
            header_row
        ].tolist()
    ]

    timestamps = _parse_timestamp_series(
        data,
        "Date:",
        "Time:",
    )

    # Rebuild data using the same valid timestamp
    # positions so values and timestamps remain aligned.
    timestamp_raw = (
        pd.to_datetime(
            data["Date:"].astype(str).str.strip()
            + " "
            + data["Time:"].astype(str).str.strip(),
            errors="coerce",
            dayfirst=True,
        )
    )

    valid_timestamp_mask = (
        timestamp_raw.notna()
    )

    filtered_data = data.loc[
        valid_timestamp_mask
    ].copy()

    filtered_timestamps = timestamp_raw.loc[
        valid_timestamp_mask
    ]

    duplicate_mask = (
        filtered_timestamps.duplicated()
    )

    filtered_data = filtered_data.loc[
        ~duplicate_mask
    ].copy()

    filtered_timestamps = (
        filtered_timestamps.loc[
            ~duplicate_mask
        ]
    )

    filtered_data.index = (
        filtered_timestamps
    )

    values = pd.to_numeric(
        filtered_data[
            frequency_column
        ],
        errors="coerce",
    )

    total_samples = int(
        len(values)
    )

    valid = values.dropna()

    valid_samples = int(
        len(valid)
    )

    missing_samples = (
        total_samples
        - valid_samples
    )

    result = {
        "total_samples": total_samples,
        "valid_samples": valid_samples,
        "missing_samples": missing_samples,
        "minimum": None,
        "maximum": None,
        "mean": None,
        "median": None,
        "standard_deviation": None,
        "percentile_5": None,
        "percentile_25": None,
        "percentile_75": None,
        "percentile_95": None,
        "percentile_99": None,
        "time_of_minimum": None,
        "time_of_maximum": None,
        "first_value": None,
        "last_value": None,
        "first_timestamp": None,
        "last_timestamp": None,
        "duration_seconds": None,
        "median_sampling_seconds": None,
        "minimum_sampling_seconds": None,
        "maximum_sampling_seconds": None,
    }

    if valid_samples == 0:
        return result

    numeric_values = valid.to_numpy(
        dtype=float
    )

    result["minimum"] = float(
        np.min(numeric_values)
    )

    result["maximum"] = float(
        np.max(numeric_values)
    )

    result["mean"] = float(
        np.mean(numeric_values)
    )

    result["median"] = float(
        np.median(numeric_values)
    )

    result["standard_deviation"] = float(
        np.std(
            numeric_values,
            ddof=0,
        )
    )

    percentiles = np.percentile(
        numeric_values,
        [
            5,
            25,
            75,
            95,
            99,
        ],
    )

    result["percentile_5"] = float(
        percentiles[0]
    )

    result["percentile_25"] = float(
        percentiles[1]
    )

    result["percentile_75"] = float(
        percentiles[2]
    )

    result["percentile_95"] = float(
        percentiles[3]
    )

    result["percentile_99"] = float(
        percentiles[4]
    )

    minimum_position = int(
        np.argmin(numeric_values)
    )

    maximum_position = int(
        np.argmax(numeric_values)
    )

    minimum_timestamp = (
        valid.index[
            minimum_position
        ]
    )

    maximum_timestamp = (
        valid.index[
            maximum_position
        ]
    )

    first_timestamp = valid.index[0]
    last_timestamp = valid.index[-1]

    result["time_of_minimum"] = (
        minimum_timestamp.isoformat()
    )

    result["time_of_maximum"] = (
        maximum_timestamp.isoformat()
    )

    result["first_value"] = float(
        valid.iloc[0]
    )

    result["last_value"] = float(
        valid.iloc[-1]
    )

    result["first_timestamp"] = (
        first_timestamp.isoformat()
    )

    result["last_timestamp"] = (
        last_timestamp.isoformat()
    )

    result["duration_seconds"] = float(
        (
            last_timestamp
            - first_timestamp
        ).total_seconds()
    )

    sampling_seconds = (
        pd.Series(
            valid.index
        )
        .sort_values()
        .diff()
        .dt.total_seconds()
        .dropna()
    )

    if len(sampling_seconds) > 0:

        result[
            "median_sampling_seconds"
        ] = float(
            sampling_seconds.median()
        )

        result[
            "minimum_sampling_seconds"
        ] = float(
            sampling_seconds.min()
        )

        result[
            "maximum_sampling_seconds"
        ] = float(
            sampling_seconds.max()
        )

    return result


# ============================================================
# QA ENGINE
# ============================================================


class FrequencyAnalysisQAEngine:

    def __init__(
        self,
        source_file: Path | str,
        analysis_file: Path | str,
    ) -> None:

        self.source_file = Path(
            source_file
        )

        self.analysis_file = Path(
            analysis_file
        )

        self.issues: list[
            QAIssue
        ] = []

    def add_issue(
        self,
        severity: str,
        parameter_id: Optional[str],
        field: Optional[str],
        expected: Any,
        actual: Any,
        message: str,
    ) -> None:

        self.issues.append(
            QAIssue(
                severity=severity,
                parameter_id=parameter_id,
                field=field,
                expected=expected,
                actual=actual,
                message=message,
            )
        )

    # --------------------------------------------------------
    # RUN
    # --------------------------------------------------------

    def run(self) -> FrequencyAnalysisQA:

        if not self.source_file.exists():
            raise FileNotFoundError(
                f"Source workbook not found: "
                f"{self.source_file}"
            )

        if not self.analysis_file.exists():
            raise FileNotFoundError(
                f"Frequency analysis file not found: "
                f"{self.analysis_file}"
            )

        with self.analysis_file.open(
            "r",
            encoding="utf-8",
        ) as handle:

            analysis = json.load(
                handle
            )

        with pd.ExcelFile(
            self.source_file
        ) as excel_file:

            if "Recording" not in (
                excel_file.sheet_names
            ):
                raise ValueError(
                    "Recording sheet was not "
                    "found in source workbook."
                )

            raw_preview = pd.read_excel(
                excel_file,
                sheet_name="Recording",
                header=None,
                nrows=12,
            )

            header_row = (
                _detect_header_row(
                    raw_preview
                )
            )

            raw = pd.read_excel(
                excel_file,
                sheet_name="Recording",
                header=None,
            )

        frequency_column = (
            _detect_frequency_column(
                raw,
                header_row,
            )
        )

        independent = (
            _independent_statistics(
                raw,
                header_row,
                frequency_column,
            )
        )

        results = analysis.get(
            "series_results",
            [],
        )

        if len(results) != 1:

            self.add_issue(
                severity="ERROR",
                parameter_id=None,
                field="series_results",
                expected=1,
                actual=len(results),
                message=(
                    "Expected exactly one "
                    "frequency parameter in "
                    "the current source workbook."
                ),
            )

        parameters_checked = 0

        for result in results:

            parameters_checked += 1

            parameter_id = result.get(
                "parameter_id"
            )

            source_sheet = result.get(
                "source_sheet"
            )

            source_column = result.get(
                "source_column"
            )

            if source_sheet != "Recording":

                self.add_issue(
                    "ERROR",
                    parameter_id,
                    "source_sheet",
                    "Recording",
                    source_sheet,
                    "Frequency parameter has "
                    "incorrect source sheet.",
                )

            if source_column != frequency_column:

                self.add_issue(
                    "ERROR",
                    parameter_id,
                    "source_column",
                    frequency_column,
                    source_column,
                    "Frequency parameter has "
                    "incorrect source column.",
                )

            fields = [
                "total_samples",
                "valid_samples",
                "missing_samples",
                "minimum",
                "maximum",
                "mean",
                "median",
                "standard_deviation",
                "percentile_5",
                "percentile_25",
                "percentile_75",
                "percentile_95",
                "percentile_99",
                "time_of_minimum",
                "time_of_maximum",
                "first_value",
                "last_value",
                "first_timestamp",
                "last_timestamp",
                "duration_seconds",
                "median_sampling_seconds",
                "minimum_sampling_seconds",
                "maximum_sampling_seconds",
            ]

            for field in fields:

                expected = independent.get(
                    field
                )

                actual = result.get(
                    field
                )

                if not _values_equal(
                    expected,
                    actual,
                ):

                    self.add_issue(
                        "ERROR",
                        parameter_id,
                        field,
                        expected,
                        actual,
                        (
                            "Frequency analysis "
                            "value does not "
                            "match independent "
                            "source calculation."
                        ),
                    )

        # ----------------------------------------------------
        # Duplicate parameter IDs
        # ----------------------------------------------------

        parameter_ids = [
            result.get(
                "parameter_id"
            )
            for result in results
        ]

        duplicates = (
            pd.Series(
                parameter_ids
            )
            .value_counts()
        )

        duplicate_ids = [
            parameter_id
            for parameter_id, count
            in duplicates.items()
            if count > 1
        ]

        if duplicate_ids:

            self.add_issue(
                "ERROR",
                None,
                "parameter_id",
                "Unique parameter IDs",
                duplicate_ids,
                "Duplicate frequency parameter IDs detected.",
            )

        # ----------------------------------------------------
        # Summary verification
        # ----------------------------------------------------

        expected_total = len(
            results
        )

        actual_total = analysis.get(
            "total_frequency_parameters"
        )

        if not _values_equal(
            expected_total,
            actual_total,
        ):

            self.add_issue(
                "ERROR",
                None,
                "total_frequency_parameters",
                expected_total,
                actual_total,
                (
                    "Frequency parameter count "
                    "does not reconcile."
                ),
            )

        expected_analysed = (
            1
            if independent[
                "valid_samples"
            ] > 0
            else 0
        )

        actual_analysed = analysis.get(
            "analysed_frequency_parameters"
        )

        if not _values_equal(
            expected_analysed,
            actual_analysed,
        ):

            self.add_issue(
                "ERROR",
                None,
                "analysed_frequency_parameters",
                expected_analysed,
                actual_analysed,
                (
                    "Analysed frequency "
                    "parameter count does "
                    "not reconcile."
                ),
            )

        expected_without_data = (
            1
            if independent[
                "valid_samples"
            ] == 0
            else 0
        )

        actual_without_data = (
            analysis.get(
                "parameters_without_valid_data"
            )
        )

        if not _values_equal(
            expected_without_data,
            actual_without_data,
        ):

            self.add_issue(
                "ERROR",
                None,
                "parameters_without_valid_data",
                expected_without_data,
                actual_without_data,
                (
                    "Parameters without data "
                    "count does not reconcile."
                ),
            )

        # ----------------------------------------------------
        # Final result
        # ----------------------------------------------------

        errors = sum(
            issue.severity == "ERROR"
            for issue in self.issues
        )

        warnings = sum(
            issue.severity == "WARNING"
            for issue in self.issues
        )

        result = (
            "PASS"
            if errors == 0
            else "FAIL"
        )

        return FrequencyAnalysisQA(
            source_file=str(
                self.source_file
            ),

            analysis_file=str(
                self.analysis_file
            ),

            parameters_checked=(
                parameters_checked
            ),

            errors=errors,
            warnings=warnings,

            issues=self.issues,

            result=result,
        )


# ============================================================
# PUBLIC RUNNER
# ============================================================


def run_frequency_analysis_qa(
    source_file: Path | str,
    analysis_file: Path | str,
    output_path: Path | str,
) -> FrequencyAnalysisQA:

    engine = FrequencyAnalysisQAEngine(
        source_file=source_file,
        analysis_file=analysis_file,
    )

    qa = engine.run()

    qa.save(
        output_path
    )

    print()
    print("=" * 72)
    print("FREQUENCY ANALYSIS QA")
    print("=" * 72)

    print()
    print("Source")

    print(
        f"  Workbook                 : "
        f"{source_file}"
    )

    print(
        f"  Analysis                 : "
        f"{analysis_file}"
    )

    print()
    print("Verification")

    print(
        f"  Parameters checked      : "
        f"{qa.parameters_checked}"
    )

    print(
        f"  Errors                  : "
        f"{qa.errors}"
    )

    print(
        f"  Warnings                : "
        f"{qa.warnings}"
    )

    print()
    print(
        f"QA result                 : "
        f"{qa.result}"
    )

    print()
    print(
        "QA report written to:"
    )

    print(
        f"  {output_path}"
    )

    if qa.result != "PASS":

        print()
        print("QA ISSUES")

        for issue in qa.issues:

            print(
                f"  [{issue.severity}] "
                f"{issue.message}"
            )

    return qa