from __future__ import annotations

"""
Independent QA for Current Analysis.

Purpose
-------
Verify current_analysis.json independently against the original
analyser workbook.

This module does NOT use:
- NormalizedDataset
- CurrentAnalysisEngine
- current analysis calculations

The source workbook is treated as the authoritative measurement source.

The QA verifies:
- source-column traceability
- parameter count
- phase identification
- neutral identification
- sample counts
- missing counts
- min/max
- mean
- median
- population standard deviation
- P5/P25/P75/P95/P99
- time of minimum/maximum
- first/last values
- first/last timestamps
- duration
- sampling intervals
"""


from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any
import json
import math
import re

import numpy as np
import pandas as pd


# ============================================================
# DATA MODEL
# ============================================================


@dataclass
class QACheck:
    name: str
    status: str
    message: str


@dataclass
class CurrentAnalysisQA:
    source_workbook: str
    analysis_file: str

    parameters_checked: int
    errors: int
    warnings: int

    checks: list[QACheck]

    result: str

    def to_dict(self) -> dict[str, Any]:

        return {
            "source_workbook": self.source_workbook,
            "analysis_file": self.analysis_file,
            "parameters_checked": (
                self.parameters_checked
            ),
            "errors": self.errors,
            "warnings": self.warnings,
            "checks": [
                asdict(check)
                for check in self.checks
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
            )


# ============================================================
# QA ENGINE
# ============================================================


class CurrentAnalysisQAEngine:

    TOLERANCE = 1e-9

    def __init__(
        self,
        workbook_path: Path | str,
        analysis_path: Path | str,
    ) -> None:

        self.workbook_path = Path(
            workbook_path
        )

        self.analysis_path = Path(
            analysis_path
        )

        if not self.workbook_path.exists():
            raise FileNotFoundError(
                f"Source workbook not found: "
                f"{self.workbook_path}"
            )

        if not self.analysis_path.exists():
            raise FileNotFoundError(
                f"Current analysis file not found: "
                f"{self.analysis_path}"
            )

    # --------------------------------------------------------
    # PUBLIC QA
    # --------------------------------------------------------

    def run(self) -> CurrentAnalysisQA:

        checks: list[QACheck] = []

        analysis = self._load_analysis()

        source_sheet = self._find_current_source_sheet(
            analysis
        )

        raw = pd.read_excel(
            self.workbook_path,
            sheet_name=source_sheet,
            header=None,
        )

        header_row = self._detect_header_row(
            raw
        )

        timestamp_columns = (
            self._detect_timestamp_columns(
                raw,
                header_row,
            )
        )

        source_data = self._prepare_source_data(
            raw=raw,
            header_row=header_row,
            timestamp_columns=(
                timestamp_columns
            ),
        )

        results = analysis.get(
            "series_results",
            [],
        )

        checks.append(
            QACheck(
                name="analysis_file_structure",
                status="PASS",
                message=(
                    "Current analysis JSON loaded and "
                    "contains series results."
                ),
            )
        )

        checks.append(
            QACheck(
                name="source_sheet_detection",
                status="PASS",
                message=(
                    f"Current measurements traced to "
                    f"source sheet '{source_sheet}'."
                ),
            )
        )

        checks.append(
            QACheck(
                name="source_header_detection",
                status="PASS",
                message=(
                    f"Detected source header row "
                    f"{header_row}."
                ),
            )
        )

        checked = 0

        # ----------------------------------------------------
        # Expected current parameters
        # ----------------------------------------------------

        expected_parameters = self._expected_current_parameters(
            source_data
        )

        self._add_check(
            checks,
            self._compare_parameter_count(
                results,
                expected_parameters,
            ),
        )

        # ----------------------------------------------------
        # Analyse every reported current parameter
        # ----------------------------------------------------

        result_parameter_ids = set()

        for result in results:

            parameter_id = result.get(
                "parameter_id"
            )

            if parameter_id is None:
                checks.append(
                    QACheck(
                        name=(
                            "parameter_id_presence"
                        ),
                        status="FAIL",
                        message=(
                            "A current analysis result "
                            "has no parameter_id."
                        ),
                    )
                )
                continue

            if parameter_id in result_parameter_ids:

                checks.append(
                    QACheck(
                        name=(
                            "parameter_id_uniqueness"
                        ),
                        status="FAIL",
                        message=(
                            f"Duplicate parameter ID: "
                            f"{parameter_id}"
                        ),
                    )
                )

                continue

            result_parameter_ids.add(
                parameter_id
            )

            checked += 1

            source_column = result.get(
                "source_column"
            )

            if (
                source_column is None
                or source_column not in source_data.columns
            ):

                checks.append(
                    QACheck(
                        name=(
                            f"source_column_{parameter_id}"
                        ),
                        status="FAIL",
                        message=(
                            f"Source column '{source_column}' "
                            f"for parameter '{parameter_id}' "
                            f"was not found in the source "
                            f"workbook."
                        ),
                    )
                )

                continue

            source_series = pd.to_numeric(
                source_data[source_column],
                errors="coerce",
            )

            expected = (
                self._calculate_expected_statistics(
                    source_series
                )
            )

            # ----------------------------------------------
            # Metadata / phase verification
            # ----------------------------------------------

            self._add_check(
                checks,
                self._check_phase_metadata(
                    result
                ),
            )

            # ----------------------------------------------
            # Numeric statistics
            # ----------------------------------------------

            self._compare_numeric(
                checks,
                result,
                expected,
                parameter_id,
            )

            # ----------------------------------------------
            # Timestamp statistics
            # ----------------------------------------------

            self._compare_timestamp(
                checks,
                result,
                expected,
                parameter_id,
            )

            # ----------------------------------------------
            # Sampling statistics
            # ----------------------------------------------

            self._compare_sampling(
                checks,
                result,
                expected,
                parameter_id,
            )

        # ----------------------------------------------------
        # Missing expected parameters
        # ----------------------------------------------------

        reported_columns = {
            result.get(
                "source_column"
            )
            for result in results
        }

        for expected_column in expected_parameters:

            if expected_column not in reported_columns:

                checks.append(
                    QACheck(
                        name=(
                            f"missing_parameter_{expected_column}"
                        ),
                        status="FAIL",
                        message=(
                            f"Expected current source column "
                            f"'{expected_column}' is absent "
                            f"from current analysis."
                        ),
                    )
                )

        # ----------------------------------------------------
        # Count errors
        # ----------------------------------------------------

        errors = sum(
            check.status == "FAIL"
            for check in checks
        )

        warnings = sum(
            check.status == "WARN"
            for check in checks
        )

        result_status = (
            "PASS"
            if errors == 0
            else "FAIL"
        )

        return CurrentAnalysisQA(
            source_workbook=str(
                self.workbook_path
            ),
            analysis_file=str(
                self.analysis_path
            ),
            parameters_checked=checked,
            errors=errors,
            warnings=warnings,
            checks=checks,
            result=result_status,
        )

    # ========================================================
    # FILE LOADING
    # ========================================================

    def _load_analysis(
        self,
    ) -> dict[str, Any]:

        with self.analysis_path.open(
            "r",
            encoding="utf-8",
        ) as handle:

            return json.load(handle)

    # ========================================================
    # SOURCE DETECTION
    # ========================================================

    @staticmethod
    def _find_current_source_sheet(
        analysis: dict[str, Any],
    ) -> str:

        results = analysis.get(
            "series_results",
            [],
        )

        sheets = {
            result.get(
                "source_sheet"
            )
            for result in results
            if result.get(
                "source_sheet"
            )
        }

        if len(sheets) != 1:

            raise ValueError(
                "Current analysis does not identify "
                "exactly one source sheet."
            )

        return next(iter(sheets))

    @staticmethod
    def _detect_header_row(
        raw: pd.DataFrame,
    ) -> int:

        for row_index in range(
            len(raw)
        ):

            values = [
                str(value).strip()
                for value
                in raw.iloc[row_index].tolist()
            ]

            has_date = any(
                value.lower() == "date:"
                for value in values
            )

            has_time = any(
                value.lower() == "time:"
                for value in values
            )

            if has_date and has_time:

                return row_index

        raise ValueError(
            "Could not detect source header row "
            "containing Date: and Time:."
        )

    @staticmethod
    def _detect_timestamp_columns(
        raw: pd.DataFrame,
        header_row: int,
    ) -> tuple[str, str]:

        headers = raw.iloc[
            header_row
        ].tolist()

        date_column = None
        time_column = None

        for value in headers:

            text = str(value).strip()

            if text.lower() == "date:":
                date_column = text

            elif text.lower() == "time:":
                time_column = text

        if (
            date_column is None
            or time_column is None
        ):

            raise ValueError(
                "Date: and Time: columns could not "
                "be identified."
            )

        return (
            date_column,
            time_column,
        )

    @staticmethod
    def _prepare_source_data(
        raw: pd.DataFrame,
        header_row: int,
        timestamp_columns: tuple[str, str],
    ) -> pd.DataFrame:

        columns = raw.iloc[
            header_row
        ].tolist()

        data = raw.iloc[
            header_row + 2:
        ].copy()

        data.columns = columns

        date_column, time_column = (
            timestamp_columns
        )

        date_values = data[
            date_column
        ].astype(str).str.strip()

        time_values = data[
            time_column
        ].astype(str).str.strip()

        timestamp_text = (
            date_values
            + " "
            + time_values
        )

        timestamps = pd.to_datetime(
            timestamp_text,
            dayfirst=True,
            errors="coerce",
        )

        data["__timestamp__"] = (
            timestamps
        )

        # Match the validation/normalization principle:
        # only rows with valid timestamps belong to the
        # measurement dataset.
        data = data[
            data["__timestamp__"].notna()
        ].copy()

        data = data[
            ~data["__timestamp__"].duplicated()
        ].copy()

        data = data.set_index(
            "__timestamp__"
        )

        data.index.name = "timestamp"

        return data

    # ========================================================
    # EXPECTED PARAMETERS
    # ========================================================

    @staticmethod
    def _expected_current_parameters(
        source_data: pd.DataFrame,
    ) -> list[str]:

        expected = []

        for column in source_data.columns:

            if not isinstance(
                column,
                str,
            ):
                continue

            normalized = column.strip()

            match = re.match(
                r"^(A1|A2|A3|AN)\s+rms"
                r"(?:\s+1/2\s+cycle\s+"
                r"(MIN|MAX))?$",
                normalized,
                re.IGNORECASE,
            )

            if match:

                expected.append(
                    column
                )

        return expected

    # ========================================================
    # EXPECTED STATISTICS
    # ========================================================

    @staticmethod
    def _calculate_expected_statistics(
        series: pd.Series,
    ) -> dict[str, Any]:

        numeric = pd.to_numeric(
            series,
            errors="coerce",
        )

        total_samples = int(
            len(numeric)
        )

        valid = numeric.dropna()

        valid_samples = int(
            len(valid)
        )

        missing_samples = (
            total_samples
            - valid_samples
        )

        if valid_samples == 0:

            return {
                "total_samples": (
                    total_samples
                ),
                "valid_samples": 0,
                "missing_samples": (
                    missing_samples
                ),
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

        values = valid.to_numpy(
            dtype=float
        )

        minimum = float(
            np.min(values)
        )

        maximum = float(
            np.max(values)
        )

        mean = float(
            np.mean(values)
        )

        median = float(
            np.median(values)
        )

        standard_deviation = float(
            np.std(
                values,
                ddof=0,
            )
        )

        percentiles = np.percentile(
            values,
            [
                5,
                25,
                75,
                95,
                99,
            ],
        )

        minimum_timestamp = (
            valid.index[
                int(
                    np.argmin(values)
                )
            ]
        )

        maximum_timestamp = (
            valid.index[
                int(
                    np.argmax(values)
                )
            ]
        )

        first_timestamp = (
            valid.index[0]
        )

        last_timestamp = (
            valid.index[-1]
        )

        duration_seconds = (
            last_timestamp
            - first_timestamp
        ).total_seconds()

        sampling = (
            pd.Series(
                valid.index
            )
            .sort_values()
            .diff()
            .dt.total_seconds()
            .dropna()
        )

        if len(sampling) > 0:

            median_sampling = float(
                sampling.median()
            )

            minimum_sampling = float(
                sampling.min()
            )

            maximum_sampling = float(
                sampling.max()
            )

        else:

            median_sampling = None
            minimum_sampling = None
            maximum_sampling = None

        return {
            "total_samples": (
                total_samples
            ),
            "valid_samples": (
                valid_samples
            ),
            "missing_samples": (
                missing_samples
            ),
            "minimum": minimum,
            "maximum": maximum,
            "mean": mean,
            "median": median,
            "standard_deviation": (
                standard_deviation
            ),
            "percentile_5": float(
                percentiles[0]
            ),
            "percentile_25": float(
                percentiles[1]
            ),
            "percentile_75": float(
                percentiles[2]
            ),
            "percentile_95": float(
                percentiles[3]
            ),
            "percentile_99": float(
                percentiles[4]
            ),
            "time_of_minimum": (
                minimum_timestamp.isoformat()
            ),
            "time_of_maximum": (
                maximum_timestamp.isoformat()
            ),
            "first_value": float(
                valid.iloc[0]
            ),
            "last_value": float(
                valid.iloc[-1]
            ),
            "first_timestamp": (
                first_timestamp.isoformat()
            ),
            "last_timestamp": (
                last_timestamp.isoformat()
            ),
            "duration_seconds": (
                float(duration_seconds)
            ),
            "median_sampling_seconds": (
                median_sampling
            ),
            "minimum_sampling_seconds": (
                minimum_sampling
            ),
            "maximum_sampling_seconds": (
                maximum_sampling
            ),
        }

    # ========================================================
    # COMPARISON
    # ========================================================

    def _compare_parameter_count(
        self,
        results: list[dict[str, Any]],
        expected_parameters: list[str],
    ) -> QACheck:

        actual = len(results)
        expected = len(
            expected_parameters
        )

        if actual == expected:

            return QACheck(
                name="parameter_count",
                status="PASS",
                message=(
                    f"Current parameter count "
                    f"matches source: {actual}."
                ),
            )

        return QACheck(
            name="parameter_count",
            status="FAIL",
            message=(
                f"Current parameter count mismatch: "
                f"analysis={actual}, "
                f"source={expected}."
            ),
        )

    @staticmethod
    def _check_phase_metadata(
        result: dict[str, Any],
    ) -> QACheck:

        source_column = (
            result.get(
                "source_column",
                "",
            )
        )

        expected_phase = None

        match = re.match(
            r"^(A1|A2|A3|AN)\s+rms",
            str(source_column),
            re.IGNORECASE,
        )

        if match:

            channel = (
                match.group(1).upper()
            )

            if channel == "A1":
                expected_phase = "L1"

            elif channel == "A2":
                expected_phase = "L2"

            elif channel == "A3":
                expected_phase = "L3"

            elif channel == "AN":
                expected_phase = "neutral"

        actual_phase = result.get(
            "phase"
        )

        if actual_phase == expected_phase:

            return QACheck(
                name=(
                    f"phase_{result.get('parameter_id')}"
                ),
                status="PASS",
                message=(
                    f"Phase metadata correctly identifies "
                    f"'{actual_phase}' for "
                    f"'{source_column}'."
                ),
            )

        return QACheck(
            name=(
                f"phase_{result.get('parameter_id')}"
            ),
            status="FAIL",
            message=(
                f"Phase metadata mismatch for "
                f"'{source_column}': "
                f"analysis='{actual_phase}', "
                f"expected='{expected_phase}'."
            ),
        )

    def _compare_numeric(
        self,
        checks: list[QACheck],
        result: dict[str, Any],
        expected: dict[str, Any],
        parameter_id: str,
    ) -> None:

        numeric_fields = [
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
            "first_value",
            "last_value",
        ]

        for field in numeric_fields:

            self._add_check(
                checks,
                self._compare_value(
                    name=(
                        f"{field}_{parameter_id}"
                    ),
                    actual=result.get(
                        field
                    ),
                    expected=expected.get(
                        field
                    ),
                    description=(
                        f"{field} for "
                        f"{parameter_id}"
                    ),
                ),
            )

        for field in [
            "total_samples",
            "valid_samples",
            "missing_samples",
        ]:

            self._add_check(
                checks,
                self._compare_value(
                    name=(
                        f"{field}_{parameter_id}"
                    ),
                    actual=result.get(
                        field
                    ),
                    expected=expected.get(
                        field
                    ),
                    description=(
                        f"{field} for "
                        f"{parameter_id}"
                    ),
                    exact=True,
                ),
            )

    def _compare_timestamp(
        self,
        checks: list[QACheck],
        result: dict[str, Any],
        expected: dict[str, Any],
        parameter_id: str,
    ) -> None:

        for field in [
            "time_of_minimum",
            "time_of_maximum",
            "first_timestamp",
            "last_timestamp",
        ]:

            actual = result.get(
                field
            )

            expected_value = expected.get(
                field
            )

            if actual == expected_value:

                checks.append(
                    QACheck(
                        name=(
                            f"{field}_{parameter_id}"
                        ),
                        status="PASS",
                        message=(
                            f"{field} matches source."
                        ),
                    )
                )

            else:

                checks.append(
                    QACheck(
                        name=(
                            f"{field}_{parameter_id}"
                        ),
                        status="FAIL",
                        message=(
                            f"{field} mismatch for "
                            f"{parameter_id}: "
                            f"analysis={actual}, "
                            f"source={expected_value}."
                        ),
                    )
                )

    def _compare_sampling(
        self,
        checks: list[QACheck],
        result: dict[str, Any],
        expected: dict[str, Any],
        parameter_id: str,
    ) -> None:

        for field in [
            "duration_seconds",
            "median_sampling_seconds",
            "minimum_sampling_seconds",
            "maximum_sampling_seconds",
        ]:

            self._add_check(
                checks,
                self._compare_value(
                    name=(
                        f"{field}_{parameter_id}"
                    ),
                    actual=result.get(
                        field
                    ),
                    expected=expected.get(
                        field
                    ),
                    description=(
                        f"{field} for "
                        f"{parameter_id}"
                    ),
                ),
            )

    # ========================================================
    # VALUE COMPARISON
    # ========================================================

    def _compare_value(
        self,
        name: str,
        actual: Any,
        expected: Any,
        description: str,
        exact: bool = False,
    ) -> QACheck:

        if (
            actual is None
            and expected is None
        ):

            return QACheck(
                name=name,
                status="PASS",
                message=(
                    f"{description} correctly "
                    f"has no value."
                ),
            )

        if (
            actual is None
            or expected is None
        ):

            return QACheck(
                name=name,
                status="FAIL",
                message=(
                    f"{description} mismatch: "
                    f"analysis={actual}, "
                    f"source={expected}."
                ),
            )

        if exact:

            matched = (
                actual == expected
            )

        elif (
            isinstance(actual, (int, float))
            and isinstance(
                expected,
                (int, float),
            )
        ):

            matched = math.isclose(
                float(actual),
                float(expected),
                rel_tol=(
                    self.TOLERANCE
                ),
                abs_tol=(
                    self.TOLERANCE
                ),
            )

        else:

            matched = (
                actual == expected
            )

        if matched:

            return QACheck(
                name=name,
                status="PASS",
                message=(
                    f"{description} matches "
                    f"independent source calculation."
                ),
            )

        return QACheck(
            name=name,
            status="FAIL",
            message=(
                f"{description} mismatch: "
                f"analysis={actual}, "
                f"source={expected}."
            ),
        )

    # ========================================================
    # CHECK HELPERS
    # ========================================================

    @staticmethod
    def _add_check(
        checks: list[QACheck],
        check: QACheck,
    ) -> None:

        checks.append(check)


# ============================================================
# PUBLIC RUNNER
# ============================================================


def run_current_analysis_qa(
    workbook_path: Path | str,
    analysis_path: Path | str,
    output_path: Path | str,
) -> CurrentAnalysisQA:

    engine = CurrentAnalysisQAEngine(
        workbook_path=workbook_path,
        analysis_path=analysis_path,
    )

    qa = engine.run()

    qa.save(
        output_path
    )

    print()
    print("=" * 72)
    print("CURRENT ANALYSIS QA")
    print("=" * 72)

    print()
    print("Source")
    print(
        f"  Workbook                 : "
        f"{qa.source_workbook}"
    )
    print(
        f"  Analysis                 : "
        f"{qa.analysis_file}"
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
    print("QA report written to:")
    print(
        f"  {output_path}"
    )

    return qa