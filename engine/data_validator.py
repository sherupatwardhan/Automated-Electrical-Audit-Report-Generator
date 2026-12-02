from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd


@dataclass
class ValidationResult:
    sheet_name: str

    row_count_raw: int
    row_count_validated: int

    column_count: int

    timestamp_detected: bool

    valid_timestamp_count: int
    invalid_timestamp_count: int

    leading_non_data_rows: int
    trailing_non_data_rows: int

    duplicate_timestamp_count: int

    first_timestamp: str | None
    last_timestamp: str | None

    median_sampling_seconds: float | None
    minimum_sampling_seconds: float | None
    maximum_sampling_seconds: float | None

    missing_cell_percentage: float

    numeric_column_count: int
    non_numeric_value_count: int

    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DataValidator:
    """
    Generic data-quality validator.

    Important distinction:

    Structural rows
        Rows belonging to headers, units, separators,
        or other non-measurement content.

    Data-quality problems
        Problems occurring inside the actual measurement
        time series.

    No electrical engineering limits are applied here.
    """

    def validate(
        self,
        sheet_name: str,
        data: pd.DataFrame,
        date_column: str | None = None,
        time_column: str | None = None,
        timestamp_column: str | None = None,
    ) -> ValidationResult:

        warnings: list[str] = []

        raw_row_count = len(data)

        timestamp = self._build_timestamp(
            data=data,
            date_column=date_column,
            time_column=time_column,
            timestamp_column=timestamp_column,
        )

        timestamp_detected = (
            timestamp is not None
        )

        if timestamp is None:

            warnings.append(
                "No timestamp structure could be validated."
            )

            return ValidationResult(
                sheet_name=sheet_name,
                row_count_raw=raw_row_count,
                row_count_validated=0,
                column_count=data.shape[1],
                timestamp_detected=False,
                valid_timestamp_count=0,
                invalid_timestamp_count=0,
                leading_non_data_rows=0,
                trailing_non_data_rows=0,
                duplicate_timestamp_count=0,
                first_timestamp=None,
                last_timestamp=None,
                median_sampling_seconds=None,
                minimum_sampling_seconds=None,
                maximum_sampling_seconds=None,
                missing_cell_percentage=self._missing_percentage(
                    data
                ),
                numeric_column_count=0,
                non_numeric_value_count=0,
                warnings=warnings,
            )

        valid_mask = timestamp.notna()

        valid_indices = (
            timestamp.index[
                valid_mask
            ]
        )

        if len(valid_indices) == 0:

            warnings.append(
                "No valid timestamps were found."
            )

            return ValidationResult(
                sheet_name=sheet_name,
                row_count_raw=raw_row_count,
                row_count_validated=0,
                column_count=data.shape[1],
                timestamp_detected=True,
                valid_timestamp_count=0,
                invalid_timestamp_count=raw_row_count,
                leading_non_data_rows=0,
                trailing_non_data_rows=0,
                duplicate_timestamp_count=0,
                first_timestamp=None,
                last_timestamp=None,
                median_sampling_seconds=None,
                minimum_sampling_seconds=None,
                maximum_sampling_seconds=None,
                missing_cell_percentage=self._missing_percentage(
                    data
                ),
                numeric_column_count=0,
                non_numeric_value_count=0,
                warnings=warnings,
            )

        # --------------------------------------------------------------
        # Identify the actual measurement region.
        #
        # The first and last valid timestamp define the main
        # measurement region.
        #
        # Rows before the first valid timestamp are structural
        # rows if they contain no valid timestamp.
        # --------------------------------------------------------------

        first_valid_position = (
            data.index.get_loc(
                valid_indices[0]
            )
        )

        last_valid_position = (
            data.index.get_loc(
                valid_indices[-1]
            )
        )

        leading_non_data_rows = (
            first_valid_position
        )

        trailing_non_data_rows = (
            len(data)
            - 1
            - last_valid_position
        )

        measurement_data = data.iloc[
            first_valid_position:
            last_valid_position + 1
        ].copy()

        measurement_timestamp = timestamp.iloc[
            first_valid_position:
            last_valid_position + 1
        ].copy()

        # Invalid timestamps inside the measurement region
        # are real data-quality issues.
        invalid_inside_region = int(
            measurement_timestamp.isna().sum()
        )

        valid_timestamp_count = int(
            measurement_timestamp.notna().sum()
        )

        duplicate_timestamp_count = int(
            measurement_timestamp[
                measurement_timestamp.notna()
            ]
            .duplicated()
            .sum()
        )

        first_timestamp = None
        last_timestamp = None

        valid_measurement_timestamp = (
            measurement_timestamp.dropna()
        )

        if not valid_measurement_timestamp.empty:

            first_timestamp = (
                valid_measurement_timestamp
                .min()
                .isoformat()
            )

            last_timestamp = (
                valid_measurement_timestamp
                .max()
                .isoformat()
            )

        (
            median_sampling_seconds,
            minimum_sampling_seconds,
            maximum_sampling_seconds,
            interval_warning,
        ) = self._sampling_statistics(
            valid_measurement_timestamp
        )

        if interval_warning:
            warnings.append(
                interval_warning
            )

        if leading_non_data_rows:
            warnings.append(
                f"{leading_non_data_rows} leading structural/non-data "
                f"row(s) excluded from measurement validation."
            )

        if trailing_non_data_rows:
            warnings.append(
                f"{trailing_non_data_rows} trailing structural/non-data "
                f"row(s) excluded from measurement validation."
            )

        if invalid_inside_region:
            warnings.append(
                f"{invalid_inside_region} invalid/missing timestamp(s) "
                f"occur inside the measurement region."
            )

        if duplicate_timestamp_count:
            warnings.append(
                f"{duplicate_timestamp_count} duplicate timestamp(s) "
                f"detected within the measurement region."
            )

        missing_cell_percentage = (
            self._missing_percentage(
                measurement_data
            )
        )

        if missing_cell_percentage > 0:
            warnings.append(
                f"Missing cells within the measurement region: "
                f"{missing_cell_percentage:.2f}%."
            )

        (
            numeric_column_count,
            non_numeric_value_count,
        ) = self._numeric_quality(
            measurement_data=measurement_data,
            date_column=date_column,
            time_column=time_column,
            timestamp_column=timestamp_column,
        )

        if non_numeric_value_count:
            warnings.append(
                f"{non_numeric_value_count} non-numeric value(s) "
                f"were found in otherwise numeric-looking columns."
            )

        return ValidationResult(
            sheet_name=sheet_name,
            row_count_raw=raw_row_count,
            row_count_validated=len(
                measurement_data
            ),
            column_count=data.shape[1],
            timestamp_detected=True,
            valid_timestamp_count=valid_timestamp_count,
            invalid_timestamp_count=invalid_inside_region,
            leading_non_data_rows=leading_non_data_rows,
            trailing_non_data_rows=trailing_non_data_rows,
            duplicate_timestamp_count=duplicate_timestamp_count,
            first_timestamp=first_timestamp,
            last_timestamp=last_timestamp,
            median_sampling_seconds=median_sampling_seconds,
            minimum_sampling_seconds=minimum_sampling_seconds,
            maximum_sampling_seconds=maximum_sampling_seconds,
            missing_cell_percentage=missing_cell_percentage,
            numeric_column_count=numeric_column_count,
            non_numeric_value_count=non_numeric_value_count,
            warnings=warnings,
        )

    # ------------------------------------------------------------------
    # TIMESTAMP CONSTRUCTION
    # ------------------------------------------------------------------

    def _build_timestamp(
        self,
        data: pd.DataFrame,
        date_column: str | None,
        time_column: str | None,
        timestamp_column: str | None,
    ) -> pd.Series | None:

        if (
            timestamp_column
            and timestamp_column in data.columns
        ):

            return self._parse_datetime(
                data[timestamp_column]
            )

        if (
            date_column
            and time_column
            and date_column in data.columns
            and time_column in data.columns
        ):

            combined = (
                data[date_column]
                .astype("string")
                .str.strip()
                + " "
                + data[time_column]
                .astype("string")
                .str.strip()
            )

            return self._parse_datetime(
                combined
            )

        if (
            date_column
            and date_column in data.columns
        ):

            return self._parse_datetime(
                data[date_column]
            )

        return None

    def _parse_datetime(
        self,
        series: pd.Series,
    ) -> pd.Series:
        """
        Parse dates without generating the common pandas
        day-first warning.

        The parser first attempts normal parsing.
        If that leaves invalid values, it attempts
        day-first parsing and uses the interpretation
        producing more valid timestamps.

        This is detection logic, not an engineering assumption.
        """

        first = pd.to_datetime(
            series,
            errors="coerce",
            format="mixed",
            dayfirst=False,
        )

        second = pd.to_datetime(
            series,
            errors="coerce",
            format="mixed",
            dayfirst=True,
        )

        first_valid = int(
            first.notna().sum()
        )

        second_valid = int(
            second.notna().sum()
        )

        if second_valid > first_valid:
            return second

        return first

    # ------------------------------------------------------------------
    # SAMPLING
    # ------------------------------------------------------------------

    def _sampling_statistics(
        self,
        timestamps: pd.Series,
    ) -> tuple[
        float | None,
        float | None,
        float | None,
        str | None,
    ]:

        if len(timestamps) < 2:
            return (
                None,
                None,
                None,
                None,
            )

        sorted_timestamps = (
            timestamps
            .sort_values()
        )

        intervals = (
            sorted_timestamps
            .diff()
            .dt.total_seconds()
            .dropna()
        )

        # Ignore zero/negative intervals for sampling
        # interval statistics, but flag them separately.
        invalid_intervals = intervals[
            intervals <= 0
        ]

        positive_intervals = intervals[
            intervals > 0
        ]

        warning = None

        if not invalid_intervals.empty:
            warning = (
                "Non-positive timestamp interval(s) detected."
            )

        if positive_intervals.empty:
            return (
                None,
                None,
                None,
                warning,
            )

        median = float(
            positive_intervals.median()
        )

        minimum = float(
            positive_intervals.min()
        )

        maximum = float(
            positive_intervals.max()
        )

        # Do not require a constant sampling interval.
        # Simply report if more than one interval exists.
        unique_intervals = (
            positive_intervals
            .value_counts()
        )

        if len(unique_intervals) > 1:

            interval_note = (
                "More than one positive sampling interval "
                "was detected."
            )

            if warning:
                warning += " " + interval_note
            else:
                warning = interval_note

        return (
            median,
            minimum,
            maximum,
            warning,
        )

    # ------------------------------------------------------------------
    # NUMERIC QUALITY
    # ------------------------------------------------------------------

    def _numeric_quality(
        self,
        measurement_data: pd.DataFrame,
        date_column: str | None,
        time_column: str | None,
        timestamp_column: str | None,
    ) -> tuple[int, int]:

        numeric_column_count = 0
        non_numeric_value_count = 0

        excluded_columns = {
            column
            for column in (
                date_column,
                time_column,
                timestamp_column,
            )
            if column is not None
        }

        for column in measurement_data.columns:

            if column in excluded_columns:
                continue

            series = measurement_data[
                column
            ]

            non_empty = series.dropna()

            if non_empty.empty:
                continue

            if pd.api.types.is_numeric_dtype(
                series
            ):
                numeric_column_count += 1
                continue

            converted = pd.to_numeric(
                non_empty,
                errors="coerce",
            )

            numeric_values = int(
                converted.notna().sum()
            )

            if numeric_values > 0:

                numeric_column_count += 1

                non_numeric_value_count += (
                    len(non_empty)
                    - numeric_values
                )

        return (
            numeric_column_count,
            non_numeric_value_count,
        )

    # ------------------------------------------------------------------
    # MISSING DATA
    # ------------------------------------------------------------------

    @staticmethod
    def _missing_percentage(
        data: pd.DataFrame,
    ) -> float:

        total_cells = (
            data.shape[0]
            * data.shape[1]
        )

        if total_cells == 0:
            return 0.0

        missing_cells = int(
            data.isna()
            .sum()
            .sum()
        )

        return (
            missing_cells
            / total_cells
            * 100
        )