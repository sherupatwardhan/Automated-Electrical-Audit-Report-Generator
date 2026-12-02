from __future__ import annotations

"""
Frequency Analysis

Purpose
-------
Analyse validated frequency measurements available in the
normalized dataset.

This module performs descriptive statistical and time-series
analysis only.

It does NOT:
- apply external frequency limits
- declare compliance/non-compliance
- declare abnormality
- infer causes
- infer equipment impact
- make recommendations
- calculate savings

All results are derived from validated measured data.
"""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional
import json

import numpy as np
import pandas as pd


# ============================================================
# DATA MODELS
# ============================================================


@dataclass(frozen=True)
class FrequencySeriesStatistics:
    parameter_id: str

    source_sheet: str
    source_column: str

    normalized_parameter: str
    phase: Optional[str]
    connection: Optional[str]
    measurement: Optional[str]
    statistic: Optional[str]
    unit: Optional[str]

    total_samples: int
    valid_samples: int
    missing_samples: int

    minimum: Optional[float]
    maximum: Optional[float]
    mean: Optional[float]
    median: Optional[float]
    standard_deviation: Optional[float]

    percentile_5: Optional[float]
    percentile_25: Optional[float]
    percentile_75: Optional[float]
    percentile_95: Optional[float]
    percentile_99: Optional[float]

    time_of_minimum: Optional[str]
    time_of_maximum: Optional[str]

    first_value: Optional[float]
    last_value: Optional[float]

    first_timestamp: Optional[str]
    last_timestamp: Optional[str]

    duration_seconds: Optional[float]

    median_sampling_seconds: Optional[float]
    minimum_sampling_seconds: Optional[float]
    maximum_sampling_seconds: Optional[float]


@dataclass
class FrequencyAnalysis:
    source_file: str

    total_frequency_parameters: int
    analysed_frequency_parameters: int
    parameters_without_valid_data: int

    series_results: list[
        FrequencySeriesStatistics
    ]

    summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:

        return {
            "source_file": self.source_file,

            "total_frequency_parameters": (
                self.total_frequency_parameters
            ),

            "analysed_frequency_parameters": (
                self.analysed_frequency_parameters
            ),

            "parameters_without_valid_data": (
                self.parameters_without_valid_data
            ),

            "series_results": [
                asdict(result)
                for result in self.series_results
            ],

            "summary": self.summary,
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
# ENGINE
# ============================================================


class FrequencyAnalysisEngine:

    def __init__(
        self,
        dataset: Any,
    ) -> None:

        self.dataset = dataset

    # --------------------------------------------------------
    # BUILD
    # --------------------------------------------------------

    def build(self) -> FrequencyAnalysis:

        frequency_parameters = [
            descriptor
            for descriptor
            in self.dataset.parameters.values()
            if descriptor.normalized_parameter
            == "frequency"
        ]

        series_results: list[
            FrequencySeriesStatistics
        ] = []

        parameters_without_valid_data = 0

        for descriptor in frequency_parameters:

            series = self.dataset.values.get(
                descriptor.parameter_id
            )

            if series is None:
                raise ValueError(
                    "Frequency analysis could not find "
                    f"the value series for parameter "
                    f"{descriptor.parameter_id}."
                )

            result = self._analyse_series(
                descriptor=descriptor,
                series=series,
            )

            series_results.append(
                result
            )

            if result.valid_samples == 0:
                parameters_without_valid_data += 1

        series_results.sort(
            key=lambda result: (
                result.source_sheet,
                result.source_column,
            )
        )

        analysed_frequency_parameters = (
            len(series_results)
            - parameters_without_valid_data
        )

        summary = self._build_summary(
            series_results
        )

        return FrequencyAnalysis(
            source_file=str(
                self.dataset.source_file
            ),

            total_frequency_parameters=len(
                frequency_parameters
            ),

            analysed_frequency_parameters=(
                analysed_frequency_parameters
            ),

            parameters_without_valid_data=(
                parameters_without_valid_data
            ),

            series_results=series_results,

            summary=summary,
        )

    # --------------------------------------------------------
    # SERIES ANALYSIS
    # --------------------------------------------------------

    @staticmethod
    def _analyse_series(
        descriptor: Any,
        series: pd.Series,
    ) -> FrequencySeriesStatistics:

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

        # -----------------------------------------------------
        # No valid data
        # -----------------------------------------------------

        if valid_samples == 0:

            return FrequencySeriesStatistics(
                parameter_id=descriptor.parameter_id,

                source_sheet=descriptor.source_sheet,
                source_column=descriptor.source_column,

                normalized_parameter=(
                    descriptor.normalized_parameter
                ),

                phase=descriptor.phase,
                connection=descriptor.connection,
                measurement=descriptor.measurement,
                statistic=descriptor.statistic,
                unit=descriptor.unit,

                total_samples=total_samples,
                valid_samples=0,
                missing_samples=missing_samples,

                minimum=None,
                maximum=None,
                mean=None,
                median=None,
                standard_deviation=None,

                percentile_5=None,
                percentile_25=None,
                percentile_75=None,
                percentile_95=None,
                percentile_99=None,

                time_of_minimum=None,
                time_of_maximum=None,

                first_value=None,
                last_value=None,

                first_timestamp=None,
                last_timestamp=None,

                duration_seconds=None,

                median_sampling_seconds=None,
                minimum_sampling_seconds=None,
                maximum_sampling_seconds=None,
            )

        # -----------------------------------------------------
        # Descriptive statistics
        # -----------------------------------------------------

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

        # Population standard deviation because the complete
        # available measurement record is being analysed.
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

        # -----------------------------------------------------
        # Timestamp information
        # -----------------------------------------------------

        minimum_position = int(
            np.argmin(values)
        )

        maximum_position = int(
            np.argmax(values)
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

        # -----------------------------------------------------
        # Sampling interval
        # -----------------------------------------------------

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

            median_sampling_seconds = float(
                sampling_seconds.median()
            )

            minimum_sampling_seconds = float(
                sampling_seconds.min()
            )

            maximum_sampling_seconds = float(
                sampling_seconds.max()
            )

        else:

            median_sampling_seconds = None
            minimum_sampling_seconds = None
            maximum_sampling_seconds = None

        return FrequencySeriesStatistics(
            parameter_id=descriptor.parameter_id,

            source_sheet=descriptor.source_sheet,
            source_column=descriptor.source_column,

            normalized_parameter=(
                descriptor.normalized_parameter
            ),

            phase=descriptor.phase,
            connection=descriptor.connection,
            measurement=descriptor.measurement,
            statistic=descriptor.statistic,
            unit=descriptor.unit,

            total_samples=total_samples,
            valid_samples=valid_samples,
            missing_samples=missing_samples,

            minimum=minimum,
            maximum=maximum,
            mean=mean,
            median=median,
            standard_deviation=(
                standard_deviation
            ),

            percentile_5=float(
                percentiles[0]
            ),

            percentile_25=float(
                percentiles[1]
            ),

            percentile_75=float(
                percentiles[2]
            ),

            percentile_95=float(
                percentiles[3]
            ),

            percentile_99=float(
                percentiles[4]
            ),

            time_of_minimum=(
                minimum_timestamp.isoformat()
            ),

            time_of_maximum=(
                maximum_timestamp.isoformat()
            ),

            first_value=float(
                valid.iloc[0]
            ),

            last_value=float(
                valid.iloc[-1]
            ),

            first_timestamp=(
                first_timestamp.isoformat()
            ),

            last_timestamp=(
                last_timestamp.isoformat()
            ),

            duration_seconds=float(
                duration_seconds
            ),

            median_sampling_seconds=(
                median_sampling_seconds
            ),

            minimum_sampling_seconds=(
                minimum_sampling_seconds
            ),

            maximum_sampling_seconds=(
                maximum_sampling_seconds
            ),
        )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    @staticmethod
    def _build_summary(
        results: list[
            FrequencySeriesStatistics
        ],
    ) -> dict[str, Any]:

        valid_results = [
            result
            for result in results
            if result.valid_samples > 0
        ]

        if not valid_results:

            return {
                "parameters_with_valid_data": 0,
                "observed_minimum": None,
                "observed_maximum": None,
            }

        minimum_values = [
            result.minimum
            for result in valid_results
            if result.minimum is not None
        ]

        maximum_values = [
            result.maximum
            for result in valid_results
            if result.maximum is not None
        ]

        return {
            "parameters_with_valid_data": (
                len(valid_results)
            ),

            "observed_minimum": (
                min(minimum_values)
                if minimum_values
                else None
            ),

            "observed_maximum": (
                max(maximum_values)
                if maximum_values
                else None
            ),
        }


# ============================================================
# SELF TEST
# ============================================================


def run_frequency_analysis_self_test(
    analysis: FrequencyAnalysis,
) -> dict[str, Any]:

    errors: list[str] = []

    if (
        analysis.total_frequency_parameters
        != len(analysis.series_results)
    ):
        errors.append(
            "Frequency parameter count does not "
            "reconcile with analysis results."
        )

    parameter_ids = [
        result.parameter_id
        for result in analysis.series_results
    ]

    if len(parameter_ids) != len(
        set(parameter_ids)
    ):
        errors.append(
            "Duplicate parameter IDs exist in "
            "frequency analysis."
        )

    for result in analysis.series_results:

        if (
            result.valid_samples
            + result.missing_samples
            != result.total_samples
        ):
            errors.append(
                "Sample count reconciliation failed "
                f"for {result.parameter_id}."
            )

        if result.valid_samples > 0:

            required_values = [
                result.minimum,
                result.maximum,
                result.mean,
                result.median,
                result.standard_deviation,
            ]

            if any(
                value is None
                for value in required_values
            ):
                errors.append(
                    "Required statistics are missing "
                    f"for {result.parameter_id}."
                )

            if (
                result.minimum is not None
                and result.maximum is not None
                and result.minimum
                > result.maximum
            ):
                errors.append(
                    "Minimum exceeds maximum "
                    f"for {result.parameter_id}."
                )

            if (
                result.first_timestamp is None
                or result.last_timestamp is None
            ):
                errors.append(
                    "Valid frequency data has missing "
                    f"timestamps for "
                    f"{result.parameter_id}."
                )

    return {
        "PASS": not errors,
        "errors": errors,
        "frequency_parameters": (
            analysis.total_frequency_parameters
        ),
        "analysed_parameters": (
            analysis.analysed_frequency_parameters
        ),
    }


# ============================================================
# PUBLIC RUNNER
# ============================================================


def run_frequency_analysis(
    dataset: Any,
    output_path: Path | str,
) -> FrequencyAnalysis:

    engine = FrequencyAnalysisEngine(
        dataset
    )

    analysis = engine.build()

    self_test = (
        run_frequency_analysis_self_test(
            analysis
        )
    )

    if not self_test["PASS"]:

        raise ValueError(
            "Frequency analysis self-test failed:\n"
            + "\n".join(
                self_test["errors"]
            )
        )

    analysis.save(
        output_path
    )

    print()
    print("=" * 72)
    print("FREQUENCY ANALYSIS")
    print("=" * 72)

    print()
    print("Dataset")

    print(
        f"  Source file              : "
        f"{analysis.source_file}"
    )

    print(
        f"  Frequency parameters    : "
        f"{analysis.total_frequency_parameters}"
    )

    print(
        f"  Parameters analysed     : "
        f"{analysis.analysed_frequency_parameters}"
    )

    print(
        f"  Parameters without data : "
        f"{analysis.parameters_without_valid_data}"
    )

    print()
    print(
        "Self-test                 : "
        f"{'PASS' if self_test['PASS'] else 'FAIL'}"
    )

    print()
    print(
        "Frequency analysis written to:"
    )

    print(
        f"  {output_path}"
    )

    return analysis