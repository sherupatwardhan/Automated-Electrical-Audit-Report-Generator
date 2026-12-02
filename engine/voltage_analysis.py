from __future__ import annotations

"""
Voltage Analysis

Purpose
-------
Analyse validated voltage measurements available in the normalized
dataset.

This module performs descriptive and time-series analysis only.

It does NOT:
- apply external voltage limits
- declare compliance/non-compliance
- assume nominal voltage
- infer equipment damage
- infer root cause
- calculate savings
- make recommendations

All results are derived from validated normalized measurements.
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
class VoltageSeriesStatistics:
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
class VoltageAnalysis:
    source_file: str

    total_voltage_parameters: int
    analysed_voltage_parameters: int
    parameters_without_valid_data: int

    phase_neutral_parameters: int
    phase_phase_parameters: int

    series_results: list[VoltageSeriesStatistics]

    summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:

        return {
            "source_file": self.source_file,
            "total_voltage_parameters": (
                self.total_voltage_parameters
            ),
            "analysed_voltage_parameters": (
                self.analysed_voltage_parameters
            ),
            "parameters_without_valid_data": (
                self.parameters_without_valid_data
            ),
            "phase_neutral_parameters": (
                self.phase_neutral_parameters
            ),
            "phase_phase_parameters": (
                self.phase_phase_parameters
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

class VoltageAnalysisEngine:

    def __init__(
        self,
        dataset: Any,
    ) -> None:

        self.dataset = dataset

    # --------------------------------------------------------
    # BUILD
    # --------------------------------------------------------

    def build(self) -> VoltageAnalysis:

        voltage_parameters = [
            descriptor
            for descriptor
            in self.dataset.parameters.values()
            if descriptor.normalized_parameter
            == "voltage_rms"
        ]

        series_results: list[
            VoltageSeriesStatistics
        ] = []

        parameters_without_valid_data = 0

        phase_neutral_parameters = 0
        phase_phase_parameters = 0

        for descriptor in voltage_parameters:

            if descriptor.connection == "phase-neutral":
                phase_neutral_parameters += 1

            elif descriptor.connection == "phase-phase":
                phase_phase_parameters += 1

            series = self.dataset.values.get(
                descriptor.parameter_id
            )

            if series is None:
                raise ValueError(
                    "Voltage analysis could not find the "
                    f"value series for parameter "
                    f"{descriptor.parameter_id}."
                )

            result = self._analyse_series(
                descriptor=descriptor,
                series=series,
            )

            series_results.append(result)

            if result.valid_samples == 0:
                parameters_without_valid_data += 1

        series_results.sort(
            key=lambda item: (
                item.connection or "",
                item.source_column,
            )
        )

        analysed_voltage_parameters = (
            len(series_results)
            - parameters_without_valid_data
        )

        summary = self._build_summary(
            series_results
        )

        return VoltageAnalysis(
            source_file=str(
                self.dataset.source_file
            ),
            total_voltage_parameters=len(
                voltage_parameters
            ),
            analysed_voltage_parameters=(
                analysed_voltage_parameters
            ),
            parameters_without_valid_data=(
                parameters_without_valid_data
            ),
            phase_neutral_parameters=(
                phase_neutral_parameters
            ),
            phase_phase_parameters=(
                phase_phase_parameters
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
    ) -> VoltageSeriesStatistics:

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

            return VoltageSeriesStatistics(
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
        # Basic statistics
        # -----------------------------------------------------

        minimum = float(
            valid.min()
        )

        maximum = float(
            valid.max()
        )

        mean = float(
            valid.mean()
        )

        median = float(
            valid.median()
        )

        # Population standard deviation because the complete
        # measurement record is being analysed.
        standard_deviation = float(
            valid.std(ddof=0)
        )

        percentiles = np.percentile(
            valid.to_numpy(),
            [
                5,
                25,
                75,
                95,
                99,
            ],
        )

        # -----------------------------------------------------
        # Time information
        # -----------------------------------------------------

        valid_timestamped = (
            numeric.dropna()
        )

        index = valid_timestamped.index

        minimum_position = (
            valid_timestamped.argmin()
        )

        maximum_position = (
            valid_timestamped.argmax()
        )

        time_of_minimum = (
            index[minimum_position].isoformat()
            if len(index) > 0
            else None
        )

        time_of_maximum = (
            index[maximum_position].isoformat()
            if len(index) > 0
            else None
        )

        first_timestamp = (
            index[0].isoformat()
            if len(index) > 0
            else None
        )

        last_timestamp = (
            index[-1].isoformat()
            if len(index) > 0
            else None
        )

        duration_seconds = None

        if (
            first_timestamp is not None
            and last_timestamp is not None
        ):

            duration_seconds = (
                index[-1] - index[0]
            ).total_seconds()

        # -----------------------------------------------------
        # Sampling interval
        # -----------------------------------------------------

        sampling_seconds = (
            pd.Series(index)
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

        return VoltageSeriesStatistics(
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
                time_of_minimum
            ),
            time_of_maximum=(
                time_of_maximum
            ),

            first_value=float(
                valid.iloc[0]
            ),
            last_value=float(
                valid.iloc[-1]
            ),

            first_timestamp=(
                first_timestamp
            ),
            last_timestamp=(
                last_timestamp
            ),

            duration_seconds=(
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
        results: list[VoltageSeriesStatistics],
    ) -> dict[str, Any]:

        summary: dict[str, Any] = {}

        for connection in [
            "phase-neutral",
            "phase-phase",
        ]:

            connection_results = [
                result
                for result in results
                if result.connection
                == connection
                and result.valid_samples > 0
            ]

            if not connection_results:
                continue

            values = []

            for result in connection_results:

                if result.minimum is not None:
                    values.append(
                        result.minimum
                    )

                if result.maximum is not None:
                    values.append(
                        result.maximum
                    )

            summary[connection] = {
                "series_with_valid_data": len(
                    connection_results
                ),
                "overall_observed_minimum": (
                    min(values)
                    if values
                    else None
                ),
                "overall_observed_maximum": (
                    max(values)
                    if values
                    else None
                ),
            }

        return summary


# ============================================================
# SELF TEST
# ============================================================

def run_voltage_analysis_self_test(
    analysis: VoltageAnalysis,
) -> dict[str, Any]:

    errors: list[str] = []

    if (
        analysis.total_voltage_parameters
        != len(analysis.series_results)
    ):
        errors.append(
            "Voltage parameter count does not reconcile "
            "with voltage analysis results."
        )

    parameter_ids = [
        result.parameter_id
        for result in analysis.series_results
    ]

    if len(parameter_ids) != len(
        set(parameter_ids)
    ):
        errors.append(
            "Duplicate parameter IDs exist in voltage "
            "analysis results."
        )

    for result in analysis.series_results:

        if (
            result.valid_samples
            + result.missing_samples
            != result.total_samples
        ):
            errors.append(
                "Sample count reconciliation failed for "
                f"{result.parameter_id}."
            )

        if result.valid_samples > 0:

            if (
                result.minimum is None
                or result.maximum is None
                or result.mean is None
                or result.median is None
            ):
                errors.append(
                    "Required statistics are missing for "
                    f"{result.parameter_id}."
                )

            if (
                result.minimum is not None
                and result.maximum is not None
                and result.minimum
                > result.maximum
            ):
                errors.append(
                    "Minimum exceeds maximum for "
                    f"{result.parameter_id}."
                )

    return {
        "PASS": not errors,
        "errors": errors,
        "voltage_parameters": (
            analysis.total_voltage_parameters
        ),
        "analysed_parameters": (
            analysis.analysed_voltage_parameters
        ),
    }


# ============================================================
# PUBLIC RUNNER
# ============================================================

def run_voltage_analysis(
    dataset: Any,
    output_path: Path | str,
) -> VoltageAnalysis:

    engine = VoltageAnalysisEngine(
        dataset
    )

    analysis = engine.build()

    self_test = (
        run_voltage_analysis_self_test(
            analysis
        )
    )

    if not self_test["PASS"]:

        raise ValueError(
            "Voltage analysis self-test failed:\n"
            + "\n".join(
                self_test["errors"]
            )
        )

    analysis.save(
        output_path
    )

    print()
    print("=" * 72)
    print("VOLTAGE ANALYSIS")
    print("=" * 72)

    print()
    print("Dataset")
    print(
        f"  Source file              : "
        f"{analysis.source_file}"
    )
    print(
        f"  Voltage parameters      : "
        f"{analysis.total_voltage_parameters}"
    )
    print(
        f"  Parameters analysed     : "
        f"{analysis.analysed_voltage_parameters}"
    )
    print(
        f"  Parameters without data : "
        f"{analysis.parameters_without_valid_data}"
    )

    print()
    print("Voltage connections")

    print(
        f"  Phase-neutral parameters : "
        f"{analysis.phase_neutral_parameters}"
    )

    print(
        f"  Phase-phase parameters   : "
        f"{analysis.phase_phase_parameters}"
    )

    print()
    print("Self-test                 : "
          f"{'PASS' if self_test['PASS'] else 'FAIL'}")

    print()
    print("Voltage analysis written to:")
    print(
        f"  {output_path}"
    )

    return analysis