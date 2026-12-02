from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Optional
import json
import math

import pandas as pd


# ============================================================
# POWER ANALYSIS
# ============================================================
#
# Scope of this module:
#
#   Active Power
#       P1, P2, P3, PT
#
#   Reactive Power
#       N1, N2, N3, NT
#
#   Apparent Power
#       S1, S2, S3, ST
#
# The module operates ONLY on the normalized internal dataset.
#
# It does NOT:
#   - read analyser-specific column names directly
#   - assume a manufacturer
#   - assume a worksheet name
#   - assume a sampling interval
#   - calculate transformer loading
#   - calculate PF
#   - calculate demand
#   - introduce external limits
#   - infer causes
#
# ============================================================


# ============================================================
# CONSTANTS
# ============================================================

SUPPORTED_QUANTITIES = (
    "active_power",
    "reactive_power",
    "apparent_power",
)

SUPPORTED_SOURCE_UNITS = {
    "active_power": {"w"},
    "reactive_power": {"var"},
    "apparent_power": {"va"},
}

REPORTING_UNITS = {
    "active_power": "kW",
    "reactive_power": "kVAR",
    "apparent_power": "kVA",
}

CONVERSION_FACTORS = {
    "active_power": 0.001,
    "reactive_power": 0.001,
    "apparent_power": 0.001,
}


# ============================================================
# DATA CLASSES
# ============================================================

@dataclass
class PowerSeriesStatistics:
    """
    Statistical result for one normalized power parameter.
    """

    parameter_id: str

    source_file: str
    source_sheet: str
    source_column: str

    original_parameter: str
    normalized_parameter: str

    quantity: str
    phase: Optional[str]

    source_unit: str
    reporting_unit: str
    conversion_factor: float

    valid_sample_count: int
    missing_sample_count: int
    non_numeric_sample_count: int

    minimum: Optional[float]
    maximum: Optional[float]
    average: Optional[float]
    median: Optional[float]
    standard_deviation: Optional[float]
    range: Optional[float]

    minimum_timestamp: Optional[str]
    maximum_timestamp: Optional[str]
    peak_timestamp: Optional[str]

    first_timestamp: Optional[str]
    last_timestamp: Optional[str]

    sampling_interval_seconds: Optional[float]
    measurement_duration_seconds: Optional[float]

    data_quality_status: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PowerPhaseComparison:
    """
    Comparison of L1/L2/L3 values for a quantity.
    """

    quantity: str

    reporting_unit: str

    phase_values: dict[str, Optional[float]]

    minimum_phase: Optional[str]
    maximum_phase: Optional[str]

    phase_average_min: Optional[float]
    phase_average_max: Optional[float]

    phase_spread: Optional[float]

    phase_spread_percent_of_phase_average: Optional[float]

    total_value: Optional[float]

    sum_of_phase_values: Optional[float]

    total_vs_phase_sum_difference: Optional[float]

    total_vs_phase_sum_difference_percent: Optional[float]

    interpretation_status: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PowerAnalysis:
    """
    Complete power-analysis result.
    """

    source_file: str

    analysis_module: str

    analysis_version: str

    quantities: list[str]

    series: list[PowerSeriesStatistics]

    phase_comparisons: list[PowerPhaseComparison]

    summary: dict[str, Any]

    self_test: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_file": self.source_file,
            "analysis_module": self.analysis_module,
            "analysis_version": self.analysis_version,
            "quantities": self.quantities,
            "series": [
                item.to_dict()
                for item in self.series
            ],
            "phase_comparisons": [
                item.to_dict()
                for item in self.phase_comparisons
            ],
            "summary": self.summary,
            "self_test": self.self_test,
        }

    def save(self, output_path: Path | str) -> None:
        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with output_path.open(
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                self.to_dict(),
                f,
                indent=2,
                ensure_ascii=False,
                default=str,
            )


# ============================================================
# SAFE HELPERS
# ============================================================

def _safe_float(value: Any) -> Optional[float]:

    if value is None:
        return None

    try:

        number = float(value)

        if not math.isfinite(number):
            return None

        return number

    except (
        TypeError,
        ValueError,
    ):

        return None


def _safe_timestamp(value: Any) -> Optional[str]:

    if value is None:
        return None

    try:

        timestamp = pd.Timestamp(value)

        if pd.isna(timestamp):
            return None

        return timestamp.isoformat()

    except Exception:
        return str(value)


def _normalise_unit(unit: Any) -> str:

    if unit is None:
        return ""

    text = str(unit).strip().lower()

    text = text.replace(" ", "")
    text = text.replace("(", "")
    text = text.replace(")", "")

    return text


def _quantity_from_parameter(
    parameter: Any,
) -> Optional[str]:

    text = str(parameter or "").strip().lower()

    if text == "active_power":
        return "active_power"

    if text == "reactive_power":
        return "reactive_power"

    if text == "apparent_power":
        return "apparent_power"

    return None


def _reporting_unit(
    quantity: str,
) -> str:

    if quantity not in REPORTING_UNITS:

        raise ValueError(
            f"Unsupported power quantity: {quantity}"
        )

    return REPORTING_UNITS[quantity]


def _conversion_factor(
    quantity: str,
    source_unit: str,
) -> float:

    normalized_unit = _normalise_unit(source_unit)

    expected_units = SUPPORTED_SOURCE_UNITS.get(
        quantity,
        set(),
    )

    if normalized_unit not in expected_units:

        raise ValueError(
            "POWER UNIT MISMATCH\n"
            f"Quantity       : {quantity}\n"
            f"Source unit    : {source_unit}\n"
            f"Normalized unit: {normalized_unit}\n"
            f"Expected units : {sorted(expected_units)}"
        )

    return CONVERSION_FACTORS[quantity]


# ============================================================
# TIMESTAMP HELPERS
# ============================================================

def _sampling_statistics(
    timestamps: pd.Series,
) -> tuple[
    Optional[float],
    Optional[float],
    Optional[str],
    Optional[str],
]:

    if timestamps is None:
        return None, None, None, None

    ts = pd.to_datetime(
        timestamps,
        errors="coerce",
    ).dropna()

    if len(ts) == 0:
        return None, None, None, None

    ts = ts.sort_values()

    first_timestamp = _safe_timestamp(
        ts.iloc[0]
    )

    last_timestamp = _safe_timestamp(
        ts.iloc[-1]
    )

    duration_seconds = None

    if len(ts) >= 2:

        duration_seconds = (
            ts.iloc[-1] - ts.iloc[0]
        ).total_seconds()

    sampling_interval_seconds = None

    if len(ts) >= 2:

        differences = (
            ts.diff()
            .dropna()
            .dt.total_seconds()
        )

        differences = differences[
            differences > 0
        ]

        if len(differences) > 0:

            sampling_interval_seconds = float(
                differences.median()
            )

    return (
        sampling_interval_seconds,
        duration_seconds,
        first_timestamp,
        last_timestamp,
    )


# ============================================================
# SERIES EXTRACTION
# ============================================================

def _get_series_from_dataset(
    normalized_dataset,
    parameter_id: str,
) -> pd.Series:

    values = getattr(
        normalized_dataset,
        "values",
        None,
    )

    if values is None:

        raise ValueError(
            "Normalized dataset does not contain "
            "'values'."
        )

    if parameter_id not in values:

        raise KeyError(
            "Normalized parameter values not found.\n"
            f"Parameter ID: {parameter_id}"
        )

    series = values[parameter_id]

    if not isinstance(
        series,
        pd.Series,
    ):

        series = pd.Series(series)

    return series


def _get_timestamps_for_sheet(
    normalized_dataset,
    source_sheet: str,
) -> pd.Series:

    timestamps = getattr(
        normalized_dataset,
        "timestamps",
        None,
    )

    if timestamps is None:

        raise ValueError(
            "Normalized dataset does not contain "
            "'timestamps'."
        )

    if source_sheet not in timestamps:

        raise KeyError(
            "Timestamp series not found for sheet.\n"
            f"Sheet: {source_sheet}"
        )

    return timestamps[source_sheet]


# ============================================================
# SERIES ANALYSIS
# ============================================================

def _analyse_series(
    normalized_dataset,
    parameter_id: str,
    descriptor,
) -> PowerSeriesStatistics:

    quantity = _quantity_from_parameter(
        getattr(
            descriptor,
            "normalized_parameter",
            None,
        )
    )

    if quantity is None:

        raise ValueError(
            "Unsupported normalized power parameter.\n"
            f"Parameter ID: {parameter_id}\n"
            f"Normalized parameter: "
            f"{getattr(descriptor, 'normalized_parameter', None)}"
        )

    source_unit = str(
        getattr(
            descriptor,
            "unit",
            "",
        )
        or ""
    )

    reporting_unit = _reporting_unit(
        quantity
    )

    conversion_factor = _conversion_factor(
        quantity=quantity,
        source_unit=source_unit,
    )

    source_series = _get_series_from_dataset(
        normalized_dataset,
        parameter_id,
    )

    timestamps = _get_timestamps_for_sheet(
        normalized_dataset,
        getattr(
            descriptor,
            "source_sheet",
        ),
    )

    source_series = pd.Series(
        source_series
    ).reset_index(
        drop=True
    )

    timestamps = pd.Series(
        timestamps
    ).reset_index(
        drop=True
    )

    # --------------------------------------------------------
    # Align values and timestamps
    # --------------------------------------------------------

    if len(source_series) != len(timestamps):

        raise ValueError(
            "POWER SERIES / TIMESTAMP LENGTH MISMATCH\n"
            f"Parameter ID : {parameter_id}\n"
            f"Source sheet : {descriptor.source_sheet}\n"
            f"Values count : {len(source_series)}\n"
            f"Timestamp count: {len(timestamps)}"
        )

    # --------------------------------------------------------
    # Numeric conversion
    # --------------------------------------------------------

    numeric = pd.to_numeric(
        source_series,
        errors="coerce",
    )

    raw_non_null = (
        source_series.notna()
    )

    numeric_valid = numeric.notna()

    non_numeric_count = int(
        (
            raw_non_null
            & ~numeric_valid
        ).sum()
    )

    missing_count = int(
        (~raw_non_null).sum()
    )

    valid_count = int(
        numeric_valid.sum()
    )

    # --------------------------------------------------------
    # Convert to reporting units
    # --------------------------------------------------------

    converted = (
        numeric
        * conversion_factor
    )

    valid_values = converted[
        numeric_valid
    ]

    if valid_count > 0:

        minimum = float(
            valid_values.min()
        )

        maximum = float(
            valid_values.max()
        )

        average = float(
            valid_values.mean()
        )

        median = float(
            valid_values.median()
        )

        standard_deviation = float(
            valid_values.std(
                ddof=0
            )
        )

        value_range = (
            maximum - minimum
        )

        # ----------------------------------------------------
        # Peak timestamp
        # ----------------------------------------------------

        valid_mask = numeric_valid

        valid_timestamps = pd.to_datetime(
            timestamps[valid_mask],
            errors="coerce",
        )

        valid_converted = converted[
            valid_mask
        ]

        valid_timestamp_mask = (
            valid_timestamps.notna()
        )

        valid_timestamps = (
            valid_timestamps[
                valid_timestamp_mask
            ]
            .reset_index(drop=True)
        )

        valid_converted = (
            valid_converted[
                valid_timestamp_mask
            ]
            .reset_index(drop=True)
        )

        minimum_timestamp = None
        maximum_timestamp = None
        peak_timestamp = None

        if len(valid_converted) > 0:

            min_position = (
                valid_converted.idxmin()
            )

            max_position = (
                valid_converted.idxmax()
            )

            minimum_timestamp = _safe_timestamp(
                valid_timestamps.iloc[
                    min_position
                ]
            )

            maximum_timestamp = _safe_timestamp(
                valid_timestamps.iloc[
                    max_position
                ]
            )

            peak_timestamp = maximum_timestamp

    else:

        minimum = None
        maximum = None
        average = None
        median = None
        standard_deviation = None
        value_range = None

        minimum_timestamp = None
        maximum_timestamp = None
        peak_timestamp = None

    # --------------------------------------------------------
    # Time statistics
    # --------------------------------------------------------

    (
        sampling_interval_seconds,
        measurement_duration_seconds,
        first_timestamp,
        last_timestamp,
    ) = _sampling_statistics(
        timestamps
    )

    # --------------------------------------------------------
    # Data quality
    # --------------------------------------------------------

    if valid_count == 0:

        data_quality_status = (
            "NO_VALID_NUMERIC_DATA"
        )

    elif non_numeric_count > 0:

        data_quality_status = (
            "VALID_WITH_NON_NUMERIC_VALUES"
        )

    elif missing_count > 0:

        data_quality_status = (
            "VALID_WITH_MISSING_VALUES"
        )

    else:

        data_quality_status = "VALID"

    return PowerSeriesStatistics(
        parameter_id=parameter_id,

        source_file=str(
            getattr(
                descriptor,
                "source_file",
                normalized_dataset.source_file,
            )
        ),

        source_sheet=str(
            descriptor.source_sheet
        ),

        source_column=str(
            descriptor.source_column
        ),

        original_parameter=str(
            descriptor.original_parameter
        ),

        normalized_parameter=str(
            descriptor.normalized_parameter
        ),

        quantity=quantity,

        phase=getattr(
            descriptor,
            "phase",
            None,
        ),

        source_unit=source_unit,

        reporting_unit=reporting_unit,

        conversion_factor=conversion_factor,

        valid_sample_count=valid_count,

        missing_sample_count=missing_count,

        non_numeric_sample_count=(
            non_numeric_count
        ),

        minimum=minimum,

        maximum=maximum,

        average=average,

        median=median,

        standard_deviation=(
            standard_deviation
        ),

        range=value_range,

        minimum_timestamp=(
            minimum_timestamp
        ),

        maximum_timestamp=(
            maximum_timestamp
        ),

        peak_timestamp=peak_timestamp,

        first_timestamp=first_timestamp,

        last_timestamp=last_timestamp,

        sampling_interval_seconds=(
            sampling_interval_seconds
        ),

        measurement_duration_seconds=(
            measurement_duration_seconds
        ),

        data_quality_status=(
            data_quality_status
        ),
    )


# ============================================================
# PHASE COMPARISON
# ============================================================

def _phase_comparison(
    quantity: str,
    series_results: list[
        PowerSeriesStatistics
    ],
    total_result: Optional[
        PowerSeriesStatistics
    ],
) -> PowerPhaseComparison:

    phase_results = {
        result.phase: result
        for result in series_results
        if result.phase in {
            "L1",
            "L2",
            "L3",
        }
    }

    phase_values = {
        phase: (
            result.average
            if result is not None
            else None
        )
        for phase, result in phase_results.items()
    }

    complete_values = {
        phase: value
        for phase, value in phase_values.items()
        if value is not None
    }

    if not complete_values:

        return PowerPhaseComparison(
            quantity=quantity,

            reporting_unit=_reporting_unit(
                quantity
            ),

            phase_values=phase_values,

            minimum_phase=None,

            maximum_phase=None,

            phase_average_min=None,

            phase_average_max=None,

            phase_spread=None,

            phase_spread_percent_of_phase_average=None,

            total_value=(
                total_result.average
                if total_result is not None
                else None
            ),

            sum_of_phase_values=None,

            total_vs_phase_sum_difference=None,

            total_vs_phase_sum_difference_percent=None,

            interpretation_status=(
                "INSUFFICIENT_PHASE_DATA"
            ),
        )

    minimum_phase = min(
        complete_values,
        key=complete_values.get,
    )

    maximum_phase = max(
        complete_values,
        key=complete_values.get,
    )

    phase_min = min(
        complete_values.values()
    )

    phase_max = max(
        complete_values.values()
    )

    phase_spread = (
        phase_max - phase_min
    )

    phase_average = (
        sum(complete_values.values())
        / len(complete_values)
    )

    if phase_average != 0:

        phase_spread_percent = (
            phase_spread
            / abs(phase_average)
            * 100.0
        )

    else:

        phase_spread_percent = None

    sum_of_phase_values = (
        sum(complete_values.values())
    )

    total_value = (
        total_result.average
        if total_result is not None
        else None
    )

    total_difference = None
    total_difference_percent = None

    if (
        total_value is not None
        and sum_of_phase_values is not None
    ):

        total_difference = (
            total_value
            - sum_of_phase_values
        )

        if sum_of_phase_values != 0:

            total_difference_percent = (
                total_difference
                / abs(sum_of_phase_values)
                * 100.0
            )

    if len(complete_values) == 3:

        interpretation_status = (
            "THREE_PHASE_DATA_AVAILABLE"
        )

    else:

        interpretation_status = (
            "PARTIAL_PHASE_DATA"
        )

    return PowerPhaseComparison(
        quantity=quantity,

        reporting_unit=_reporting_unit(
            quantity
        ),

        phase_values=phase_values,

        minimum_phase=minimum_phase,

        maximum_phase=maximum_phase,

        phase_average_min=phase_min,

        phase_average_max=phase_max,

        phase_spread=phase_spread,

        phase_spread_percent_of_phase_average=(
            phase_spread_percent
        ),

        total_value=total_value,

        sum_of_phase_values=(
            sum_of_phase_values
        ),

        total_vs_phase_sum_difference=(
            total_difference
        ),

        total_vs_phase_sum_difference_percent=(
            total_difference_percent
        ),

        interpretation_status=(
            interpretation_status
        ),
    )


# ============================================================
# POWER ANALYSIS ENGINE
# ============================================================

class PowerAnalysisEngine:
    """
    Performs power analysis on the normalized dataset.
    """

    ANALYSIS_VERSION = "M1.2"

    def __init__(
        self,
        normalized_dataset,
    ):

        self.normalized_dataset = (
            normalized_dataset
        )

    # --------------------------------------------------------
    # SELECT POWER PARAMETERS
    # --------------------------------------------------------

    def _power_descriptors(self):

        parameters = getattr(
            self.normalized_dataset,
            "parameters",
            {},
        )

        selected = []

        for parameter_id, descriptor in (
            parameters.items()
        ):

            normalized_parameter = (
                str(
                    getattr(
                        descriptor,
                        "normalized_parameter",
                        "",
                    )
                )
                .strip()
                .lower()
            )

            if normalized_parameter in (
                SUPPORTED_QUANTITIES
            ):

                status = str(
                    getattr(
                        descriptor,
                        "status",
                        "measured",
                    )
                ).lower()

                if status != "measured":

                    continue

                selected.append(
                    (
                        parameter_id,
                        descriptor,
                    )
                )

        return selected

    # --------------------------------------------------------
    # ANALYSE
    # --------------------------------------------------------

    def analyse(self) -> PowerAnalysis:

        selected = (
            self._power_descriptors()
        )

        if not selected:

            raise ValueError(
                "NO POWER PARAMETERS AVAILABLE\n"
                "The normalized dataset contains no "
                "validated measured active, reactive, "
                "or apparent power parameters."
            )

        series_results = []

        for parameter_id, descriptor in selected:

            result = _analyse_series(
                normalized_dataset=(
                    self.normalized_dataset
                ),

                parameter_id=parameter_id,

                descriptor=descriptor,
            )

            series_results.append(
                result
            )

        # ----------------------------------------------------
        # Phase comparisons
        # ----------------------------------------------------

        phase_comparisons = []

        for quantity in (
            SUPPORTED_QUANTITIES
        ):

            quantity_results = [
                result
                for result in series_results
                if result.quantity
                == quantity
            ]

            if not quantity_results:
                continue

            phase_results = [
                result
                for result in quantity_results
                if result.phase
                in {
                    "L1",
                    "L2",
                    "L3",
                }
            ]

            total_results = [
                result
                for result in quantity_results
                if str(
                    result.phase
                ).lower()
                == "total"
            ]

            total_result = (
                total_results[0]
                if total_results
                else None
            )

            comparison = _phase_comparison(
                quantity=quantity,

                series_results=(
                    phase_results
                ),

                total_result=total_result,
            )

            phase_comparisons.append(
                comparison
            )

        # ----------------------------------------------------
        # Summary
        # ----------------------------------------------------

        summary = self._build_summary(
            series_results
        )

        # ----------------------------------------------------
        # Self-test
        # ----------------------------------------------------

        self_test = {
            "PASS": True,
            "checks": {},
            "errors": [],
        }

        result = PowerAnalysis(
            source_file=str(
                self.normalized_dataset.source_file
            ),

            analysis_module=(
                "power_analysis"
            ),

            analysis_version=(
                self.ANALYSIS_VERSION
            ),

            quantities=[
                quantity
                for quantity in (
                    SUPPORTED_QUANTITIES
                )
                if any(
                    item.quantity
                    == quantity
                    for item in series_results
                )
            ],

            series=series_results,

            phase_comparisons=(
                phase_comparisons
            ),

            summary=summary,

            self_test=self_test,
        )

        self_test = run_power_analysis_self_test(
            result
        )

        result.self_test = self_test

        if not self_test["PASS"]:

            raise AssertionError(
                "POWER ANALYSIS SELF-TEST FAILED\n"
                + "\n".join(
                    self_test["errors"]
                )
            )

        return result

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    def _build_summary(
        self,
        series_results,
    ) -> dict[str, Any]:

        summary = {
            "series_count": len(
                series_results
            ),

            "valid_series_count": sum(
                1
                for result in series_results
                if result.valid_sample_count
                > 0
            ),

            "no_data_series_count": sum(
                1
                for result in series_results
                if result.valid_sample_count
                == 0
            ),

            "active_power_series": 0,
            "reactive_power_series": 0,
            "apparent_power_series": 0,

            "reporting_units": {
                "active_power": "kW",
                "reactive_power": "kVAR",
                "apparent_power": "kVA",
            },
        }

        for result in series_results:

            if result.quantity == (
                "active_power"
            ):

                summary[
                    "active_power_series"
                ] += 1

            elif result.quantity == (
                "reactive_power"
            ):

                summary[
                    "reactive_power_series"
                ] += 1

            elif result.quantity == (
                "apparent_power"
            ):

                summary[
                    "apparent_power_series"
                ] += 1

        return summary


# ============================================================
# SELF TEST
# ============================================================

def run_power_analysis_self_test(
    analysis: PowerAnalysis,
) -> dict[str, Any]:

    checks = {}
    errors = []

    # --------------------------------------------------------
    # CHECK 1 — SERIES EXIST
    # --------------------------------------------------------

    checks["series_exist"] = (
        len(analysis.series) > 0
    )

    if not checks["series_exist"]:

        errors.append(
            "No power-analysis series were produced."
        )

    # --------------------------------------------------------
    # CHECK 2 — SUPPORTED QUANTITIES
    # --------------------------------------------------------

    unsupported_quantities = [
        result.quantity
        for result in analysis.series
        if result.quantity
        not in SUPPORTED_QUANTITIES
    ]

    checks[
        "supported_quantities"
    ] = (
        len(unsupported_quantities)
        == 0
    )

    if unsupported_quantities:

        errors.append(
            "Unsupported quantities found: "
            + str(
                unsupported_quantities
            )
        )

    # --------------------------------------------------------
    # CHECK 3 — UNIT CONVERSION
    # --------------------------------------------------------

    conversion_ok = True

    for result in analysis.series:

        expected_unit = REPORTING_UNITS[
            result.quantity
        ]

        expected_factor = (
            CONVERSION_FACTORS[
                result.quantity
            ]
        )

        if result.reporting_unit != (
            expected_unit
        ):

            conversion_ok = False

            errors.append(
                "POWER REPORTING UNIT MISMATCH\n"
                f"Parameter ID: "
                f"{result.parameter_id}\n"
                f"Actual: "
                f"{result.reporting_unit}\n"
                f"Expected: "
                f"{expected_unit}"
            )

        if not math.isclose(
            result.conversion_factor,
            expected_factor,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):

            conversion_ok = False

            errors.append(
                "POWER CONVERSION FACTOR MISMATCH\n"
                f"Parameter ID: "
                f"{result.parameter_id}\n"
                f"Actual: "
                f"{result.conversion_factor}\n"
                f"Expected: "
                f"{expected_factor}"
            )

    checks[
        "unit_conversion"
    ] = conversion_ok

    # --------------------------------------------------------
    # CHECK 4 — STATISTICAL CONSISTENCY
    # --------------------------------------------------------

    statistics_ok = True

    for result in analysis.series:

        values = [
            result.minimum,
            result.maximum,
            result.average,
            result.median,
            result.standard_deviation,
            result.range,
        ]

        if result.valid_sample_count > 0:

            if any(
                value is None
                for value in values
            ):

                statistics_ok = False

                errors.append(
                    "Missing calculated statistic "
                    f"for parameter "
                    f"{result.parameter_id}"
                )

            if (
                result.minimum is not None
                and result.maximum is not None
                and result.minimum
                > result.maximum
            ):

                statistics_ok = False

                errors.append(
                    "Minimum exceeds maximum "
                    f"for parameter "
                    f"{result.parameter_id}"
                )

            if (
                result.range is not None
                and result.minimum is not None
                and result.maximum is not None
            ):

                expected_range = (
                    result.maximum
                    - result.minimum
                )

                if not math.isclose(
                    result.range,
                    expected_range,
                    rel_tol=1e-10,
                    abs_tol=1e-10,
                ):

                    statistics_ok = False

                    errors.append(
                        "Range calculation mismatch "
                        f"for parameter "
                        f"{result.parameter_id}"
                    )

    checks[
        "statistical_consistency"
    ] = statistics_ok

    # --------------------------------------------------------
    # CHECK 5 — SAMPLE COUNTS
    # --------------------------------------------------------

    sample_counts_ok = True

    for result in analysis.series:

        total_count = (
            result.valid_sample_count
            + result.missing_sample_count
            + result.non_numeric_sample_count
        )

        if total_count <= 0:

            sample_counts_ok = False

            errors.append(
                "Invalid sample count "
                f"for parameter "
                f"{result.parameter_id}"
            )

    checks[
        "sample_counts"
    ] = sample_counts_ok

    # --------------------------------------------------------
    # CHECK 6 — PHASE COMPARISONS
    # --------------------------------------------------------

    phase_comparison_ok = True

    for comparison in (
        analysis.phase_comparisons
    ):

        values = [
            value
            for value in (
                comparison.phase_values.values()
            )
            if value is not None
        ]

        if values:

            expected_min = min(
                values
            )

            expected_max = max(
                values
            )

            if (
                comparison.phase_average_min
                is not None
                and not math.isclose(
                    comparison.phase_average_min,
                    expected_min,
                    rel_tol=1e-10,
                    abs_tol=1e-10,
                )
            ):

                phase_comparison_ok = False

                errors.append(
                    "Phase minimum mismatch "
                    f"for quantity "
                    f"{comparison.quantity}"
                )

            if (
                comparison.phase_average_max
                is not None
                and not math.isclose(
                    comparison.phase_average_max,
                    expected_max,
                    rel_tol=1e-10,
                    abs_tol=1e-10,
                )
            ):

                phase_comparison_ok = False

                errors.append(
                    "Phase maximum mismatch "
                    f"for quantity "
                    f"{comparison.quantity}"
                )

    checks[
        "phase_comparisons"
    ] = phase_comparison_ok

    # --------------------------------------------------------
    # FINAL
    # --------------------------------------------------------

    passed = (
        len(errors) == 0
    )

    return {
        "PASS": passed,
        "checks": checks,
        "errors": errors,
    }


# ============================================================
# PUBLIC RUNNER
# ============================================================

def run_power_analysis(
    dataset,
    output_path: Optional[Path | str] = None,
) -> PowerAnalysis:
    """
    Public entry point used by main.py.

    Parameters
    ----------
    dataset:
        Validated NormalizedDataset object.

    output_path:
        Optional JSON output path.

    Returns
    -------
    PowerAnalysis
    """

    engine = PowerAnalysisEngine(
        normalized_dataset=dataset
    )

    analysis = engine.analyse()

    if output_path is not None:
        analysis.save(output_path)

    return analysis