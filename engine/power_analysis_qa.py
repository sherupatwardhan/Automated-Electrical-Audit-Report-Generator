from __future__ import annotations

"""
POWER ANALYSIS QA
=================

Independent QA for the M1 Power Analysis module.

Purpose
-------
Verify that the results produced by power_analysis.py are consistent
with the original analyser workbook.

The QA module deliberately does NOT depend on the calculations performed
by PowerAnalysisEngine for its verification calculations.

It independently reads the source workbook and checks:

    1. Source parameter exists.
    2. Source column exists.
    3. Source unit is consistent.
    4. Reporting unit is consistent.
    5. Conversion factor is correct.
    6. Source valid sample count is consistent.
    7. Converted minimum is consistent.
    8. Converted maximum is consistent.
    9. Converted average is consistent.
   10. Converted median is consistent.
   11. Converted standard deviation is consistent.
   12. Timestamp range is consistent where available.
   13. Sampling interval is consistent where available.

Important
---------
The source workbook contains power measurements in their original units:

    Active power     -> W
    Reactive power   -> var
    Apparent power   -> VA

The Power Analysis module reports them as:

    Active power     -> kW
    Reactive power   -> kVAR
    Apparent power   -> kVA

Therefore the QA module must independently calculate the source
statistics first and then independently apply the unit conversion
before comparing them with power_analysis.json.

Example:

    Source minimum:
        25959 W

    Independent QA conversion:
        25959 × 0.001 = 25.959 kW

    Power Analysis result:
        25.959 kW

    Comparison:
        PASS

The QA module must NOT compare 25959 directly with 25.959.

This module does not introduce:
    - engineering limits
    - transformer ratings
    - causes
    - savings
    - compliance conclusions
    - demand conclusions
    - power-factor conclusions

It verifies calculations only.
"""

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Optional

import json
import math

import pandas as pd


# ============================================================
# CONSTANTS
# ============================================================

MODULE_NAME = "power_analysis_qa"
MODULE_VERSION = "1.2.0"

TOLERANCE_RELATIVE = 1e-9
TOLERANCE_ABSOLUTE = 1e-10


# ============================================================
# POWER CONVERSION DEFINITIONS
# ============================================================

POWER_CONVERSIONS = {
    "active_power": {
        "source_unit": "w",
        "reporting_unit": "kW",
        "factor": 0.001,
    },

    "reactive_power": {
        "source_unit": "var",
        "reporting_unit": "kVAR",
        "factor": 0.001,
    },

    "apparent_power": {
        "source_unit": "va",
        "reporting_unit": "kVA",
        "factor": 0.001,
    },
}


# ============================================================
# DATA CLASSES
# ============================================================

@dataclass
class PowerQAResult:
    parameter_id: str

    source_sheet: str
    source_column: str

    quantity: str
    phase: str

    status: str

    source_unit_check: str
    reporting_unit_check: str
    conversion_factor_check: str

    sample_count_check: str
    minimum_check: str
    maximum_check: str
    average_check: str
    median_check: str
    standard_deviation_check: str

    timestamp_check: str
    sampling_interval_check: str

    errors: list[str]
    warnings: list[str]


@dataclass
class PowerAnalysisQA:
    module: str
    module_version: str

    source_file: str
    analysis_file: str

    analysis_parameter_count: int
    checked_parameter_count: int

    passed_parameter_count: int
    warning_parameter_count: int
    failed_parameter_count: int

    overall_status: str

    results: list[PowerQAResult]

    errors: list[str]
    warnings: list[str]


# ============================================================
# BASIC HELPERS
# ============================================================

def _safe_float(
    value: Any,
) -> Optional[float]:
    """
    Convert a value to finite float.

    Returns None for:
        - None
        - non-numeric values
        - NaN
        - infinity
    """

    if value is None:
        return None

    try:
        result = float(value)

    except (
        TypeError,
        ValueError,
    ):
        return None

    if not math.isfinite(result):
        return None

    return result


def _normalise_unit(
    value: Any,
) -> str:
    """
    Normalize unit text for comparison.
    """

    if value is None:
        return ""

    return str(
        value
    ).strip().lower()


def _values_close(
    actual: Any,
    expected: Any,
    rel_tol: float = TOLERANCE_RELATIVE,
    abs_tol: float = TOLERANCE_ABSOLUTE,
) -> bool:
    """
    Compare numeric values safely.
    """

    actual_float = _safe_float(
        actual
    )

    expected_float = _safe_float(
        expected
    )

    if (
        actual_float is None
        and expected_float is None
    ):
        return True

    if (
        actual_float is None
        or expected_float is None
    ):
        return False

    return math.isclose(
        actual_float,
        expected_float,
        rel_tol=rel_tol,
        abs_tol=abs_tol,
    )


def _timestamp_to_iso(
    value: Any,
) -> Optional[str]:
    """
    Convert timestamp-like value to ISO-8601 string.
    """

    if value is None:
        return None

    try:
        timestamp = pd.Timestamp(
            value
        )

    except Exception:
        return None

    if pd.isna(timestamp):
        return None

    return timestamp.isoformat()


# ============================================================
# FILE LOADERS
# ============================================================

def _load_analysis(
    analysis_file: Path,
) -> dict[str, Any]:
    """
    Load power_analysis.json.
    """

    with analysis_file.open(
        "r",
        encoding="utf-8",
    ) as handle:

        return json.load(
            handle
        )


def _load_source_sheet(
    source_file: Path,
    sheet_name: str,
) -> pd.DataFrame:
    """
    Load the source worksheet.

    The M1 workbook uses the second Excel row
    as the column header, therefore header=1.
    """

    return pd.read_excel(
        source_file,
        sheet_name=sheet_name,
        header=1,
    )


# ============================================================
# TIMESTAMP HANDLING
# ============================================================

def _build_timestamp_series(
    dataframe: pd.DataFrame,
) -> Optional[pd.Series]:
    """
    Independently construct timestamps from Date: and Time: columns.
    """

    date_column = None
    time_column = None

    for column in dataframe.columns:

        column_text = str(
            column
        ).strip()

        if (
            column_text.lower()
            == "date:"
        ):

            date_column = column

        elif (
            column_text.lower()
            == "time:"
        ):

            time_column = column

    if (
        date_column is None
        or time_column is None
    ):

        return None

    date_values = dataframe[
        date_column
    ]

    time_values = dataframe[
        time_column
    ]

    combined = []

    for (
        date_value,
        time_value,
    ) in zip(
        date_values,
        time_values,
    ):

        if pd.isna(
            date_value
        ):

            combined.append(
                pd.NaT
            )

            continue

        try:

            date_part = pd.Timestamp(
                date_value
            ).date()

            if isinstance(
                time_value,
                pd.Timestamp,
            ):

                time_part = (
                    time_value.time()
                )

            elif hasattr(
                time_value,
                "time",
            ):

                time_part = (
                    time_value.time()
                )

            else:

                time_part = pd.Timestamp(
                    str(time_value)
                ).time()

            combined.append(
                pd.Timestamp.combine(
                    date_part,
                    time_part,
                )
            )

        except Exception:

            combined.append(
                pd.NaT
            )

    return pd.Series(
        combined,
        index=dataframe.index,
    )


def _sampling_interval(
    timestamps: pd.Series,
) -> Optional[float]:
    """
    Independently determine the median sampling interval in seconds.
    """

    valid = pd.to_datetime(
        timestamps,
        errors="coerce",
    ).dropna()

    if len(valid) < 2:
        return None

    differences = (
        valid.sort_values()
        .diff()
        .dropna()
        .dt.total_seconds()
    )

    differences = differences[
        differences > 0
    ]

    if differences.empty:
        return None

    return float(
        differences.median()
    )


# ============================================================
# INDEPENDENT SOURCE STATISTICS
# ============================================================

def _numeric_statistics(
    series: pd.Series,
) -> dict[str, Any]:
    """
    Independently calculate source statistics.

    Standard deviation is population standard deviation
    (ddof=0), matching the M1 statistical convention.
    """

    numeric = pd.to_numeric(
        series,
        errors="coerce",
    )

    valid = numeric.dropna()

    if valid.empty:

        return {
            "valid_count": 0,
            "minimum": None,
            "maximum": None,
            "average": None,
            "median": None,
            "std_dev": None,
        }

    return {
        "valid_count": int(
            valid.count()
        ),

        "minimum": _safe_float(
            valid.min()
        ),

        "maximum": _safe_float(
            valid.max()
        ),

        "average": _safe_float(
            valid.mean()
        ),

        "median": _safe_float(
            valid.median()
        ),

        "std_dev": _safe_float(
            valid.std(
                ddof=0
            )
        ),
    }


def _convert_statistics(
    statistics: dict[str, Any],
    conversion_factor: float,
) -> dict[str, Any]:
    """
    Independently convert source statistics into the reporting unit.

    This is critical.

    Example:

        25959 W × 0.001 = 25.959 kW

    The same conversion applies to:

        minimum
        maximum
        average
        median
        standard deviation
    """

    converted = {}

    for key in (
        "minimum",
        "maximum",
        "average",
        "median",
        "std_dev",
    ):

        value = statistics.get(
            key
        )

        if value is None:

            converted[key] = None

        else:

            converted[key] = (
                float(value)
                * conversion_factor
            )

    converted[
        "valid_count"
    ] = statistics.get(
        "valid_count",
        0,
    )

    return converted


# ============================================================
# TIMESTAMP COMPARISON
# ============================================================

def _timestamps_equivalent(
    actual: Any,
    expected: Any,
) -> bool:
    """
    Compare two timestamp values by converting both
    to pandas timestamps.

    This avoids false failures caused by harmless
    string-format differences.
    """

    if (
        actual is None
        and expected is None
    ):
        return True

    if (
        actual is None
        or expected is None
    ):
        return False

    try:

        actual_timestamp = pd.Timestamp(
            actual
        )

        expected_timestamp = pd.Timestamp(
            expected
        )

    except Exception:

        return False

    if (
        pd.isna(actual_timestamp)
        or pd.isna(expected_timestamp)
    ):

        return False

    return (
        actual_timestamp
        == expected_timestamp
    )


# ============================================================
# INDIVIDUAL PARAMETER QA
# ============================================================

def _check_parameter(
    source_file: Path,
    analysis_item: dict[str, Any],
) -> PowerQAResult:
    """
    Independently verify one power-analysis series.
    """

    parameter_id = str(
        analysis_item.get(
            "parameter_id",
            "",
        )
    )

    source_sheet = str(
        analysis_item.get(
            "source_sheet",
            "",
        )
    )

    source_column = str(
        analysis_item.get(
            "source_column",
            "",
        )
    )

    quantity = str(
        analysis_item.get(
            "quantity",
            "",
        )
    )

    phase = str(
        analysis_item.get(
            "phase",
            "",
        )
    )

    errors: list[str] = []
    warnings: list[str] = []

    checks = {
        "source_unit_check": "NOT_CHECKED",
        "reporting_unit_check": "NOT_CHECKED",
        "conversion_factor_check": "NOT_CHECKED",
        "sample_count_check": "NOT_CHECKED",
        "minimum_check": "NOT_CHECKED",
        "maximum_check": "NOT_CHECKED",
        "average_check": "NOT_CHECKED",
        "median_check": "NOT_CHECKED",
        "standard_deviation_check": "NOT_CHECKED",
        "timestamp_check": "NOT_CHECKED",
        "sampling_interval_check": "NOT_CHECKED",
    }

    # --------------------------------------------------------
    # Quantity validation
    # --------------------------------------------------------

    if quantity not in POWER_CONVERSIONS:

        errors.append(
            "Unsupported power quantity: "
            f"{quantity!r}"
        )

        return PowerQAResult(
            parameter_id=parameter_id,
            source_sheet=source_sheet,
            source_column=source_column,
            quantity=quantity,
            phase=phase,
            status="FAIL",
            **checks,
            errors=errors,
            warnings=warnings,
        )

    conversion = POWER_CONVERSIONS[
        quantity
    ]

    # --------------------------------------------------------
    # Load source worksheet
    # --------------------------------------------------------

    try:

        dataframe = _load_source_sheet(
            source_file,
            source_sheet,
        )

    except Exception as exc:

        errors.append(
            "Unable to load source worksheet "
            f"{source_sheet!r}: {exc}"
        )

        return PowerQAResult(
            parameter_id=parameter_id,
            source_sheet=source_sheet,
            source_column=source_column,
            quantity=quantity,
            phase=phase,
            status="FAIL",
            **checks,
            errors=errors,
            warnings=warnings,
        )

    # --------------------------------------------------------
    # Source column validation
    # --------------------------------------------------------

    if source_column not in dataframe.columns:

        errors.append(
            f"Source column {source_column!r} "
            f"not found in worksheet "
            f"{source_sheet!r}."
        )

        return PowerQAResult(
            parameter_id=parameter_id,
            source_sheet=source_sheet,
            source_column=source_column,
            quantity=quantity,
            phase=phase,
            status="FAIL",
            **checks,
            errors=errors,
            warnings=warnings,
        )

    # --------------------------------------------------------
    # Unit checks
    # --------------------------------------------------------

    analysis_source_unit = (
        _normalise_unit(
            analysis_item.get(
                "source_unit"
            )
        )
    )

    expected_source_unit = (
        conversion[
            "source_unit"
        ]
    )

    if (
        analysis_source_unit
        == expected_source_unit
    ):

        checks[
            "source_unit_check"
        ] = "PASS"

    else:

        checks[
            "source_unit_check"
        ] = "FAIL"

        errors.append(
            "Source unit mismatch: "
            f"analysis={analysis_source_unit!r}, "
            f"expected={expected_source_unit!r}"
        )

    analysis_reporting_unit = (
        str(
            analysis_item.get(
                "reporting_unit"
            )
        ).strip()
        if analysis_item.get(
            "reporting_unit"
        ) is not None
        else ""
    )

    expected_reporting_unit = (
        conversion[
            "reporting_unit"
        ]
    )

    if (
        analysis_reporting_unit
        == expected_reporting_unit
    ):

        checks[
            "reporting_unit_check"
        ] = "PASS"

    else:

        checks[
            "reporting_unit_check"
        ] = "FAIL"

        errors.append(
            "Reporting unit mismatch: "
            f"analysis={analysis_reporting_unit!r}, "
            f"expected={expected_reporting_unit!r}"
        )

    # --------------------------------------------------------
    # Conversion factor check
    # --------------------------------------------------------

    actual_factor = _safe_float(
        analysis_item.get(
            "conversion_factor"
        )
    )

    expected_factor = (
        conversion[
            "factor"
        ]
    )

    if _values_close(
        actual_factor,
        expected_factor,
    ):

        checks[
            "conversion_factor_check"
        ] = "PASS"

    else:

        checks[
            "conversion_factor_check"
        ] = "FAIL"

        errors.append(
            "Conversion factor mismatch: "
            f"analysis={actual_factor!r}, "
            f"expected={expected_factor!r}"
        )

    # --------------------------------------------------------
    # Independently calculate source statistics
    # --------------------------------------------------------

    source_series = dataframe[
        source_column
    ]

    source_statistics = _numeric_statistics(
        source_series
    )

    # --------------------------------------------------------
    # Independently convert statistics
    # --------------------------------------------------------

    expected_reporting_statistics = (
        _convert_statistics(
            source_statistics,
            expected_factor,
        )
    )

    # --------------------------------------------------------
    # Valid sample count
    # --------------------------------------------------------

    analysis_valid_count = int(
        analysis_item.get(
            "valid_sample_count",
            -1,
        )
    )

    expected_valid_count = int(
        expected_reporting_statistics[
            "valid_count"
        ]
    )

    if (
        analysis_valid_count
        == expected_valid_count
    ):

        checks[
            "sample_count_check"
        ] = "PASS"

    else:

        checks[
            "sample_count_check"
        ] = "FAIL"

        errors.append(
            "Valid sample count mismatch: "
            f"analysis={analysis_valid_count}, "
            f"source={expected_valid_count}"
        )

    # --------------------------------------------------------
    # Minimum
    # --------------------------------------------------------

    expected_minimum = (
        expected_reporting_statistics[
            "minimum"
        ]
    )

    if _values_close(
        analysis_item.get(
            "minimum"
        ),
        expected_minimum,
    ):

        checks[
            "minimum_check"
        ] = "PASS"

    else:

        checks[
            "minimum_check"
        ] = "FAIL"

        errors.append(
            "Minimum mismatch after unit conversion: "
            f"analysis={analysis_item.get('minimum')!r} "
            f"{analysis_reporting_unit}, "
            f"independent_expected={expected_minimum!r} "
            f"{expected_reporting_unit}"
        )

    # --------------------------------------------------------
    # Maximum
    # --------------------------------------------------------

    expected_maximum = (
        expected_reporting_statistics[
            "maximum"
        ]
    )

    if _values_close(
        analysis_item.get(
            "maximum"
        ),
        expected_maximum,
    ):

        checks[
            "maximum_check"
        ] = "PASS"

    else:

        checks[
            "maximum_check"
        ] = "FAIL"

        errors.append(
            "Maximum mismatch after unit conversion: "
            f"analysis={analysis_item.get('maximum')!r} "
            f"{analysis_reporting_unit}, "
            f"independent_expected={expected_maximum!r} "
            f"{expected_reporting_unit}"
        )

    # --------------------------------------------------------
    # Average
    # --------------------------------------------------------

    expected_average = (
        expected_reporting_statistics[
            "average"
        ]
    )

    if _values_close(
        analysis_item.get(
            "average"
        ),
        expected_average,
    ):

        checks[
            "average_check"
        ] = "PASS"

    else:

        checks[
            "average_check"
        ] = "FAIL"

        errors.append(
            "Average mismatch after unit conversion: "
            f"analysis={analysis_item.get('average')!r} "
            f"{analysis_reporting_unit}, "
            f"independent_expected={expected_average!r} "
            f"{expected_reporting_unit}"
        )

    # --------------------------------------------------------
    # Median
    # --------------------------------------------------------

    expected_median = (
        expected_reporting_statistics[
            "median"
        ]
    )

    if _values_close(
        analysis_item.get(
            "median"
        ),
        expected_median,
    ):

        checks[
            "median_check"
        ] = "PASS"

    else:

        checks[
            "median_check"
        ] = "FAIL"

        errors.append(
            "Median mismatch after unit conversion: "
            f"analysis={analysis_item.get('median')!r} "
            f"{analysis_reporting_unit}, "
            f"independent_expected={expected_median!r} "
            f"{expected_reporting_unit}"
        )

    # --------------------------------------------------------
    # Standard deviation
    # --------------------------------------------------------

    expected_std_dev = (
        expected_reporting_statistics[
            "std_dev"
        ]
    )

    if _values_close(
        analysis_item.get(
            "standard_deviation"
        ),
        expected_std_dev,
    ):

        checks[
            "standard_deviation_check"
        ] = "PASS"

    else:

        checks[
            "standard_deviation_check"
        ] = "FAIL"

        errors.append(
            "Standard deviation mismatch after "
            "unit conversion: "
            f"analysis={analysis_item.get('standard_deviation')!r} "
            f"{analysis_reporting_unit}, "
            f"independent_expected={expected_std_dev!r} "
            f"{expected_reporting_unit}"
        )

    # --------------------------------------------------------
    # Timestamp verification
    # --------------------------------------------------------

    timestamps = _build_timestamp_series(
        dataframe
    )

    if timestamps is None:

        checks[
            "timestamp_check"
        ] = "WARNING"

        warnings.append(
            "Date:/Time: columns were not "
            "available for independent timestamp "
            "verification."
        )

    else:

        valid_timestamps = pd.to_datetime(
            timestamps,
            errors="coerce",
        ).dropna()

        analysis_first = (
            analysis_item.get(
                "first_timestamp"
            )
        )

        analysis_last = (
            analysis_item.get(
                "last_timestamp"
            )
        )

        source_first = (
            _timestamp_to_iso(
                valid_timestamps.min()
            )
            if not valid_timestamps.empty
            else None
        )

        source_last = (
            _timestamp_to_iso(
                valid_timestamps.max()
            )
            if not valid_timestamps.empty
            else None
        )

        first_match = (
            _timestamps_equivalent(
                analysis_first,
                source_first,
            )
        )

        last_match = (
            _timestamps_equivalent(
                analysis_last,
                source_last,
            )
        )

        if (
            first_match
            and last_match
        ):

            checks[
                "timestamp_check"
            ] = "PASS"

        else:

            checks[
                "timestamp_check"
            ] = "FAIL"

            errors.append(
                "Timestamp range mismatch: "
                f"analysis=({analysis_first!r}, "
                f"{analysis_last!r}), "
                f"source=({source_first!r}, "
                f"{source_last!r})"
            )

    # --------------------------------------------------------
    # Sampling interval verification
    # --------------------------------------------------------

    if timestamps is None:

        checks[
            "sampling_interval_check"
        ] = "WARNING"

        warnings.append(
            "Date:/Time: columns were not "
            "available for independent sampling "
            "interval verification."
        )

    else:

        source_interval = (
            _sampling_interval(
                timestamps
            )
        )

        analysis_interval = (
            _safe_float(
                analysis_item.get(
                    "sampling_interval_seconds"
                )
            )
        )

        if source_interval is None:

            checks[
                "sampling_interval_check"
            ] = "WARNING"

            warnings.append(
                "Source sampling interval could "
                "not be independently determined."
            )

        elif _values_close(
            analysis_interval,
            source_interval,
        ):

            checks[
                "sampling_interval_check"
            ] = "PASS"

        else:

            checks[
                "sampling_interval_check"
            ] = "FAIL"

            errors.append(
                "Sampling interval mismatch: "
                f"analysis={analysis_interval!r}, "
                f"source={source_interval!r}"
            )

    # --------------------------------------------------------
    # Final parameter status
    # --------------------------------------------------------

    if errors:

        status = "FAIL"

    elif warnings:

        status = "WARNING"

    else:

        status = "PASS"

    return PowerQAResult(
        parameter_id=parameter_id,
        source_sheet=source_sheet,
        source_column=source_column,
        quantity=quantity,
        phase=phase,
        status=status,
        **checks,
        errors=errors,
        warnings=warnings,
    )


# ============================================================
# PUBLIC QA FUNCTION
# ============================================================

def run_power_analysis_qa(
    source_file: Path | str,
    analysis_file: Path | str,
    output_path: Optional[Path | str] = None,
) -> PowerAnalysisQA:
    """
    Independently verify power_analysis.json against
    the source workbook.

    Parameters
    ----------
    source_file:
        Original analyser workbook.

    analysis_file:
        JSON produced by power_analysis.py.

    output_path:
        Optional path for the QA JSON report.

    Returns
    -------
    PowerAnalysisQA
    """

    source_file = Path(
        source_file
    )

    analysis_file = Path(
        analysis_file
    )

    # --------------------------------------------------------
    # Load analysis JSON
    # --------------------------------------------------------

    try:

        analysis = _load_analysis(
            analysis_file
        )

    except Exception as exc:

        qa = PowerAnalysisQA(
            module=MODULE_NAME,
            module_version=MODULE_VERSION,
            source_file=str(
                source_file
            ),
            analysis_file=str(
                analysis_file
            ),
            analysis_parameter_count=0,
            checked_parameter_count=0,
            passed_parameter_count=0,
            warning_parameter_count=0,
            failed_parameter_count=0,
            overall_status="FAIL",
            results=[],
            errors=[
                "Unable to load power analysis file: "
                f"{exc}"
            ],
            warnings=[],
        )

        if output_path is not None:

            _write_qa_report(
                qa,
                Path(
                    output_path
                ),
            )

        return qa

    # --------------------------------------------------------
    # Read the correct analysis collection
    # --------------------------------------------------------

    analysis_items = analysis.get(
        "series",
        [],
    )

    if not isinstance(
        analysis_items,
        list,
    ):

        qa = PowerAnalysisQA(
            module=MODULE_NAME,
            module_version=MODULE_VERSION,
            source_file=str(
                source_file
            ),
            analysis_file=str(
                analysis_file
            ),
            analysis_parameter_count=0,
            checked_parameter_count=0,
            passed_parameter_count=0,
            warning_parameter_count=0,
            failed_parameter_count=0,
            overall_status="FAIL",
            results=[],
            errors=[
                "Invalid power analysis schema: "
                "'series' must be a list."
            ],
            warnings=[],
        )

        if output_path is not None:

            _write_qa_report(
                qa,
                Path(
                    output_path
                ),
            )

        return qa

    # --------------------------------------------------------
    # Empty analysis protection
    # --------------------------------------------------------

    if len(
        analysis_items
    ) == 0:

        qa = PowerAnalysisQA(
            module=MODULE_NAME,
            module_version=MODULE_VERSION,
            source_file=str(
                source_file
            ),
            analysis_file=str(
                analysis_file
            ),
            analysis_parameter_count=0,
            checked_parameter_count=0,
            passed_parameter_count=0,
            warning_parameter_count=0,
            failed_parameter_count=0,
            overall_status="FAIL",
            results=[],
            errors=[
                "No power-analysis series were found "
                "in the analysis file. "
                "Expected the top-level 'series' collection."
            ],
            warnings=[],
        )

        if output_path is not None:

            _write_qa_report(
                qa,
                Path(
                    output_path
                ),
            )

        return qa

    # --------------------------------------------------------
    # Verify each series independently
    # --------------------------------------------------------

    results: list[
        PowerQAResult
    ] = []

    module_errors: list[str] = []
    module_warnings: list[str] = []

    for analysis_item in analysis_items:

        if not isinstance(
            analysis_item,
            dict,
        ):

            module_errors.append(
                "Invalid analysis series entry: "
                "expected object/dict, got "
                f"{type(analysis_item).__name__}."
            )

            continue

        result = _check_parameter(
            source_file=source_file,
            analysis_item=analysis_item,
        )

        results.append(
            result
        )

    # --------------------------------------------------------
    # Aggregate results
    # --------------------------------------------------------

    passed_count = sum(
        1
        for result in results
        if result.status == "PASS"
    )

    warning_count = sum(
        1
        for result in results
        if result.status == "WARNING"
    )

    failed_count = sum(
        1
        for result in results
        if result.status == "FAIL"
    )

    # --------------------------------------------------------
    # Aggregate individual errors/warnings
    # --------------------------------------------------------

    for result in results:

        module_errors.extend(
            [
                f"{result.parameter_id}: {error}"
                for error in result.errors
            ]
        )

        module_warnings.extend(
            [
                f"{result.parameter_id}: {warning}"
                for warning in result.warnings
            ]
        )

    analysis_parameter_count = len(
        analysis_items
    )

    checked_parameter_count = len(
        results
    )

    # --------------------------------------------------------
    # Protect against partially checked analysis
    # --------------------------------------------------------

    if (
        checked_parameter_count
        != analysis_parameter_count
    ):

        module_errors.append(
            "Not all analysis series entries "
            "could be checked: "
            f"analysis_parameter_count="
            f"{analysis_parameter_count}, "
            f"checked_parameter_count="
            f"{checked_parameter_count}."
        )

    # --------------------------------------------------------
    # Overall status
    # --------------------------------------------------------

    if (
        failed_count > 0
        or module_errors
    ):

        overall_status = "FAIL"

    elif (
        warning_count > 0
        or module_warnings
    ):

        overall_status = "WARNING"

    else:

        overall_status = "PASS"

    # --------------------------------------------------------
    # Build QA object
    # --------------------------------------------------------

    qa = PowerAnalysisQA(
        module=MODULE_NAME,
        module_version=MODULE_VERSION,
        source_file=str(
            source_file
        ),
        analysis_file=str(
            analysis_file
        ),
        analysis_parameter_count=(
            analysis_parameter_count
        ),
        checked_parameter_count=(
            checked_parameter_count
        ),
        passed_parameter_count=(
            passed_count
        ),
        warning_parameter_count=(
            warning_count
        ),
        failed_parameter_count=(
            failed_count
        ),
        overall_status=(
            overall_status
        ),
        results=results,
        errors=module_errors,
        warnings=module_warnings,
    )

    # --------------------------------------------------------
    # Write QA report
    # --------------------------------------------------------

    if output_path is not None:

        _write_qa_report(
            qa,
            Path(
                output_path
            ),
        )

    return qa


# ============================================================
# QA REPORT WRITER
# ============================================================

def _write_qa_report(
    qa: PowerAnalysisQA,
    output_path: Path,
) -> None:
    """
    Write QA result as JSON.
    """

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as handle:

        json.dump(
            asdict(qa),
            handle,
            indent=2,
            ensure_ascii=False,
        )


# ============================================================
# STANDALONE DIAGNOSTIC
# ============================================================

if __name__ == "__main__":

    print(
        "power_analysis_qa.py"
    )

    print(
        "Independent QA module for "
        "power_analysis.py"
    )

    print()

    print(
        "Expected call:"
    )

    print(
        "run_power_analysis_qa("
    )

    print(
        "    source_file=...,"
    )

    print(
        "    analysis_file=...,"
    )

    print(
        "    output_path=...,"
    )

    print(
        ")"
    )