from __future__ import annotations

"""
Voltage Analysis QA

Independently verifies voltage_analysis.json against the source
Recording worksheet.

This module does not modify:
- normalized data
- voltage analysis
- source workbook

It verifies:
- parameter coverage
- source-column traceability
- sample counts
- min/max
- mean/median/std
- percentiles
- min/max timestamps
- first/last values
- first/last timestamps
- sampling interval
"""

from pathlib import Path
import json
import math

import numpy as np
import pandas as pd


TOLERANCE = 1e-9


# ============================================================
# HELPERS
# ============================================================

def values_equal(
    actual,
    expected,
    tolerance: float = TOLERANCE,
) -> bool:

    if actual is None and expected is None:
        return True

    if actual is None or expected is None:
        return False

    return math.isclose(
        float(actual),
        float(expected),
        rel_tol=tolerance,
        abs_tol=tolerance,
    )


def timestamps_equal(
    actual,
    expected,
) -> bool:

    if actual is None and expected is None:
        return True

    if actual is None or expected is None:
        return False

    actual_ts = pd.Timestamp(actual)
    expected_ts = pd.Timestamp(expected)

    return actual_ts == expected_ts


# ============================================================
# SOURCE DATA
# ============================================================

def read_recording(
    workbook_path: Path,
) -> pd.DataFrame:

    raw = pd.read_excel(
        workbook_path,
        sheet_name="Recording",
        header=None,
    )

    header_row = 1
    unit_row = 2

    columns = raw.iloc[
        header_row
    ].tolist()

    data = raw.iloc[
        unit_row + 1:
    ].copy()

    data.columns = columns

    date_column = "Date:"
    time_column = "Time:"

    timestamps = pd.to_datetime(
        data[date_column].astype(str)
        + " "
        + data[time_column].astype(str),
        dayfirst=True,
        errors="coerce",
    )

    data["_timestamp"] = timestamps

    data = data[
        data["_timestamp"].notna()
    ].copy()

    data = data[
        ~data["_timestamp"].duplicated()
    ].copy()

    data = data.set_index(
        "_timestamp"
    )

    return data


# ============================================================
# EXPECTED SOURCE ANALYSIS
# ============================================================

def calculate_source_statistics(
    series: pd.Series,
) -> dict:

    numeric = pd.to_numeric(
        series,
        errors="coerce",
    )

    valid = numeric.dropna()

    total_samples = len(numeric)
    valid_samples = len(valid)
    missing_samples = (
        total_samples - valid_samples
    )

    if valid_samples == 0:

        return {
            "total_samples": total_samples,
            "valid_samples": 0,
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

    timestamps = valid.index

    min_position = valid.argmin()
    max_position = valid.argmax()

    sampling = (
        pd.Series(timestamps)
        .sort_values()
        .diff()
        .dt.total_seconds()
        .dropna()
    )

    return {
        "total_samples": int(
            total_samples
        ),

        "valid_samples": int(
            valid_samples
        ),

        "missing_samples": int(
            missing_samples
        ),

        "minimum": float(
            valid.min()
        ),

        "maximum": float(
            valid.max()
        ),

        "mean": float(
            valid.mean()
        ),

        "median": float(
            valid.median()
        ),

        "standard_deviation": float(
            valid.std(ddof=0)
        ),

        "percentile_5": float(
            np.percentile(
                valid.to_numpy(),
                5,
            )
        ),

        "percentile_25": float(
            np.percentile(
                valid.to_numpy(),
                25,
            )
        ),

        "percentile_75": float(
            np.percentile(
                valid.to_numpy(),
                75,
            )
        ),

        "percentile_95": float(
            np.percentile(
                valid.to_numpy(),
                95,
            )
        ),

        "percentile_99": float(
            np.percentile(
                valid.to_numpy(),
                99,
            )
        ),

        "time_of_minimum": (
            timestamps[min_position]
            .isoformat()
        ),

        "time_of_maximum": (
            timestamps[max_position]
            .isoformat()
        ),

        "first_value": float(
            valid.iloc[0]
        ),

        "last_value": float(
            valid.iloc[-1]
        ),

        "first_timestamp": (
            timestamps[0]
            .isoformat()
        ),

        "last_timestamp": (
            timestamps[-1]
            .isoformat()
        ),

        "duration_seconds": float(
            (
                timestamps[-1]
                - timestamps[0]
            ).total_seconds()
        ),

        "median_sampling_seconds": (
            float(sampling.median())
            if len(sampling) > 0
            else None
        ),

        "minimum_sampling_seconds": (
            float(sampling.min())
            if len(sampling) > 0
            else None
        ),

        "maximum_sampling_seconds": (
            float(sampling.max())
            if len(sampling) > 0
            else None
        ),
    }


# ============================================================
# QA
# ============================================================

def run_voltage_analysis_qa(
    workbook_path: Path | str,
    analysis_path: Path | str,
    output_path: Path | str,
) -> dict:

    workbook_path = Path(
        workbook_path
    )

    analysis_path = Path(
        analysis_path
    )

    output_path = Path(
        output_path
    )

    with analysis_path.open(
        "r",
        encoding="utf-8",
    ) as handle:

        analysis = json.load(handle)

    recording = read_recording(
        workbook_path
    )

    results = analysis[
        "series_results"
    ]

    errors: list[str] = []

    checked = 0

    # --------------------------------------------------------
    # Coverage
    # --------------------------------------------------------

    if len(results) != 18:

        errors.append(
            "Expected 18 voltage analysis results, "
            f"found {len(results)}."
        )

    expected_columns = {
        "V1-2 rms 1/2 cycle MIN",
        "V1-2 rms",
        "V1-2 rms 1/2 cycle MAX",
        "V2-3 rms 1/2 cycle MIN",
        "V2-3 rms",
        "V2-3 rms 1/2 cycle MAX",
        "V3-1 rms 1/2 cycle MIN",
        "V3-1 rms",
        "V3-1 rms 1/2 cycle MAX",
        "V1-N rms 1/2 cycle MIN",
        "V1-N rms",
        "V1-N rms 1/2 cycle MAX",
        "V2-N rms 1/2 cycle MIN",
        "V2-N rms",
        "V2-N rms 1/2 cycle MAX",
        "V3-N rms 1/2 cycle MIN",
        "V3-N rms",
        "V3-N rms 1/2 cycle MAX",
    }

    actual_columns = {
        result["source_column"]
        for result in results
    }

    missing_columns = (
        expected_columns - actual_columns
    )

    unexpected_columns = (
        actual_columns - expected_columns
    )

    if missing_columns:

        errors.append(
            "Missing voltage source columns: "
            + ", ".join(
                sorted(missing_columns)
            )
        )

    if unexpected_columns:

        errors.append(
            "Unexpected voltage source columns: "
            + ", ".join(
                sorted(unexpected_columns)
            )
        )

    # --------------------------------------------------------
    # Individual results
    # --------------------------------------------------------

    for result in results:

        checked += 1

        source_column = result[
            "source_column"
        ]

        parameter_id = result[
            "parameter_id"
        ]

        if source_column not in recording.columns:

            errors.append(
                f"{parameter_id}: source column "
                f"'{source_column}' not found."
            )

            continue

        source_stats = (
            calculate_source_statistics(
                recording[
                    source_column
                ]
            )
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
            "first_value",
            "last_value",
            "duration_seconds",
            "median_sampling_seconds",
            "minimum_sampling_seconds",
            "maximum_sampling_seconds",
        ]

        for field in fields:

            actual = result.get(
                field
            )

            expected = source_stats.get(
                field
            )

            if not values_equal(
                actual,
                expected,
            ):

                errors.append(
                    f"{parameter_id}: "
                    f"{field} mismatch. "
                    f"analysis={actual}, "
                    f"source={expected}"
                )

        timestamp_fields = [
            "time_of_minimum",
            "time_of_maximum",
            "first_timestamp",
            "last_timestamp",
        ]

        for field in timestamp_fields:

            actual = result.get(
                field
            )

            expected = source_stats.get(
                field
            )

            if not timestamps_equal(
                actual,
                expected,
            ):

                errors.append(
                    f"{parameter_id}: "
                    f"{field} mismatch. "
                    f"analysis={actual}, "
                    f"source={expected}"
                )

    # --------------------------------------------------------
    # Overall result
    # --------------------------------------------------------

    qa_result = {
        "source_file": str(
            workbook_path
        ),

        "analysis_file": str(
            analysis_path
        ),

        "parameters_checked": checked,

        "errors": errors,

        "PASS": len(errors) == 0,
    }

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as handle:

        json.dump(
            qa_result,
            handle,
            indent=2,
            ensure_ascii=False,
        )

    print()
    print("=" * 72)
    print("VOLTAGE ANALYSIS QA")
    print("=" * 72)

    print()
    print("Source")
    print(
        f"  Workbook                 : "
        f"{workbook_path}"
    )
    print(
        f"  Analysis                 : "
        f"{analysis_path}"
    )

    print()
    print("Verification")
    print(
        f"  Parameters checked      : "
        f"{checked}"
    )
    print(
        f"  Errors                  : "
        f"{len(errors)}"
    )

    print()
    print(
        "QA result                 : "
        f"{'PASS' if not errors else 'FAIL'}"
    )

    if errors:

        print()
        print("Errors")
        print("-" * 72)

        for error in errors:

            print(
                f"  {error}"
            )

    print()
    print(
        "QA report written to:"
    )
    print(
        f"  {output_path}"
    )

    return qa_result


# ============================================================
# COMMAND-LINE ENTRY
# ============================================================

if __name__ == "__main__":

    run_voltage_analysis_qa(
        workbook_path=Path(
            "input/M1.xlsx"
        ),

        analysis_path=Path(
            "output/voltage_analysis.json"
        ),

        output_path=Path(
            "output/voltage_analysis_qa.json"
        ),
    )