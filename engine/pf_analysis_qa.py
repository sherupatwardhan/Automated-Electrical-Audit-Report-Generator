from __future__ import annotations

"""
Independent QA for Power Factor Analysis.

The QA intentionally reads the original workbook independently of
pf_analysis.py. It verifies:
    - source column identity
    - PF/DPF/Tan phi statistics
    - sample counts
    - extrema timestamps
    - sampling interval

No external PF threshold is introduced.
"""

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Optional
import json
import math

import pandas as pd


MODULE_VERSION = "1.0.0"


@dataclass
class PFQAResult:
    parameter_id: str
    source_sheet: str
    source_column: str
    status: str
    checks: dict[str, Any]
    errors: list[str]
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PFAnalysisQA:
    module: str
    module_version: str
    analysis_parameter_count: int
    checked_parameter_count: int
    passed_parameter_count: int
    warning_parameter_count: int
    failed_parameter_count: int
    overall_status: str
    results: list[PFQAResult]
    errors: list[str]
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: Path | str) -> None:

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        path.write_text(
            json.dumps(
                self.to_dict(),
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )


def _round(
    value: Any,
    digits: int = 6,
) -> Optional[float]:

    if value is None:
        return None

    try:
        value = float(value)

    except (
        TypeError,
        ValueError,
    ):
        return None

    if not math.isfinite(value):
        return None

    return round(
        value,
        digits,
    )


def _timestamp_equivalent(
    actual: Optional[str],
    expected: Optional[str],
) -> bool:

    if actual is None and expected is None:
        return True

    if actual is None or expected is None:
        return False

    try:

        a = pd.Timestamp(actual)
        e = pd.Timestamp(expected)

        return a == e

    except Exception:

        return (
            str(actual)
            == str(expected)
        )


def _sampling_seconds(
    series: pd.Series,
) -> Optional[float]:

    if len(series.index) < 2:
        return None

    idx = pd.to_datetime(
        series.index,
        errors="coerce",
    )

    idx = idx[~idx.isna()]

    if len(idx) < 2:
        return None

    deltas = (
        pd.Series(idx)
        .diff()
        .dt.total_seconds()
        .dropna()
    )

    if deltas.empty:
        return None

    return _round(
        deltas.median(),
        6,
    )


def _numeric_statistics(
    series: pd.Series,
) -> dict[str, Any]:

    numeric = pd.to_numeric(
        series,
        errors="coerce",
    )

    valid = numeric.dropna()

    if valid.empty:

        return {
            "minimum": None,
            "maximum": None,
            "average": None,
            "median": None,
            "standard_deviation": None,
            "valid_sample_count": 0,
            "missing_sample_count":
                int(numeric.isna().sum()),

            "minimum_timestamp": None,
            "maximum_timestamp": None,

            "first_timestamp": None,
            "last_timestamp": None,

            "median_sampling_seconds":
                None,
        }

    minimum = float(
        valid.min()
    )

    maximum = float(
        valid.max()
    )

    min_mask = (
        numeric == minimum
    )

    max_mask = (
        numeric == maximum
    )

    min_timestamp = (
        numeric.index[
            min_mask.argmax()
        ]
        if bool(min_mask.any())
        else None
    )

    max_timestamp = (
        numeric.index[
            max_mask.argmax()
        ]
        if bool(max_mask.any())
        else None
    )

    return {
        "minimum":
            _round(minimum),

        "maximum":
            _round(maximum),

        "average":
            _round(valid.mean()),

        "median":
            _round(valid.median()),

        "standard_deviation":
            _round(
                valid.std(
                    ddof=0
                )
            ),

        "valid_sample_count":
            int(valid.count()),

        "missing_sample_count":
            int(numeric.isna().sum()),

        "minimum_timestamp":
            (
                pd.Timestamp(
                    min_timestamp
                ).isoformat()
                if min_timestamp is not None
                else None
            ),

        "maximum_timestamp":
            (
                pd.Timestamp(
                    max_timestamp
                ).isoformat()
                if max_timestamp is not None
                else None
            ),

        "first_timestamp":
            (
                pd.Timestamp(
                    numeric.index.min()
                ).isoformat()
            ),

        "last_timestamp":
            (
                pd.Timestamp(
                    numeric.index.max()
                ).isoformat()
            ),

        "median_sampling_seconds":
            _sampling_seconds(
                numeric
            ),
    }


def _check_parameter(
    source_file: Path,
    analysis_entry: dict[str, Any],
) -> PFQAResult:

    parameter_id = (
        analysis_entry[
            "parameter_id"
        ]
    )

    source_sheet = (
        analysis_entry[
            "source_sheet"
        ]
    )

    source_column = (
        analysis_entry[
            "source_column"
        ]
    )

    errors = []
    warnings = []

    checks = {
        "source_column":
            "NOT_CHECKED",

        "statistics":
            "NOT_CHECKED",

        "sample_count":
            "NOT_CHECKED",

        "timestamps":
            "NOT_CHECKED",

        "sampling_interval":
            "NOT_CHECKED",
    }

    try:

        source = pd.read_excel(
            source_file,
            sheet_name=source_sheet,
            header=1,
        )

        if (
            source_column
            not in source.columns
        ):

            errors.append(
                "Source column not found: "
                f"{source_sheet} / "
                f"{source_column}"
            )

            return PFQAResult(
                parameter_id=parameter_id,
                source_sheet=source_sheet,
                source_column=source_column,
                status="FAIL",
                checks=checks,
                errors=errors,
                warnings=warnings,
            )

        checks[
            "source_column"
        ] = "PASS"

        date_col = "Date:"
        time_col = "Time:"

        if (
            date_col
            not in source.columns
            or time_col
            not in source.columns
        ):

            errors.append(
                "Required Date:/Time: "
                f"columns not found in "
                f"{source_sheet}."
            )

            return PFQAResult(
                parameter_id=parameter_id,
                source_sheet=source_sheet,
                source_column=source_column,
                status="FAIL",
                checks=checks,
                errors=errors,
                warnings=warnings,
            )

        # Manufacturer-independent timestamp parsing.
        # Do not assume day-first/month-first or a fixed
        # timestamp string format.
        timestamps = pd.to_datetime(
            source[date_col]
            .astype(str)
            .str.strip()
            + " "
            + source[time_col]
            .astype(str)
            .str.strip(),
            format="mixed",
            errors="coerce",
        )

        values = pd.Series(
            pd.to_numeric(
                source[
                    source_column
                ],
                errors="coerce",
            ).to_numpy(),
            index=timestamps,
        )

        values = values.loc[
            values.index.notna()
        ]

        expected = _numeric_statistics(
            values
        )

        actual = analysis_entry

        stat_fields = (
            "minimum",
            "maximum",
            "average",
            "median",
            "standard_deviation",
        )

        for field in stat_fields:

            if (
                actual.get(field)
                != expected[field]
            ):

                errors.append(
                    f"{parameter_id}: "
                    f"{field} mismatch: "
                    f"analysis="
                    f"{actual.get(field)!r}, "
                    f"source="
                    f"{expected[field]!r}"
                )

        checks[
            "statistics"
        ] = (
            "PASS"
            if not any(
                f"{parameter_id}: "
                f"{field} mismatch"
                in " ".join(errors)
                for field in stat_fields
            )
            else "FAIL"
        )

        if (
            actual.get(
                "valid_sample_count"
            )
            != expected[
                "valid_sample_count"
            ]
        ):

            errors.append(
                f"{parameter_id}: "
                "valid_sample_count mismatch: "
                f"analysis="
                f"{actual.get('valid_sample_count')}, "
                f"source="
                f"{expected['valid_sample_count']}"
            )

        if (
            actual.get(
                "missing_sample_count"
            )
            != expected[
                "missing_sample_count"
            ]
        ):

            errors.append(
                f"{parameter_id}: "
                "missing_sample_count mismatch: "
                f"analysis="
                f"{actual.get('missing_sample_count')}, "
                f"source="
                f"{expected['missing_sample_count']}"
            )

        checks[
            "sample_count"
        ] = (
            "PASS"
            if not any(
                "sample_count mismatch"
                in error
                for error in errors
            )
            else "FAIL"
        )

        if not _timestamp_equivalent(
            actual.get(
                "minimum_timestamp"
            ),
            expected[
                "minimum_timestamp"
            ],
        ):

            errors.append(
                f"{parameter_id}: "
                "minimum_timestamp mismatch: "
                f"analysis="
                f"{actual.get('minimum_timestamp')!r}, "
                f"source="
                f"{expected['minimum_timestamp']!r}"
            )

        if not _timestamp_equivalent(
            actual.get(
                "maximum_timestamp"
            ),
            expected[
                "maximum_timestamp"
            ],
        ):

            errors.append(
                f"{parameter_id}: "
                "maximum_timestamp mismatch: "
                f"analysis="
                f"{actual.get('maximum_timestamp')!r}, "
                f"source="
                f"{expected['maximum_timestamp']!r}"
            )

        if not _timestamp_equivalent(
            actual.get(
                "first_timestamp"
            ),
            expected[
                "first_timestamp"
            ],
        ):

            errors.append(
                f"{parameter_id}: "
                "first_timestamp mismatch"
            )

        if not _timestamp_equivalent(
            actual.get(
                "last_timestamp"
            ),
            expected[
                "last_timestamp"
            ],
        ):

            errors.append(
                f"{parameter_id}: "
                "last_timestamp mismatch"
            )

        checks[
            "timestamps"
        ] = (
            "PASS"
            if not any(
                "timestamp mismatch"
                in error
                or
                "first_timestamp mismatch"
                in error
                or
                "last_timestamp mismatch"
                in error
                for error in errors
            )
            else "FAIL"
        )

        if (
            actual.get(
                "median_sampling_seconds"
            )
            != expected[
                "median_sampling_seconds"
            ]
        ):

            errors.append(
                f"{parameter_id}: "
                "sampling interval mismatch: "
                f"analysis="
                f"{actual.get('median_sampling_seconds')!r}, "
                f"source="
                f"{expected['median_sampling_seconds']!r}"
            )

        checks[
            "sampling_interval"
        ] = (
            "PASS"
            if not any(
                "sampling interval mismatch"
                in error
                for error in errors
            )
            else "FAIL"
        )

    except Exception as exc:

        errors.append(
            f"{parameter_id}: "
            f"QA exception: "
            f"{type(exc).__name__}: "
            f"{exc}"
        )

    status = (
        "FAIL"
        if errors
        else "PASS"
    )

    return PFQAResult(
        parameter_id=parameter_id,
        source_sheet=source_sheet,
        source_column=source_column,
        status=status,
        checks=checks,
        errors=errors,
        warnings=warnings,
    )


def run_pf_analysis_qa(
    source_file: Path | str,
    analysis_file: Path | str,
    output_path: Optional[Path | str] = None,
) -> PFAnalysisQA:

    source_file = Path(
        source_file
    )

    analysis_file = Path(
        analysis_file
    )

    payload = json.loads(
        analysis_file.read_text(
            encoding="utf-8",
        )
    )

    analysis_entries = payload.get(
        "series"
    )

    if not isinstance(
        analysis_entries,
        list,
    ):

        raise ValueError(
            "Invalid PF analysis schema: "
            "top-level 'series' list "
            "not found."
        )

    if not analysis_entries:

        raise ValueError(
            "PF analysis contains zero "
            "series. QA cannot report "
            "PASS for an empty analysis."
        )

    results = []

    for entry in analysis_entries:

        results.append(
            _check_parameter(
                source_file=source_file,
                analysis_entry=entry,
            )
        )

    errors = [
        error
        for result in results
        for error in result.errors
    ]

    warnings = [
        warning
        for result in results
        for warning in result.warnings
    ]

    passed = sum(
        1
        for result in results
        if result.status == "PASS"
    )

    failed = sum(
        1
        for result in results
        if result.status == "FAIL"
    )

    overall_status = (
        "PASS"
        if failed == 0
        else "FAIL"
    )

    qa = PFAnalysisQA(
        module=
            "power_factor_analysis_qa",

        module_version=
            MODULE_VERSION,

        analysis_parameter_count=
            len(analysis_entries),

        checked_parameter_count=
            len(results),

        passed_parameter_count=
            passed,

        warning_parameter_count=
            sum(
                1
                for result in results
                if result.warnings
            ),

        failed_parameter_count=
            failed,

        overall_status=
            overall_status,

        results=results,

        errors=errors,

        warnings=warnings,
    )

    if output_path is not None:

        qa.save(
            output_path
        )

    return qa


if __name__ == "__main__":

    raise SystemExit(
        "This module is library code. "
        "Run it through main.py."
    )