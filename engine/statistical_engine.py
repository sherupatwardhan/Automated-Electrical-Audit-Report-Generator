from __future__ import annotations

"""
Statistical Analysis Engine

Purpose
-------
Calculate descriptive statistics from the validated NormalizedDataset.

This module is an evidence/statistics layer only. It does NOT:
- apply external electrical limits,
- classify conditions as good/bad,
- infer causes,
- estimate savings,
- make engineering recommendations,
- create calculated electrical parameters.

Every result remains traceable to the normalized parameter ID and its
source metadata.

The engine operates on the actual timestamp-indexed Series stored in
NormalizedDataset.values.
"""

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Optional
import json
import math

import numpy as np
import pandas as pd


# ============================================================
# DATA MODELS
# ============================================================

@dataclass(frozen=True)
class StatisticalResult:
    parameter_id: str

    source_file: str
    source_sheet: str
    source_column: str

    original_parameter: str
    normalized_parameter: str

    phase: Optional[str]
    connection: Optional[str]
    measurement: Optional[str]
    statistic: Optional[str]
    unit: Optional[str]

    status: str
    confidence: str
    data_quality_status: str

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

    zero_value_count: int


@dataclass
class StatisticalAnalysis:
    source_file: str
    parameter_count: int
    result_count: int
    results: list[StatisticalResult]
    summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_file": self.source_file,
            "parameter_count": self.parameter_count,
            "result_count": self.result_count,
            "results": [asdict(item) for item in self.results],
            "summary": self.summary,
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

class StatisticalEngine:
    """
    Descriptive statistical engine for the normalized dataset.

    The engine calculates statistics independently for each
    normalized parameter.

    It does not combine phases or create derived electrical
    quantities.
    """

    PERCENTILES = {
        "percentile_5": 0.05,
        "percentile_25": 0.25,
        "percentile_75": 0.75,
        "percentile_95": 0.95,
        "percentile_99": 0.99,
    }

    def __init__(self, dataset: Any) -> None:
        self.dataset = dataset

    def build(self) -> StatisticalAnalysis:
        results: list[StatisticalResult] = []

        for parameter_id, descriptor in (
            self.dataset.parameters.items()
        ):
            series = self.dataset.values.get(
                parameter_id
            )

            if series is None:
                raise ValueError(
                    "statistical analysis stopped because "
                    "the value series is missing for parameter "
                    f"{parameter_id}."
                )

            results.append(
                self._calculate_parameter_statistics(
                    parameter_id=parameter_id,
                    descriptor=descriptor,
                    series=series,
                )
            )

        results.sort(
            key=lambda item: item.parameter_id
        )

        summary = self._build_summary(
            results
        )

        return StatisticalAnalysis(
            source_file=str(
                self.dataset.source_file
            ),
            parameter_count=len(
                self.dataset.parameters
            ),
            result_count=len(results),
            results=results,
            summary=summary,
        )

    # --------------------------------------------------------
    # PER-PARAMETER CALCULATION
    # --------------------------------------------------------

    def _calculate_parameter_statistics(
        self,
        parameter_id: str,
        descriptor: Any,
        series: pd.Series,
    ) -> StatisticalResult:

        numeric = pd.to_numeric(
            series,
            errors="coerce",
        )

        # Defensive timestamp handling.
        # already guarantees timestamp integrity,
        # but should not emit false time results if a
        # future dataset implementation violates that contract.
        if not isinstance(
            numeric.index,
            pd.DatetimeIndex,
        ):
            timestamps = pd.to_datetime(
                numeric.index,
                errors="coerce",
                dayfirst=True,
            )

            numeric = pd.Series(
                numeric.to_numpy(),
                index=timestamps,
                name=numeric.name,
            )

        numeric = numeric.loc[
            numeric.index.notna()
        ]

        total_samples = int(
            len(numeric)
        )

        valid = numeric.dropna()

        valid_samples = int(
            valid.size
        )

        missing_samples = int(
            total_samples - valid_samples
        )

        # ----------------------------------------------------
        # NO VALID DATA
        # ----------------------------------------------------

        if valid_samples == 0:
            return StatisticalResult(
                parameter_id=parameter_id,

                source_file=str(
                    descriptor.source_file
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

                phase=descriptor.phase,
                connection=descriptor.connection,
                measurement=descriptor.measurement,
                statistic=descriptor.statistic,
                unit=descriptor.unit,

                status=str(
                    descriptor.status
                ),
                confidence=str(
                    descriptor.confidence
                ),
                data_quality_status=str(
                    descriptor.data_quality_status
                ),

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

                zero_value_count=0,
            )

        # ----------------------------------------------------
        # VALID DATA
        # ----------------------------------------------------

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

        # Population standard deviation is intentional.
        # The analyser dataset is treated as the complete
        # measurement record being audited.
        standard_deviation = float(
            np.std(
                values,
                ddof=0,
            )
        )

        percentile_values = {
            name: float(
                np.quantile(
                    values,
                    q,
                )
            )
            for name, q in self.PERCENTILES.items()
        }

        min_timestamp = valid.idxmin()
        max_timestamp = valid.idxmax()

        first_valid_timestamp = (
            valid.index[0]
        )

        last_valid_timestamp = (
            valid.index[-1]
        )

        duration_seconds = (
            self._duration_seconds(
                valid.index
            )
        )

        sampling = (
            self._sampling_statistics(
                valid.index
            )
        )

        first_value = float(
            valid.iloc[0]
        )

        last_value = float(
            valid.iloc[-1]
        )

        zero_value_count = int(
            np.count_nonzero(
                values == 0
            )
        )

        return StatisticalResult(
            parameter_id=parameter_id,

            source_file=str(
                descriptor.source_file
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

            phase=descriptor.phase,
            connection=descriptor.connection,
            measurement=descriptor.measurement,
            statistic=descriptor.statistic,
            unit=descriptor.unit,

            status=str(
                descriptor.status
            ),
            confidence=str(
                descriptor.confidence
            ),
            data_quality_status=str(
                descriptor.data_quality_status
            ),

            total_samples=total_samples,
            valid_samples=valid_samples,
            missing_samples=missing_samples,

            minimum=self._finite_or_none(
                minimum
            ),
            maximum=self._finite_or_none(
                maximum
            ),
            mean=self._finite_or_none(
                mean
            ),
            median=self._finite_or_none(
                median
            ),
            standard_deviation=self._finite_or_none(
                standard_deviation
            ),

            percentile_5=self._finite_or_none(
                percentile_values[
                    "percentile_5"
                ]
            ),
            percentile_25=self._finite_or_none(
                percentile_values[
                    "percentile_25"
                ]
            ),
            percentile_75=self._finite_or_none(
                percentile_values[
                    "percentile_75"
                ]
            ),
            percentile_95=self._finite_or_none(
                percentile_values[
                    "percentile_95"
                ]
            ),
            percentile_99=self._finite_or_none(
                percentile_values[
                    "percentile_99"
                ]
            ),

            time_of_minimum=self._timestamp_string(
                min_timestamp
            ),
            time_of_maximum=self._timestamp_string(
                max_timestamp
            ),

            first_value=self._finite_or_none(
                first_value
            ),
            last_value=self._finite_or_none(
                last_value
            ),

            first_timestamp=self._timestamp_string(
                first_valid_timestamp
            ),
            last_timestamp=self._timestamp_string(
                last_valid_timestamp
            ),

            duration_seconds=self._finite_or_none(
                duration_seconds
            ),

            median_sampling_seconds=self._finite_or_none(
                sampling["median"]
            ),
            minimum_sampling_seconds=self._finite_or_none(
                sampling["minimum"]
            ),
            maximum_sampling_seconds=self._finite_or_none(
                sampling["maximum"]
            ),

            zero_value_count=zero_value_count,
        )

    # --------------------------------------------------------
    # HELPERS
    # --------------------------------------------------------

    @staticmethod
    def _duration_seconds(
        index: pd.DatetimeIndex,
    ) -> Optional[float]:

        if len(index) < 2:
            if len(index) == 1:
                return 0.0

            return None

        delta = (
            index.max()
            - index.min()
        ).total_seconds()

        return float(delta)

    @staticmethod
    def _sampling_statistics(
        index: pd.DatetimeIndex,
    ) -> dict[str, Optional[float]]:

        if len(index) < 2:
            return {
                "median": None,
                "minimum": None,
                "maximum": None,
            }

        deltas = (
            index.to_series()
            .diff()
            .dt.total_seconds()
            .dropna()
        )

        # Only positive intervals represent forward
        # sampling intervals.
        deltas = deltas[
            deltas > 0
        ]

        if deltas.empty:
            return {
                "median": None,
                "minimum": None,
                "maximum": None,
            }

        return {
            "median": float(
                deltas.median()
            ),
            "minimum": float(
                deltas.min()
            ),
            "maximum": float(
                deltas.max()
            ),
        }

    @staticmethod
    def _timestamp_string(
        value: Any,
    ) -> Optional[str]:

        if value is None or pd.isna(value):
            return None

        timestamp = pd.Timestamp(
            value
        )

        return timestamp.isoformat()

    @staticmethod
    def _finite_or_none(
        value: Optional[float],
    ) -> Optional[float]:

        if value is None:
            return None

        value = float(value)

        if not math.isfinite(value):
            return None

        return value

    @staticmethod
    def _build_summary(
        results: list[StatisticalResult],
    ) -> dict[str, Any]:

        if not results:
            return {
                "parameters_with_valid_data": 0,
                "parameters_without_valid_data": 0,
                "total_samples": 0,
                "total_valid_samples": 0,
                "total_missing_samples": 0,
                "parameter_status_counts": {},
            }

        status_counts: dict[str, int] = {}

        for result in results:
            status_counts[result.status] = (
                status_counts.get(
                    result.status,
                    0,
                )
                + 1
            )

        return {
            "parameters_with_valid_data": sum(
                1
                for result in results
                if result.valid_samples > 0
            ),
            "parameters_without_valid_data": sum(
                1
                for result in results
                if result.valid_samples == 0
            ),
            "total_samples": sum(
                result.total_samples
                for result in results
            ),
            "total_valid_samples": sum(
                result.valid_samples
                for result in results
            ),
            "total_missing_samples": sum(
                result.missing_samples
                for result in results
            ),
            "parameter_status_counts": status_counts,
        }


# ============================================================
# SELF-TEST
# ============================================================

def run_statistical_engine_self_test(
    analysis: StatisticalAnalysis,
) -> dict[str, Any]:

    errors: list[str] = []

    if (
        analysis.parameter_count
        != analysis.result_count
    ):
        errors.append(
            "parameter_count does not equal "
            "result_count."
        )

    ids = [
        result.parameter_id
        for result in analysis.results
    ]

    if len(ids) != len(set(ids)):
        errors.append(
            "Duplicate parameter IDs exist in "
            "statistical results."
        )

    for result in analysis.results:

        if result.total_samples < 0:
            errors.append(
                f"Negative total sample count: "
                f"{result.parameter_id}"
            )

        if result.valid_samples < 0:
            errors.append(
                f"Negative valid sample count: "
                f"{result.parameter_id}"
            )

        if result.missing_samples < 0:
            errors.append(
                f"Negative missing sample count: "
                f"{result.parameter_id}"
            )

        if (
            result.valid_samples
            + result.missing_samples
            != result.total_samples
        ):
            errors.append(
                "Sample reconciliation failed for "
                f"{result.parameter_id}."
            )

        if result.valid_samples > 0:

            if result.minimum is None:
                errors.append(
                    f"Missing minimum for "
                    f"{result.parameter_id}"
                )

            if result.maximum is None:
                errors.append(
                    f"Missing maximum for "
                    f"{result.parameter_id}"
                )

            if result.mean is None:
                errors.append(
                    f"Missing mean for "
                    f"{result.parameter_id}"
                )

            if result.median is None:
                errors.append(
                    f"Missing median for "
                    f"{result.parameter_id}"
                )

            if (
                result.minimum is not None
                and result.maximum is not None
                and result.minimum
                > result.maximum
            ):
                errors.append(
                    f"Minimum > maximum for "
                    f"{result.parameter_id}"
                )

    return {
        "PASS": not errors,
        "errors": errors,
        "parameter_count": (
            analysis.parameter_count
        ),
        "result_count": (
            analysis.result_count
        ),
    }


# ============================================================
# PUBLIC RUNNER
# ============================================================

def run_statistical_analysis(
    dataset: Any,
    output_path: Path | str,
) -> StatisticalAnalysis:

    engine = StatisticalEngine(
        dataset
    )

    analysis = engine.build()

    self_test = (
        run_statistical_engine_self_test(
            analysis
        )
    )

    if not self_test["PASS"]:
        raise ValueError(
            "statistical engine "
            "self-test failed:\n"
            + "\n".join(
                self_test["errors"]
            )
        )

    analysis.save(
        output_path
    )

    print()
    print("=" * 72)
    print("STATISTICAL ANALYSIS")
    print("=" * 72)

    print()
    print("Dataset")

    print(
        f"  Source file              : "
        f"{analysis.source_file}"
    )

    print(
        f"  Parameters analysed      : "
        f"{analysis.parameter_count}"
    )

    print(
        f"  Statistical results      : "
        f"{analysis.result_count}"
    )

    print()
    print("Evidence summary")

    print(
        "  Parameters with valid data : "
        f"{analysis.summary['parameters_with_valid_data']}"
    )

    print(
        "  Parameters without data    : "
        f"{analysis.summary['parameters_without_valid_data']}"
    )

    print(
        "  Total valid samples        : "
        f"{analysis.summary['total_valid_samples']}"
    )

    print(
        "  Total missing samples      : "
        f"{analysis.summary['total_missing_samples']}"
    )

    print()
    print(
        "self-test           : PASS"
    )

    print()
    print(
        "statistical analysis "
        "report written to:"
    )

    print(
        f"  {output_path}"
    )

    return analysis