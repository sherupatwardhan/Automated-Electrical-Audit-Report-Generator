from __future__ import annotations

"""
Power Factor Analysis — M1

Scope
-----
Analyses measured:
    - True power factor
    - Displacement power factor (Cos phi / DPF)
    - Tan phi
    - Phase comparison
    - Low-PF periods when an explicit threshold is supplied
    - Measurement/data-quality metadata

Engineering rules
-----------------
- Operates on the normalized dataset.
- Does not invent PF limits or tariff thresholds.
- Does not calculate a substitute PF from kW/kVA.
- Does not infer APFC/capacitor-bank operation unless supporting
  operating-status data exists.
- Keeps measured values separate from interpretation.
"""

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Optional
import json
import math

import pandas as pd


MODULE_VERSION = "1.0.0"


PF_PARAMETER = "power_factor"
DPF_PARAMETER = "displacement_power_factor"
TAN_PHI_PARAMETER = "tan_phi"

PHASES = ("L1", "L2", "L3", "total")


@dataclass
class PFSeriesStatistics:
    parameter_id: str
    source_sheet: str
    source_column: str
    original_parameter: str
    normalized_parameter: str
    phase: Optional[str]
    unit: Optional[str]
    measurement: Optional[str]

    minimum: Optional[float]
    maximum: Optional[float]
    average: Optional[float]
    median: Optional[float]
    standard_deviation: Optional[float]
    range: Optional[float]

    minimum_timestamp: Optional[str]
    maximum_timestamp: Optional[str]

    valid_sample_count: int
    missing_sample_count: int
    non_numeric_sample_count: int

    first_timestamp: Optional[str]
    last_timestamp: Optional[str]
    median_sampling_seconds: Optional[float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PFAnalysis:
    module: str
    module_version: str
    source_file: str
    series: list[PFSeriesStatistics]
    quantities: list[str]
    phase_comparison: dict[str, Any]
    low_pf_threshold: Optional[float]
    low_pf_periods: list[dict[str, Any]]
    interpretation_notes: list[str]
    self_test: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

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
    except (TypeError, ValueError):
        return None

    if not math.isfinite(value):
        return None

    return round(value, digits)


def _timestamp_iso(
    value: Any,
) -> Optional[str]:

    if value is None or pd.isna(value):
        return None

    ts = pd.Timestamp(value)

    if pd.isna(ts):
        return None

    return ts.isoformat()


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


def _normalise_phase(
    phase: Optional[str],
) -> Optional[str]:

    if phase is None:
        return None

    text = str(phase).strip().lower()

    mapping = {
        "1": "L1",
        "l1": "L1",
        "phase1": "L1",
        "phase 1": "L1",

        "2": "L2",
        "l2": "L2",
        "phase2": "L2",
        "phase 2": "L2",

        "3": "L3",
        "l3": "L3",
        "phase3": "L3",
        "phase 3": "L3",

        "t": "total",
        "total": "total",
    }

    return mapping.get(
        text,
        str(phase),
    )


class PowerFactorAnalysisEngine:

    def __init__(
        self,
        normalized_dataset: Any,
        low_pf_threshold: Optional[float] = None,
    ):

        self.dataset = normalized_dataset
        self.low_pf_threshold = low_pf_threshold

        if low_pf_threshold is not None:

            if not math.isfinite(
                float(low_pf_threshold)
            ):
                raise ValueError(
                    "low_pf_threshold must be finite."
                )

            if not 0.0 <= float(
                low_pf_threshold
            ) <= 1.0:

                raise ValueError(
                    "low_pf_threshold must be between 0 and 1."
                )

    def _find_descriptors(
        self,
        normalized_parameter: str,
    ) -> list[Any]:

        result = []

        for descriptor in self.dataset.parameters.values():

            if (
                getattr(
                    descriptor,
                    "normalized_parameter",
                    None,
                )
                == normalized_parameter
            ):
                result.append(descriptor)

        result.sort(
            key=lambda d: (
                PHASES.index(
                    _normalise_phase(
                        getattr(
                            d,
                            "phase",
                            None,
                        )
                    )
                )
                if _normalise_phase(
                    getattr(
                        d,
                        "phase",
                        None,
                    )
                ) in PHASES
                else 99,

                str(
                    getattr(
                        d,
                        "parameter_id",
                        "",
                    )
                ),
            )
        )

        return result

    def _analyse_descriptor(
        self,
        descriptor: Any,
    ) -> PFSeriesStatistics:

        parameter_id = descriptor.parameter_id

        values = self.dataset.values[
            parameter_id
        ]

        numeric = pd.to_numeric(
            values,
            errors="coerce",
        )

        valid = numeric.dropna()

        missing_count = int(
            numeric.isna().sum()
        )

        non_numeric_count = int(
            pd.to_numeric(
                values,
                errors="coerce",
            ).isna().sum()
            - pd.isna(values).sum()
        )

        if valid.empty:

            return PFSeriesStatistics(
                parameter_id=parameter_id,
                source_sheet=descriptor.source_sheet,
                source_column=descriptor.source_column,
                original_parameter=descriptor.original_parameter,
                normalized_parameter=descriptor.normalized_parameter,
                phase=_normalise_phase(
                    descriptor.phase
                ),
                unit=descriptor.unit,
                measurement=descriptor.measurement,

                minimum=None,
                maximum=None,
                average=None,
                median=None,
                standard_deviation=None,
                range=None,

                minimum_timestamp=None,
                maximum_timestamp=None,

                valid_sample_count=0,
                missing_sample_count=missing_count,
                non_numeric_sample_count=non_numeric_count,

                first_timestamp=None,
                last_timestamp=None,
                median_sampling_seconds=None,
            )

        minimum = float(valid.min())
        maximum = float(valid.max())

        min_mask = numeric == minimum
        max_mask = numeric == maximum

        min_timestamp = (
            numeric.index[min_mask.argmax()]
            if bool(min_mask.any())
            else None
        )

        max_timestamp = (
            numeric.index[max_mask.argmax()]
            if bool(max_mask.any())
            else None
        )

        return PFSeriesStatistics(
            parameter_id=parameter_id,
            source_sheet=descriptor.source_sheet,
            source_column=descriptor.source_column,
            original_parameter=descriptor.original_parameter,
            normalized_parameter=descriptor.normalized_parameter,
            phase=_normalise_phase(
                descriptor.phase
            ),
            unit=descriptor.unit,
            measurement=descriptor.measurement,

            minimum=_round(minimum),
            maximum=_round(maximum),
            average=_round(valid.mean()),
            median=_round(valid.median()),
            standard_deviation=_round(
                valid.std(ddof=0)
            ),
            range=_round(
                maximum - minimum
            ),

            minimum_timestamp=_timestamp_iso(
                min_timestamp
            ),
            maximum_timestamp=_timestamp_iso(
                max_timestamp
            ),

            valid_sample_count=int(
                valid.count()
            ),

            missing_sample_count=missing_count,
            non_numeric_sample_count=non_numeric_count,

            first_timestamp=_timestamp_iso(
                numeric.index.min()
            ),
            last_timestamp=_timestamp_iso(
                numeric.index.max()
            ),

            median_sampling_seconds=_sampling_seconds(
                numeric
            ),
        )

    def _phase_comparison(
        self,
        pf_series: list[PFSeriesStatistics],
    ) -> dict[str, Any]:

        values = {}

        for item in pf_series:

            phase = item.phase

            if phase not in {
                "L1",
                "L2",
                "L3",
                "total",
            }:
                continue

            values[phase] = {
                "minimum": item.minimum,
                "average": item.average,
                "maximum": item.maximum,
            }

        phase_averages = {
            phase: data["average"]
            for phase, data in values.items()
            if phase in {
                "L1",
                "L2",
                "L3",
            }
            and data["average"] is not None
        }

        lowest_average_phase = None
        highest_average_phase = None

        if phase_averages:

            lowest_average_phase = min(
                phase_averages,
                key=phase_averages.get,
            )

            highest_average_phase = max(
                phase_averages,
                key=phase_averages.get,
            )

        return {
            "phase_statistics": values,
            "lowest_average_phase": lowest_average_phase,
            "highest_average_phase": highest_average_phase,
        }

    def _low_pf_periods(
        self,
    ) -> list[dict[str, Any]]:

        if self.low_pf_threshold is None:
            return []

        descriptors = self._find_descriptors(
            PF_PARAMETER
        )

        total = None

        for descriptor in descriptors:

            if (
                _normalise_phase(
                    descriptor.phase
                )
                == "total"
            ):
                total = descriptor
                break

        if total is None:
            return []

        series = pd.to_numeric(
            self.dataset.values[
                total.parameter_id
            ],
            errors="coerce",
        )

        mask = (
            series
            < float(self.low_pf_threshold)
        )

        if not bool(mask.any()):
            return []

        timestamps = pd.to_datetime(
            series.index,
            errors="coerce",
        )

        periods = []

        start = None
        previous = None

        for ts, is_low in zip(
            timestamps,
            mask.to_numpy(),
        ):

            if (
                not is_low
                or pd.isna(ts)
            ):

                if start is not None:

                    periods.append(
                        self._build_low_pf_period(
                            series,
                            start,
                            previous,
                        )
                    )

                    start = None
                    previous = None

                continue

            if start is None:

                start = ts

            elif previous is not None:

                delta = (
                    ts - previous
                ).total_seconds()

                median_interval = (
                    self._median_interval(
                        series
                    )
                )

                if (
                    median_interval is not None
                    and delta
                    > 1.5 * median_interval
                ):

                    periods.append(
                        self._build_low_pf_period(
                            series,
                            start,
                            previous,
                        )
                    )

                    start = ts

            previous = ts

        if start is not None:

            periods.append(
                self._build_low_pf_period(
                    series,
                    start,
                    previous,
                )
            )

        return periods

    def _median_interval(
        self,
        series: pd.Series,
    ) -> Optional[float]:

        return _sampling_seconds(
            series
        )

    def _build_low_pf_period(
        self,
        series: pd.Series,
        start: Any,
        end: Any,
    ) -> dict[str, Any]:

        window = series.loc[
            (
                series.index >= start
            )
            & (
                series.index <= end
            )
        ].dropna()

        if window.empty:

            minimum = None
            average = None

        else:

            minimum = _round(
                window.min()
            )

            average = _round(
                window.mean()
            )

        duration_seconds = (
            pd.Timestamp(end)
            - pd.Timestamp(start)
        ).total_seconds()

        return {
            "start_timestamp":
                _timestamp_iso(start),

            "end_timestamp":
                _timestamp_iso(end),

            "duration_seconds":
                _round(
                    duration_seconds,
                    3,
                ),

            "minimum_pf":
                minimum,

            "average_pf":
                average,

            "threshold":
                _round(
                    self.low_pf_threshold
                ),

            "sample_count":
                int(
                    window.count()
                ),
        }

    def _self_test(
        self,
        results: list[PFSeriesStatistics],
    ) -> dict[str, Any]:

        errors = []

        for item in results:

            descriptor = self.dataset.parameters[
                item.parameter_id
            ]

            values = pd.to_numeric(
                self.dataset.values[
                    item.parameter_id
                ],
                errors="coerce",
            ).dropna()

            if values.empty:
                continue

            checks = {
                "minimum": item.minimum,
                "maximum": item.maximum,
                "average": item.average,
                "median": item.median,
                "standard_deviation":
                    item.standard_deviation,
            }

            expected = {
                "minimum":
                    _round(values.min()),

                "maximum":
                    _round(values.max()),

                "average":
                    _round(values.mean()),

                "median":
                    _round(values.median()),

                "standard_deviation":
                    _round(
                        values.std(
                            ddof=0
                        )
                    ),
            }

            for key, actual in checks.items():

                if actual != expected[key]:

                    errors.append(
                        f"{item.parameter_id}: "
                        f"{key}: "
                        f"actual={actual}, "
                        f"expected={expected[key]}"
                    )

            if (
                descriptor.source_sheet
                != item.source_sheet
            ):

                errors.append(
                    f"{item.parameter_id}: "
                    f"source_sheet mismatch"
                )

        return {
            "status":
                "PASS"
                if not errors
                else "FAIL",

            "errors":
                errors,
        }

    def analyse(self) -> PFAnalysis:

        all_results = []

        for parameter in (
            PF_PARAMETER,
            DPF_PARAMETER,
            TAN_PHI_PARAMETER,
        ):

            for descriptor in self._find_descriptors(
                parameter
            ):

                all_results.append(
                    self._analyse_descriptor(
                        descriptor
                    )
                )

        quantities = []

        if any(
            item.normalized_parameter
            == PF_PARAMETER
            for item in all_results
        ):
            quantities.append(
                PF_PARAMETER
            )

        if any(
            item.normalized_parameter
            == DPF_PARAMETER
            for item in all_results
        ):
            quantities.append(
                DPF_PARAMETER
            )

        if any(
            item.normalized_parameter
            == TAN_PHI_PARAMETER
            for item in all_results
        ):
            quantities.append(
                TAN_PHI_PARAMETER
            )

        interpretation_notes = []

        if self.low_pf_threshold is None:

            interpretation_notes.append(
                "Low-PF period detection was not "
                "activated because no project/customer "
                "PF threshold was supplied."
            )

        interpretation_notes.append(
            "No tariff, penalty, incentive, or "
            "compliance threshold has been assumed."
        )

        interpretation_notes.append(
            "APFC/capacitor-bank behaviour is not "
            "inferred from PF alone; supporting "
            "operating-status or correlated "
            "reactive-power evidence is required."
        )

        return PFAnalysis(
            module="power_factor_analysis",
            module_version=MODULE_VERSION,
            source_file=str(
                self.dataset.source_file
            ),
            series=all_results,
            quantities=quantities,
            phase_comparison=self._phase_comparison(
                [
                    item
                    for item in all_results
                    if item.normalized_parameter
                    == PF_PARAMETER
                ]
            ),
            low_pf_threshold=self.low_pf_threshold,
            low_pf_periods=self._low_pf_periods(),
            interpretation_notes=interpretation_notes,
            self_test=self._self_test(
                all_results
            ),
        )


def run_pf_analysis(
    dataset: Any,
    output_path: Optional[Path | str] = None,
    low_pf_threshold: Optional[float] = None,
) -> PFAnalysis:

    """
    Public entry point used by main.py.
    """

    engine = PowerFactorAnalysisEngine(
        normalized_dataset=dataset,
        low_pf_threshold=low_pf_threshold,
    )

    analysis = engine.analyse()

    if output_path is not None:
        analysis.save(
            output_path
        )

    return analysis


if __name__ == "__main__":

    raise SystemExit(
        "This module is library code. "
        "Run it through main.py."
    )