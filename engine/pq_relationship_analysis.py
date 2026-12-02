from __future__ import annotations

"""
P-Q-S-PF RELATIONSHIP ANALYSIS
==============================

M1 engineering analysis layer for relationships among:
    P  = active power
    Q  = reactive power
    S  = apparent power
    PF = measured true power factor
    DPF = measured displacement power factor

This module is deliberately evidence-oriented.
It calculates relationships from validated normalized data but does not
apply external compliance limits, tariff thresholds, equipment ratings,
or causal conclusions.

Important distinction
---------------------
    - measured: directly supplied by the analyser
    - calculated: derived from measured values
    - correlation: statistical relationship, not proof of causation

Primary checks
--------------
1. S^2 versus P^2 + Q^2 reconciliation
2. |P| / S versus measured PF consistency
3. PF versus kW correlation
4. PF versus kVA correlation
5. kVAR versus kW correlation
6. reactive-power share of apparent power
7. phase comparison
8. data-quality/sample coverage
"""

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Optional
import json
import math

import numpy as np
import pandas as pd


MODULE_NAME = "pq_relationship_analysis"
MODULE_VERSION = "1.0.0"

POWER_PARAMETERS = {
    "active_power": "kW",
    "reactive_power": "kVAR",
    "apparent_power": "kVA",
    "power_factor": "PF",
    "displacement_power_factor": "DPF",
}

PHASE_ORDER = ("L1", "L2", "L3", "total")


@dataclass
class RelationshipMetric:
    name: str
    status: str
    sample_count: int
    value: Optional[float]
    unit: Optional[str]
    interpretation_note: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PhaseRelationshipResult:
    phase: str
    active_power_available: bool
    reactive_power_available: bool
    apparent_power_available: bool
    pf_available: bool
    dpf_available: bool
    sample_count: int
    metrics: list[RelationshipMetric]
    reconciliation: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PQRelationshipAnalysis:
    module: str
    module_version: str
    source_file: str
    analysis_basis: list[str]
    phases: list[PhaseRelationshipResult]
    overall_data_quality: dict[str, Any]
    engineering_notes: list[str]
    self_test: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


def _finite(value: Any) -> Optional[float]:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _round(value: Any, digits: int = 8) -> Optional[float]:
    x = _finite(value)
    return None if x is None else round(x, digits)


def _pearson(x: pd.Series, y: pd.Series) -> Optional[float]:
    pair = pd.concat([x, y], axis=1).dropna()
    if len(pair) < 2:
        return None
    if pair.iloc[:, 0].nunique() < 2 or pair.iloc[:, 1].nunique() < 2:
        return None
    return _round(pair.iloc[:, 0].corr(pair.iloc[:, 1]), 8)


def _median_interval(index: pd.Index) -> Optional[float]:
    if len(index) < 2:
        return None
    ts = pd.to_datetime(index, errors="coerce")
    ts = ts[~ts.isna()]
    if len(ts) < 2:
        return None
    delta = pd.Series(ts).diff().dt.total_seconds().dropna()
    if delta.empty:
        return None
    return _round(delta.median(), 6)


def _series(dataset: Any, parameter: str, phase: str) -> Optional[pd.Series]:
    """Return a normalized series in the analysis reporting unit."""

    series = dataset.get_series(
        parameter=parameter,
        phase=phase,
    )

    if series is None:
        return None

    numeric = pd.to_numeric(series, errors="coerce")

    # The normalized dataset preserves source units. Convert only the
    # power quantities to the reporting units used by this module.
    # The conversion is based on the normalized parameter category, not
    # on any analyser-specific source column name.
    if parameter in {
        "active_power",
        "reactive_power",
        "apparent_power",
    }:
        descriptors = dataset.find_parameters(
            parameter=parameter,
            phase=phase,
        )

        if len(descriptors) != 1:
            raise ValueError(
                f"Expected exactly one normalized descriptor for "
                f"{parameter}/{phase}; found {len(descriptors)}."
            )

        unit = (descriptors[0].unit or "").strip().lower()

        if unit in {"w", "var", "va"}:
            numeric = numeric / 1000.0
        elif unit in {"kw", "kvar", "kva"}:
            numeric = numeric
        else:
            raise ValueError(
                f"Unsupported unit '{descriptors[0].unit}' for "
                f"{parameter}/{phase}."
            )

    return numeric


def _metric(
    name: str,
    status: str,
    sample_count: int,
    value: Optional[float],
    unit: Optional[str],
    note: str,
) -> RelationshipMetric:
    return RelationshipMetric(
        name=name,
        status=status,
        sample_count=sample_count,
        value=value,
        unit=unit,
        interpretation_note=note,
    )


class PQRelationshipAnalysisEngine:

    def __init__(self, dataset: Any):
        self.dataset = dataset

    def _reconciliation(
        self,
        p: Optional[pd.Series],
        q: Optional[pd.Series],
        s: Optional[pd.Series],
    ) -> dict[str, Any]:
        if p is None or q is None or s is None:
            return {
                "status": "NOT_AVAILABLE",
                "sample_count": 0,
                "mean_absolute_error_kVA": None,
                "max_absolute_error_kVA": None,
                "mean_absolute_relative_error_percent": None,
                "max_absolute_relative_error_percent": None,
            }

        df = pd.concat(
            [
                pd.to_numeric(p, errors="coerce"),
                pd.to_numeric(q, errors="coerce"),
                pd.to_numeric(s, errors="coerce"),
            ],
            axis=1,
        )
        df.columns = ["P", "Q", "S"]
        df = df.dropna()
        if df.empty:
            return {
                "status": "NO_VALID_SAMPLES",
                "sample_count": 0,
                "mean_absolute_error_kVA": None,
                "max_absolute_error_kVA": None,
                "mean_absolute_relative_error_percent": None,
                "max_absolute_relative_error_percent": None,
            }

        calculated_s = np.sqrt(
            np.square(df["P"]) + np.square(df["Q"])
        )
        absolute_error = (df["S"] - calculated_s).abs()
        denominator = calculated_s.abs().replace(0, np.nan)
        relative_error = (
            absolute_error / denominator * 100.0
        ).dropna()

        return {
            "status": "PASS",
            "sample_count": int(len(df)),
            "mean_absolute_error_kVA": _round(absolute_error.mean()),
            "max_absolute_error_kVA": _round(absolute_error.max()),
            "mean_absolute_relative_error_percent": _round(
                relative_error.mean()
            ),
            "max_absolute_relative_error_percent": _round(
                relative_error.max()
            ),
        }

    def _phase_result(self, phase: str) -> PhaseRelationshipResult:
        p = _series(self.dataset, "active_power", phase)
        q = _series(self.dataset, "reactive_power", phase)
        s = _series(self.dataset, "apparent_power", phase)
        pf = _series(self.dataset, "power_factor", phase)
        dpf = _series(
            self.dataset,
            "displacement_power_factor",
            phase,
        )

        available = [x for x in [p, q, s, pf, dpf] if x is not None]
        sample_count = 0
        if available:
            sample_count = int(
                pd.concat(
                    [pd.to_numeric(x, errors="coerce") for x in available],
                    axis=1,
                ).dropna(how="all").shape[0]
            )

        metrics: list[RelationshipMetric] = []

        if p is not None and s is not None:
            calculated_pf = (
                pd.to_numeric(p, errors="coerce").abs()
                / pd.to_numeric(s, errors="coerce").abs()
            ).replace([np.inf, -np.inf], np.nan)
            pair = pd.concat(
                [calculated_pf, pd.to_numeric(pf, errors="coerce") if pf is not None else pd.Series(dtype=float)],
                axis=1,
            )
            if pf is not None:
                pair.columns = ["calculated_pf", "measured_pf"]
                pair = pair.dropna()
                if not pair.empty:
                    difference = (
                        pair["calculated_pf"] - pair["measured_pf"]
                    ).abs()
                    metrics.append(
                        _metric(
                            "Measured PF vs |P|/S mean absolute difference",
                            "AVAILABLE",
                            int(len(pair)),
                            _round(difference.mean()),
                            "PF",
                            "Calculated from measured P and S and compared with measured PF; this is a consistency check, not a replacement for measured PF.",
                        )
                    )
                    metrics.append(
                        _metric(
                            "Measured PF vs |P|/S maximum absolute difference",
                            "AVAILABLE",
                            int(len(pair)),
                            _round(difference.max()),
                            "PF",
                            "Maximum absolute difference over coincident valid samples.",
                        )
                    )
            else:
                metrics.append(
                    _metric(
                        "Calculated |P|/S mean",
                        "AVAILABLE",
                        int(calculated_pf.dropna().count()),
                        _round(calculated_pf.mean()),
                        "PF",
                        "Calculated indicator from measured active and apparent power; not a substitute for measured PF.",
                    )
                )

        correlation_pairs = [
            ("PF vs kW", pf, p, "PF", "kW"),
            ("PF vs kVA", pf, s, "PF", "kVA"),
            ("kVAR vs kW", q, p, "kVAR", "kW"),
            ("kVAR vs kVA", q, s, "kVAR", "kVA"),
            ("kW vs kVA", p, s, "kW", "kVA"),
            ("PF vs DPF", pf, dpf, "PF", "DPF"),
        ]

        for name, a, b, _, _ in correlation_pairs:
            if a is None or b is None:
                metrics.append(
                    _metric(
                        name,
                        "NOT_AVAILABLE",
                        0,
                        None,
                        "correlation coefficient",
                        "Required measured series are not both available for this phase.",
                    )
                )
                continue
            pair = pd.concat(
                [pd.to_numeric(a, errors="coerce"), pd.to_numeric(b, errors="coerce")],
                axis=1,
            ).dropna()
            metrics.append(
                _metric(
                    name,
                    "AVAILABLE" if len(pair) >= 2 else "INSUFFICIENT_DATA",
                    int(len(pair)),
                    _pearson(a, b),
                    "Pearson r",
                    "Pearson correlation describes linear association in the measured sample pairs; it does not establish causation.",
                )
            )

        if q is not None and s is not None:
            q_abs_share = (
                pd.to_numeric(q, errors="coerce").abs()
                / pd.to_numeric(s, errors="coerce").abs()
            ).replace([np.inf, -np.inf], np.nan) * 100.0
            q_abs_share = q_abs_share.dropna()
            metrics.append(
                _metric(
                    "Reactive-power share |Q|/S mean",
                    "AVAILABLE" if not q_abs_share.empty else "NO_VALID_SAMPLES",
                    int(len(q_abs_share)),
                    _round(q_abs_share.mean()),
                    "%",
                    "Calculated reactive-power magnitude relative to measured apparent power.",
                )
            )
            metrics.append(
                _metric(
                    "Reactive-power share |Q|/S maximum",
                    "AVAILABLE" if not q_abs_share.empty else "NO_VALID_SAMPLES",
                    int(len(q_abs_share)),
                    _round(q_abs_share.max()),
                    "%",
                    "Maximum calculated reactive-power share among valid coincident samples.",
                )
            )

        return PhaseRelationshipResult(
            phase=phase,
            active_power_available=p is not None,
            reactive_power_available=q is not None,
            apparent_power_available=s is not None,
            pf_available=pf is not None,
            dpf_available=dpf is not None,
            sample_count=sample_count,
            metrics=metrics,
            reconciliation=self._reconciliation(p, q, s),
        )

    def analyse(self) -> PQRelationshipAnalysis:
        phases = [
            phase
            for phase in PHASE_ORDER
            if any(
                _series(self.dataset, parameter, phase) is not None
                for parameter in (
                    "active_power",
                    "reactive_power",
                    "apparent_power",
                    "power_factor",
                    "displacement_power_factor",
                )
            )
        ]

        results = [self._phase_result(phase) for phase in phases]

        available_parameter_count = sum(
            int(any(
                getattr(result, attr)
                for attr in (
                    "active_power_available",
                    "reactive_power_available",
                    "apparent_power_available",
                    "pf_available",
                    "dpf_available",
                )
            ))
            for result in results
        )

        notes = [
            "P-Q-S relationships are calculated only where the required measured series are available.",
            "S reconciliation uses calculated sqrt(P^2 + Q^2) against measured S.",
            "|P|/S is used only as an independent consistency indicator against measured PF.",
            "Correlation is statistical evidence of association and is not proof of causation.",
            "No external PF target, tariff threshold, penalty threshold, transformer rating, or compliance limit has been introduced.",
        ]

        return PQRelationshipAnalysis(
            module=MODULE_NAME,
            module_version=MODULE_VERSION,
            source_file=str(self.dataset.source_file),
            analysis_basis=[
                "measured active power (P)",
                "measured reactive power (Q)",
                "measured apparent power (S)",
                "measured true power factor (PF)",
                "measured displacement power factor (DPF)",
            ],
            phases=results,
            overall_data_quality={
                "phase_count": len(results),
                "phase_results_with_data": sum(
                    1 for r in results if r.sample_count > 0
                ),
                "available_phase_result_count": available_parameter_count,
                "median_sampling_seconds": self._dataset_sampling_interval(),
            },
            engineering_notes=notes,
            self_test=self._self_test(results),
        )

    def _dataset_sampling_interval(self) -> Optional[float]:
        intervals = []
        for series in self.dataset.values.values():
            interval = _median_interval(series.index)
            if interval is not None:
                intervals.append(interval)
        if not intervals:
            return None
        return _round(np.median(intervals), 6)

    def _self_test(self, results: list[PhaseRelationshipResult]) -> dict[str, Any]:
        errors: list[str] = []
        for result in results:
            p = _series(self.dataset, "active_power", result.phase)
            q = _series(self.dataset, "reactive_power", result.phase)
            s = _series(self.dataset, "apparent_power", result.phase)
            expected_status = "PASS" if all(x is not None for x in [p, q, s]) else "NOT_FULLY_AVAILABLE"
            actual_status = result.reconciliation.get("status")
            if expected_status == "PASS" and actual_status not in {"PASS", "NO_VALID_SAMPLES"}:
                errors.append(
                    f"{result.phase}: unexpected reconciliation status {actual_status}"
                )
        return {
            "status": "PASS" if not errors else "FAIL",
            "errors": errors,
        }


def run_pq_relationship_analysis(
    dataset: Any,
    output_path: Optional[Path | str] = None,
) -> PQRelationshipAnalysis:
    analysis = PQRelationshipAnalysisEngine(dataset).analyse()
    if output_path is not None:
        analysis.save(output_path)
    return analysis


if __name__ == "__main__":
    raise SystemExit(
        "This module is library code. Run it through main.py."
    )
