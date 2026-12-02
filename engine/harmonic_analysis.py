"""
Harmonic Analysis Engine
========================

M1 Power Quality harmonic analysis.

The engine operates only on harmonic information actually present in the
normalized dataset. It does not apply external harmonic limits, standards,
compliance thresholds, tariff assumptions, or causal conclusions.

Supported source representations in the current normalized model include:
    voltage_harmonic_percent
    voltage_harmonic_rms
    current_harmonic_percent
    current_harmonic_rms
    apparent_power_harmonic

For individual harmonic percentage data, THD is calculated from H2..Hn as:
    THD(%) = sqrt(sum(H2%^2 ... Hn%^2))

For individual harmonic RMS data, a second calculated THD representation is
available as:
    THD(%) = sqrt(sum(H2^2 ... Hn^2)) / H1 * 100

These are explicitly labelled calculated values. Measured THDv/THDi from the
Recording sheet, when available, are retained separately for comparison.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd


MODULE_VERSION = "1.0.0"


@dataclass
class HarmonicSeriesResult:
    family: str
    representation: str
    phase: Optional[str]
    connection: Optional[str]
    harmonic_order: int
    unit: Optional[str]
    source_sheet: Optional[str]
    source_column: Optional[str]
    valid_count: int
    missing_count: int
    minimum: Optional[float]
    maximum: Optional[float]
    average: Optional[float]
    median: Optional[float]
    std_population: Optional[float]
    maximum_timestamp: Optional[str]


@dataclass
class HarmonicTHDResult:
    family: str
    representation: str
    phase: Optional[str]
    connection: Optional[str]
    formula: str
    highest_order_included: int
    valid_count: int
    missing_count: int
    minimum_percent: Optional[float]
    maximum_percent: Optional[float]
    average_percent: Optional[float]
    median_percent: Optional[float]
    std_population_percent: Optional[float]
    maximum_timestamp: Optional[str]


class HarmonicAnalysis:
    """Container for harmonic-analysis results."""

    def __init__(self, source_file: str | Path):
        self.source_file = str(source_file)
        self.module_version = MODULE_VERSION
        self.available_families: list[str] = []
        self.series: list[HarmonicSeriesResult] = []
        self.thd: list[HarmonicTHDResult] = []
        self.dominant_harmonics: list[dict[str, Any]] = []
        self.phase_comparisons: list[dict[str, Any]] = []
        self.load_correlations: list[dict[str, Any]] = []
        self.measured_thd_comparison: list[dict[str, Any]] = []
        self.data_quality: dict[str, Any] = {}
        self.self_test: dict[str, Any] = {}

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of the analysis result.

        HarmonicAnalysis is intentionally a normal container class because it
        has a custom __init__. Therefore dataclasses.asdict(self) cannot be
        used on the container itself. Nested result records are dataclasses
        and are converted with asdict().
        """

        return {
            "source_file": self.source_file,
            "module_version": self.module_version,
            "available_families": list(self.available_families),
            "series": [
                asdict(item)
                for item in self.series
            ],
            "thd": [
                asdict(item)
                for item in self.thd
            ],
            "dominant_harmonics": list(
                self.dominant_harmonics
            ),
            "phase_comparisons": list(
                self.phase_comparisons
            ),
            "load_correlations": list(
                self.load_correlations
            ),
            "measured_thd_comparison": list(
                self.measured_thd_comparison
            ),
            "data_quality": dict(
                self.data_quality
            ),
            "self_test": dict(
                self.self_test
            ),
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _safe_float(value: Any) -> Optional[float]:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x):
        return None
    return x


def _iso_timestamp(ts: Any) -> Optional[str]:
    if ts is None or pd.isna(ts):
        return None
    try:
        return pd.Timestamp(ts).isoformat()
    except Exception:
        return str(ts)


def _stats(series: pd.Series) -> dict[str, Any]:
    s = pd.to_numeric(series, errors="coerce")
    valid = s.dropna()
    if valid.empty:
        return {
            "valid_count": 0,
            "missing_count": int(len(s)),
            "minimum": None,
            "maximum": None,
            "average": None,
            "median": None,
            "std_population": None,
            "maximum_timestamp": None,
        }
    max_idx = valid.idxmax()
    return {
        "valid_count": int(valid.size),
        "missing_count": int(s.isna().sum()),
        "minimum": float(valid.min()),
        "maximum": float(valid.max()),
        "average": float(valid.mean()),
        "median": float(valid.median()),
        "std_population": float(valid.std(ddof=0)),
        "maximum_timestamp": _iso_timestamp(max_idx),
    }


def _pearson(x: pd.Series, y: pd.Series) -> Optional[float]:
    xy = pd.concat([pd.to_numeric(x, errors="coerce"), pd.to_numeric(y, errors="coerce")], axis=1).dropna()
    if len(xy) < 3:
        return None
    if xy.iloc[:, 0].nunique() < 2 or xy.iloc[:, 1].nunique() < 2:
        return None
    return float(xy.iloc[:, 0].corr(xy.iloc[:, 1]))


def _family_label(parameter: str) -> tuple[str, str]:
    if parameter == "voltage_harmonic_percent":
        return "voltage", "percent"
    if parameter == "voltage_harmonic_rms":
        return "voltage", "rms"
    if parameter == "current_harmonic_percent":
        return "current", "percent"
    if parameter == "current_harmonic_rms":
        return "current", "rms"
    if parameter == "apparent_power_harmonic":
        return "apparent_power", "percent"
    return parameter, "unknown"


def _descriptor_records(dataset: Any, parameter: str) -> list[Any]:
    return dataset.find_parameters(parameter=parameter)


def _get_series_from_descriptor(dataset: Any, descriptor: Any) -> pd.Series:
    # Use parameter_id directly so harmonic order/phase can never collide.
    return dataset.values[descriptor.parameter_id].copy()


def _measurement_value(dataset: Any, parameter: str, phase: Optional[str] = None) -> Optional[pd.Series]:
    try:
        return dataset.get_series(parameter=parameter, phase=phase)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------


def run_harmonic_analysis(
    dataset: Any,
    output_path: str | Path | None = None,
    highest_order: Optional[int] = None,
) -> HarmonicAnalysis:
    """Run manufacturer-independent harmonic analysis on a normalized dataset."""

    result = HarmonicAnalysis(dataset.source_file)

    families = [
        "voltage_harmonic_percent",
        "voltage_harmonic_rms",
        "current_harmonic_percent",
        "current_harmonic_rms",
        "apparent_power_harmonic",
    ]

    records_by_family: dict[str, list[Any]] = {}
    for parameter in families:
        records = _descriptor_records(dataset, parameter)
        if records:
            records_by_family[parameter] = records

    result.available_families = sorted(records_by_family)

    # ------------------------------------------------------------------
    # Individual harmonic statistics
    # ------------------------------------------------------------------
    for parameter, records in records_by_family.items():
        family, representation = _family_label(parameter)
        for descriptor in sorted(records, key=lambda d: (str(d.phase), str(d.connection), int(str(d.measurement)[1:]))):
            try:
                order = int(str(descriptor.measurement).upper().replace("H", ""))
            except Exception:
                continue
            if highest_order is not None and order > highest_order:
                continue

            series = _get_series_from_descriptor(dataset, descriptor)
            stats = _stats(series)
            result.series.append(
                HarmonicSeriesResult(
                    family=family,
                    representation=representation,
                    phase=descriptor.phase,
                    connection=descriptor.connection,
                    harmonic_order=order,
                    unit=descriptor.unit,
                    source_sheet=descriptor.source_sheet,
                    source_column=descriptor.source_column,
                    **stats,
                )
            )

    # ------------------------------------------------------------------
    # Calculated THD from harmonic percentage representation
    # ------------------------------------------------------------------
    thd_specs = [
        ("voltage_harmonic_percent", "voltage", "percent"),
        ("current_harmonic_percent", "current", "percent"),
    ]

    for parameter, family, representation in thd_specs:
        records = records_by_family.get(parameter, [])
        groups: dict[tuple[Optional[str], Optional[str]], dict[int, Any]] = {}
        for d in records:
            try:
                order = int(str(d.measurement).upper().replace("H", ""))
            except Exception:
                continue
            if highest_order is not None and order > highest_order:
                continue
            groups.setdefault((d.phase, d.connection), {})[order] = d

        for (phase, connection), harmonic_map in sorted(groups.items(), key=lambda x: (str(x[0][0]), str(x[0][1]))):
            orders = sorted(o for o in harmonic_map if o >= 2)
            if not orders:
                continue
            series_list = [_get_series_from_descriptor(dataset, harmonic_map[o]) for o in orders]
            frame = pd.concat(series_list, axis=1)

            numeric_frame = frame.apply(
                pd.to_numeric,
                errors="coerce",
            )

            thd_series = np.sqrt(
                np.square(numeric_frame).sum(
                    axis=1,
                    min_count=1,
                )
            )
            # A timestamp with all harmonic components missing remains missing.
            all_missing = frame.isna().all(axis=1)
            thd_series = thd_series.mask(all_missing)
            stats = _stats(thd_series)
            result.thd.append(
                HarmonicTHDResult(
                    family=family,
                    representation=representation,
                    phase=phase,
                    connection=connection,
                    formula=f"sqrt(sum(H2..H{max(orders)}^2)) from harmonic % values",
                    highest_order_included=max(orders),
                    **{f"{k}_percent" if k not in {"valid_count", "missing_count", "maximum_timestamp"} else k: v for k, v in stats.items()},
                )
            )

    # ------------------------------------------------------------------
    # Calculated THD from RMS harmonic representation
    # ------------------------------------------------------------------
    rms_specs = [
        ("voltage_harmonic_rms", "voltage"),
        ("current_harmonic_rms", "current"),
    ]
    for parameter, family in rms_specs:
        records = records_by_family.get(parameter, [])
        groups: dict[tuple[Optional[str], Optional[str]], dict[int, Any]] = {}
        for d in records:
            try:
                order = int(str(d.measurement).upper().replace("H", ""))
            except Exception:
                continue
            if highest_order is not None and order > highest_order:
                continue
            groups.setdefault((d.phase, d.connection), {})[order] = d

        for (phase, connection), harmonic_map in sorted(groups.items(), key=lambda x: (str(x[0][0]), str(x[0][1]))):
            orders = sorted(o for o in harmonic_map if o >= 2)
            if 1 not in harmonic_map or not orders:
                continue
            h1 = pd.to_numeric(_get_series_from_descriptor(dataset, harmonic_map[1]), errors="coerce")
            frame = pd.concat([pd.to_numeric(_get_series_from_descriptor(dataset, harmonic_map[o]), errors="coerce") for o in orders], axis=1)
            numerator = np.sqrt(np.square(frame).sum(axis=1, min_count=1))
            thd_series = (numerator / h1.replace(0, np.nan)) * 100.0
            stats = _stats(thd_series)
            result.thd.append(
                HarmonicTHDResult(
                    family=family,
                    representation="rms_calculated",
                    phase=phase,
                    connection=connection,
                    formula=f"sqrt(sum(H2..H{max(orders)}^2)) / H1 × 100 from RMS harmonics",
                    highest_order_included=max(orders),
                    **{f"{k}_percent" if k not in {"valid_count", "missing_count", "maximum_timestamp"} else k: v for k, v in stats.items()},
                )
            )

    # ------------------------------------------------------------------
    # Dominant harmonic identification from percent data.
    # Mean magnitude is used for ranking, excluding H0 and H1.
    # ------------------------------------------------------------------
    for parameter in ("voltage_harmonic_percent", "current_harmonic_percent", "apparent_power_harmonic"):
        records = records_by_family.get(parameter, [])
        groups: dict[tuple[Optional[str], Optional[str]], list[Any]] = {}
        for d in records:
            try:
                order = int(str(d.measurement).upper().replace("H", ""))
            except Exception:
                continue
            if order < 2 or (highest_order is not None and order > highest_order):
                continue
            groups.setdefault((d.phase, d.connection), []).append(d)

        family, representation = _family_label(parameter)
        for (phase, connection), items in groups.items():
            ranked = []
            for d in items:
                s = pd.to_numeric(_get_series_from_descriptor(dataset, d), errors="coerce")
                if s.notna().any():
                    ranked.append((float(s.abs().mean()), d))
            ranked.sort(key=lambda x: x[0], reverse=True)
            for rank, (mean_abs, d) in enumerate(ranked[:10], start=1):
                s = pd.to_numeric(_get_series_from_descriptor(dataset, d), errors="coerce")
                result.dominant_harmonics.append({
                    "family": family,
                    "representation": representation,
                    "phase": phase,
                    "connection": connection,
                    "rank": rank,
                    "harmonic_order": int(str(d.measurement)[1:]),
                    "mean_absolute_magnitude": mean_abs,
                    "maximum_magnitude": float(s.abs().max()),
                    "unit": d.unit,
                    "source_sheet": d.source_sheet,
                    "source_column": d.source_column,
                })

    # ------------------------------------------------------------------
    # Phase comparison: average magnitude for each harmonic order.
    # ------------------------------------------------------------------
    phase_groups: dict[tuple[str, str, Optional[str], int], list[HarmonicSeriesResult]] = {}
    for s in result.series:
        if s.phase is None:
            continue
        key = (s.family, s.representation, s.connection, s.harmonic_order)
        phase_groups.setdefault(key, []).append(s)

    for key, items in phase_groups.items():
        if len(items) < 2:
            continue
        result.phase_comparisons.append({
            "family": key[0],
            "representation": key[1],
            "connection": key[2],
            "harmonic_order": key[3],
            "phases": [i.phase for i in items],
            "average_by_phase": {i.phase: i.average for i in items},
            "maximum_by_phase": {i.phase: i.maximum for i in items},
        })

    # ------------------------------------------------------------------
    # Harmonic behaviour versus load.
    # THDi versus phase current RMS is the first generic correlation.
    # ------------------------------------------------------------------
    current_rms_by_phase = {
        phase: _measurement_value(dataset, "current", phase=phase)
        for phase in ("L1", "L2", "L3")
    }
    thd_percent = [x for x in result.thd if x.family == "current" and x.representation == "percent"]
    for t in thd_percent:
        if t.phase not in current_rms_by_phase or current_rms_by_phase[t.phase] is None:
            continue
        # Rebuild the time series from the underlying harmonic records.
        records = [d for d in records_by_family.get("current_harmonic_percent", []) if d.phase == t.phase and (d.connection == "current" or d.connection is None)]
        order_map = {}
        for d in records:
            try:
                order = int(str(d.measurement)[1:])
            except Exception:
                continue
            if order >= 2 and (highest_order is None or order <= highest_order):
                order_map[order] = d
        if not order_map:
            continue
        frame = pd.concat([pd.to_numeric(_get_series_from_descriptor(dataset, order_map[o]), errors="coerce") for o in sorted(order_map)], axis=1)
        thd_series = np.sqrt(np.square(frame).sum(axis=1, min_count=1))
        corr = _pearson(thd_series, current_rms_by_phase[t.phase])
        result.load_correlations.append({
            "relationship": "THDi_vs_current_RMS",
            "phase": t.phase,
            "pearson_r": corr,
            "valid_pair_count": int(pd.concat([thd_series, current_rms_by_phase[t.phase]], axis=1).dropna().shape[0]),
            "interpretation": "Statistical correlation only; not proof of causation.",
        })

    # ------------------------------------------------------------------
    # Compare calculated THD against measured Recording THD where present.
    # ------------------------------------------------------------------
    measured_specs = [("voltage", "THDv", "voltage_thd"), ("current", "THDi", "current_thd")]
    for family, source_name, normalized_name in measured_specs:
        for phase in ("L1", "L2", "L3"):
            measured = _measurement_value(dataset, normalized_name, phase=phase)
            if measured is None:
                # Current normalized dataset may use a different parameter name.
                measured = _measurement_value(dataset, "thd_v" if family == "voltage" else "thd_i", phase=phase)
            calc = next((x for x in result.thd if x.family == family and x.representation == "percent" and x.phase == phase), None)
            if measured is None or calc is None:
                continue
            # Reconstruct calculated series from percent harmonic records.
            parameter = "voltage_harmonic_percent" if family == "voltage" else "current_harmonic_percent"
            records = [d for d in records_by_family.get(parameter, []) if d.phase == phase]
            order_map = {}
            for d in records:
                try:
                    order = int(str(d.measurement)[1:])
                except Exception:
                    continue
                if order >= 2 and (highest_order is None or order <= highest_order):
                    order_map[order] = d
            if not order_map:
                continue
            frame = pd.concat([pd.to_numeric(_get_series_from_descriptor(dataset, order_map[o]), errors="coerce") for o in sorted(order_map)], axis=1)
            calculated = np.sqrt(np.square(frame).sum(axis=1, min_count=1))
            paired = pd.concat([calculated.rename("calculated"), pd.to_numeric(measured, errors="coerce").rename("measured")], axis=1).dropna()
            if paired.empty:
                continue
            diff = paired["calculated"] - paired["measured"]
            result.measured_thd_comparison.append({
                "family": family,
                "phase": phase,
                "measured_parameter": source_name,
                "pair_count": int(len(paired)),
                "mean_absolute_difference": float(diff.abs().mean()),
                "max_absolute_difference": float(diff.abs().max()),
                "mean_signed_difference": float(diff.mean()),
                "note": "Comparison of measured THD with THD calculated from supplied individual harmonic percentage values; not a compliance assessment.",
            })

    result.data_quality = {
        "harmonic_family_count": len(result.available_families),
        "individual_series_count": len(result.series),
        "calculated_thd_series_count": len(result.thd),
        "dominant_harmonic_records": len(result.dominant_harmonics),
        "phase_comparison_records": len(result.phase_comparisons),
        "load_correlation_records": len(result.load_correlations),
        "measured_thd_comparison_records": len(result.measured_thd_comparison),
        "highest_order_detected": max((s.harmonic_order for s in result.series), default=None),
    }

    # Internal self-test: every reported series must correspond to a dataset descriptor.
    errors = []
    descriptor_keys = set()
    for p in families:
        for d in _descriptor_records(dataset, p):
            try:
                order = int(str(d.measurement)[1:])
            except Exception:
                continue
            descriptor_keys.add((p, d.phase, d.connection, order))
    for s in result.series:
        p = {
            ("voltage", "percent"): "voltage_harmonic_percent",
            ("voltage", "rms"): "voltage_harmonic_rms",
            ("current", "percent"): "current_harmonic_percent",
            ("current", "rms"): "current_harmonic_rms",
            ("apparent_power", "percent"): "apparent_power_harmonic",
        }[(s.family, s.representation)]
        if (p, s.phase, s.connection, s.harmonic_order) not in descriptor_keys:
            errors.append(f"Series has no source descriptor: {s.family}/{s.representation}/{s.phase}/H{s.harmonic_order}")
    result.self_test = {"status": "PASS" if not errors else "FAIL", "errors": errors}

    if output_path is not None:
        result.save(output_path)

    return result


if __name__ == "__main__":
    raise SystemExit("Use run_harmonic_analysis(dataset, output_path=...) from the project pipeline.")
