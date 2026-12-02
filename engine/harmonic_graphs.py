
"""Harmonic spectrum graph generation.

Manufacturer-independent graph module for the Automated Electrical Audit
Report Generator.

The module consumes the normalized dataset interface and does not depend on
analyser-specific worksheet names or source column names.

Graphs:
    Individual voltage harmonic spectrum, L1/L2/L3 grouped bar chart.
    Individual current harmonic spectrum, L1/L2/L3 grouped bar chart.

Only validated/available individual harmonic series are plotted.
No compliance limits or engineering conclusions are introduced.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Optional
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MODULE_VERSION = "1.1.0"


@dataclass
class HarmonicGraphSeries:
    phase: str
    harmonic_order: int
    parameter_id: str
    normalized_parameter: str
    unit: Optional[str]
    source_sheet: str
    source_column: str
    valid_sample_count: int
    missing_sample_count: int
    average_value: Optional[float]


@dataclass
class HarmonicGraphRecord:
    graph_id: str
    title: str
    graph_type: str
    y_axis_label: str
    file_name: str
    harmonic_orders: list[int]
    phases: list[str]
    series: list[HarmonicGraphSeries]
    timestamp_start: Optional[str]
    timestamp_end: Optional[str]
    status: str
    notes: list[str]


@dataclass
class HarmonicGraphGenerationResult:
    module: str
    module_version: str
    source_file: str
    output_directory: str
    graph_count: int
    generated_graphs: list[HarmonicGraphRecord]
    skipped_graphs: list[dict[str, Any]]
    warnings: list[str]
    errors: list[str]
    overall_status: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _harmonic_order(descriptor: Any) -> Optional[int]:
    """Extract harmonic order from normalized measurement metadata."""
    measurement = getattr(descriptor, "measurement", None)
    if measurement is None:
        return None

    match = re.fullmatch(r"H(\d+)", str(measurement).strip(), re.IGNORECASE)
    if not match:
        return None

    return int(match.group(1))


def _safe_float(value: Any) -> Optional[float]:
    try:
        if pd.isna(value):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _collect_voltage_harmonics(
    dataset: Any,
    phases: tuple[str, ...] = ("L1", "L2", "L3"),
    minimum_order: int = 2,
    maximum_order: Optional[int] = None,
) -> tuple[list[HarmonicGraphSeries], dict[str, dict[int, tuple[Any, pd.Series]]]]:
    """Collect individual voltage harmonic series from normalized data.

    Preferred normalized parameter names:
        voltage_harmonic
        voltage_harmonic_rms

    The graph intentionally prefers percentage harmonic data for a spectrum
    because the resulting phase comparison is dimensionless and directly
    represents harmonic magnitude relative to the fundamental in the source
    dataset.
    """
    collected: list[HarmonicGraphSeries] = []
    series_lookup: dict[str, dict[int, tuple[Any, pd.Series]]] = {
        phase: {} for phase in phases
    }

    descriptors = dataset.find_parameters()

    for descriptor in descriptors:
        normalized = str(
            getattr(descriptor, "normalized_parameter", "")
        ).strip().lower()

        # Spectrum graph uses harmonic percentage data. RMS harmonic data is
        # intentionally not mixed into the same graph.
        if normalized not in {
            "voltage_harmonic_percent",
            "voltage_harmonic",
        }:
            continue

        phase = getattr(descriptor, "phase", None)
        if phase not in phases:
            continue

        order = _harmonic_order(descriptor)
        if order is None or order < minimum_order:
            continue
        if maximum_order is not None and order > maximum_order:
            continue

        parameter_id = getattr(descriptor, "parameter_id", None)
        if not parameter_id:
            continue

        values = dataset.values.get(parameter_id)
        if values is None:
            continue

        numeric = pd.to_numeric(values, errors="coerce")
        valid = numeric.dropna()

        if valid.empty:
            continue

        average = _safe_float(valid.mean())

        item = HarmonicGraphSeries(
            phase=str(phase),
            harmonic_order=int(order),
            parameter_id=str(parameter_id),
            normalized_parameter=str(
                getattr(descriptor, "normalized_parameter", "")
            ),
            unit=getattr(descriptor, "unit", None),
            source_sheet=str(
                getattr(descriptor, "source_sheet", "")
            ),
            source_column=str(
                getattr(descriptor, "source_column", "")
            ),
            valid_sample_count=int(valid.count()),
            missing_sample_count=int(numeric.isna().sum()),
            average_value=average,
        )

        collected.append(item)
        series_lookup[phase][int(order)] = (descriptor, numeric)

    return collected, series_lookup


def _collect_current_harmonics(
    dataset: Any,
    phases: tuple[str, ...] = ("L1", "L2", "L3"),
    minimum_order: int = 2,
    maximum_order: Optional[int] = None,
) -> tuple[list[HarmonicGraphSeries], dict[str, dict[int, tuple[Any, pd.Series]]]]:
    """Collect individual current harmonic percentage series.

    Preferred normalized parameter:
        current_harmonic

    RMS harmonic data is deliberately not mixed into this percentage
    spectrum. Only validated normalized current-harmonic series are used.
    """
    collected: list[HarmonicGraphSeries] = []
    series_lookup: dict[str, dict[int, tuple[Any, pd.Series]]] = {
        phase: {} for phase in phases
    }

    descriptors = dataset.find_parameters()

    for descriptor in descriptors:
        normalized = str(
            getattr(descriptor, "normalized_parameter", "")
        ).strip().lower()

        if normalized not in {
            "current_harmonic_percent",
            "current_harmonic",
        }:
            continue

        phase = getattr(descriptor, "phase", None)
        if phase not in phases:
            continue

        order = _harmonic_order(descriptor)
        if order is None or order < minimum_order:
            continue
        if maximum_order is not None and order > maximum_order:
            continue

        parameter_id = getattr(descriptor, "parameter_id", None)
        if not parameter_id:
            continue

        values = dataset.values.get(parameter_id)
        if values is None:
            continue

        numeric = pd.to_numeric(values, errors="coerce")
        valid = numeric.dropna()

        if valid.empty:
            continue

        item = HarmonicGraphSeries(
            phase=str(phase),
            harmonic_order=int(order),
            parameter_id=str(parameter_id),
            normalized_parameter=str(
                getattr(descriptor, "normalized_parameter", "")
            ),
            unit=getattr(descriptor, "unit", None),
            source_sheet=str(
                getattr(descriptor, "source_sheet", "")
            ),
            source_column=str(
                getattr(descriptor, "source_column", "")
            ),
            valid_sample_count=int(valid.count()),
            missing_sample_count=int(numeric.isna().sum()),
            average_value=_safe_float(valid.mean()),
        )

        collected.append(item)
        series_lookup[phase][int(order)] = (descriptor, numeric)

    return collected, series_lookup


def generate_individual_current_harmonic_spectrum(
    dataset: Any,
    output_directory: str | Path,
    *,
    minimum_order: int = 2,
    maximum_order: Optional[int] = 50,
    phases: tuple[str, ...] = ("L1", "L2", "L3"),
    dpi: int = 200,
) -> HarmonicGraphGenerationResult:
    """Generate the grouped L1/L2/L3 individual current harmonic spectrum.

    The graph uses individual current harmonic percentage data. A phase/order
    is plotted only when that validated normalized series exists.
    """
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    warnings: list[str] = []
    errors: list[str] = []

    source_file = str(getattr(dataset, "source_file", ""))

    series, lookup = _collect_current_harmonics(
        dataset,
        phases=phases,
        minimum_order=minimum_order,
        maximum_order=maximum_order,
    )

    available_orders = sorted(
        {item.harmonic_order for item in series}
    )

    available_phases = [
        phase
        for phase in phases
        if any(item.phase == phase for item in series)
    ]

    graph_id = "current_individual_harmonic_spectrum"
    if len(available_phases) < 2:
        return HarmonicGraphGenerationResult(
            module="harmonic_graphs",
            module_version=MODULE_VERSION,
            source_file=source_file,
            output_directory=str(output_directory),
            graph_count=0,
            generated_graphs=[],
            skipped_graphs=[{
                "graph_id": graph_id,
                "reason": (
                    "At least two phase-specific individual current "
                    "harmonic series are required."
                ),
            }],
            warnings=warnings,
            errors=errors,
            overall_status="SKIPPED",
        )

    if not available_orders:
        return HarmonicGraphGenerationResult(
            module="harmonic_graphs",
            module_version=MODULE_VERSION,
            source_file=source_file,
            output_directory=str(output_directory),
            graph_count=0,
            generated_graphs=[],
            skipped_graphs=[{
                "graph_id": graph_id,
                "reason": "No individual current harmonic data is available.",
            }],
            warnings=warnings,
            errors=errors,
            overall_status="SKIPPED",
        )

    file_name = "current_individual_harmonic_spectrum_L1_L2_L3.png"
    output_path = output_directory / file_name

    x = np.arange(len(available_orders))
    width = 0.78 / max(len(available_phases), 1)

    fig, ax = plt.subplots(figsize=(16, 7))

    for index, phase in enumerate(available_phases):
        values = []

        for order in available_orders:
            entry = lookup[phase].get(order)
            if entry is None:
                values.append(np.nan)
                continue

            _, numeric = entry
            valid = numeric.dropna()
            values.append(
                float(valid.mean())
                if not valid.empty
                else np.nan
            )

        offset = (
            index - (len(available_phases) - 1) / 2
        ) * width

        ax.bar(
            x + offset,
            values,
            width,
            label=phase,
        )

    ax.set_title(
        "Individual Current Harmonic Spectrum — L1, L2 and L3"
    )
    ax.set_xlabel("Harmonic Order")
    ax.set_ylabel("Average Harmonic Magnitude (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(
        [str(order) for order in available_orders],
        rotation=45,
        ha="right",
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(title="Phase")
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    timestamps = []
    for phase in available_phases:
        for order in available_orders:
            entry = lookup[phase].get(order)
            if entry is None:
                continue
            _, numeric = entry
            if isinstance(numeric.index, pd.DatetimeIndex):
                timestamps.extend(
                    numeric.index[numeric.notna()].tolist()
                )

    timestamp_start = min(timestamps).isoformat() if timestamps else None
    timestamp_end = max(timestamps).isoformat() if timestamps else None

    record = HarmonicGraphRecord(
        graph_id=graph_id,
        title="Individual Current Harmonic Spectrum — L1, L2 and L3",
        graph_type="grouped_bar",
        y_axis_label="Average Harmonic Magnitude (%)",
        file_name=file_name,
        harmonic_orders=available_orders,
        phases=available_phases,
        series=series,
        timestamp_start=timestamp_start,
        timestamp_end=timestamp_end,
        status="GENERATED",
        notes=[
            "Uses validated normalized individual current harmonic data.",
            "Harmonic orders below H2 are excluded from the distortion spectrum.",
            "Bars represent the arithmetic mean of each available harmonic time series.",
            "Missing phase/order combinations are not fabricated.",
            "No external compliance limit is shown.",
        ],
    )

    return HarmonicGraphGenerationResult(
        module="harmonic_graphs",
        module_version=MODULE_VERSION,
        source_file=source_file,
        output_directory=str(output_directory),
        graph_count=1,
        generated_graphs=[record],
        skipped_graphs=[],
        warnings=warnings,
        errors=errors,
        overall_status="PASS",
    )


def generate_individual_voltage_harmonic_spectrum(
    dataset: Any,
    output_directory: str | Path,
    *,
    minimum_order: int = 2,
    maximum_order: Optional[int] = 50,
    phases: tuple[str, ...] = ("L1", "L2", "L3"),
    dpi: int = 200,
) -> HarmonicGraphGenerationResult:
    """Generate the grouped L1/L2/L3 individual voltage harmonic spectrum.

    The graph contains one grouped bar per available harmonic order and phase.
    A phase is plotted only when that phase/order exists in the normalized
    dataset.

    The current implementation requires at least two phases and at least one
    harmonic order. Missing phase/order combinations are not fabricated.
    """
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    warnings: list[str] = []
    errors: list[str] = []

    source_file = str(getattr(dataset, "source_file", ""))

    series, lookup = _collect_voltage_harmonics(
        dataset,
        phases=phases,
        minimum_order=minimum_order,
        maximum_order=maximum_order,
    )

    available_orders = sorted(
        {
            item.harmonic_order
            for item in series
        }
    )

    available_phases = [
        phase
        for phase in phases
        if any(item.phase == phase for item in series)
    ]

    if len(available_phases) < 2:
        return HarmonicGraphGenerationResult(
            module="harmonic_graphs",
            module_version=MODULE_VERSION,
            source_file=source_file,
            output_directory=str(output_directory),
            graph_count=0,
            generated_graphs=[],
            skipped_graphs=[{
                "graph_id": "voltage_individual_harmonic_spectrum",
                "reason": (
                    "At least two phase-specific individual voltage "
                    "harmonic series are required."
                ),
            }],
            warnings=warnings,
            errors=errors,
            overall_status="SKIPPED",
        )

    if not available_orders:
        return HarmonicGraphGenerationResult(
            module="harmonic_graphs",
            module_version=MODULE_VERSION,
            source_file=source_file,
            output_directory=str(output_directory),
            graph_count=0,
            generated_graphs=[],
            skipped_graphs=[{
                "graph_id": "voltage_individual_harmonic_spectrum",
                "reason": "No individual voltage harmonic data is available.",
            }],
            warnings=warnings,
            errors=errors,
            overall_status="SKIPPED",
        )

    graph_id = "voltage_individual_harmonic_spectrum"
    file_name = "voltage_individual_harmonic_spectrum_L1_L2_L3.png"
    output_path = output_directory / file_name

    x = np.arange(len(available_orders))
    width = 0.78 / max(len(available_phases), 1)

    fig, ax = plt.subplots(figsize=(16, 7))

    for index, phase in enumerate(available_phases):
        values = []

        for order in available_orders:
            entry = lookup[phase].get(order)
            if entry is None:
                values.append(np.nan)
            else:
                _, numeric = entry
                valid = numeric.dropna()
                values.append(
                    float(valid.mean())
                    if not valid.empty
                    else np.nan
                )

        offset = (
            index - (len(available_phases) - 1) / 2
        ) * width

        ax.bar(
            x + offset,
            values,
            width,
            label=phase,
        )

    ax.set_title(
        "Individual Voltage Harmonic Spectrum — L1, L2 and L3"
    )
    ax.set_xlabel("Harmonic Order")
    ax.set_ylabel("Average Harmonic Magnitude (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(
        [str(order) for order in available_orders],
        rotation=45,
        ha="right",
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(title="Phase")
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    timestamps = []
    for phase in available_phases:
        for order in available_orders:
            entry = lookup[phase].get(order)
            if entry is None:
                continue
            _, numeric = entry
            if isinstance(numeric.index, pd.DatetimeIndex):
                timestamps.extend(
                    numeric.index[numeric.notna()].tolist()
                )

    timestamp_start = (
        min(timestamps).isoformat()
        if timestamps
        else None
    )
    timestamp_end = (
        max(timestamps).isoformat()
        if timestamps
        else None
    )

    record = HarmonicGraphRecord(
        graph_id=graph_id,
        title="Individual Voltage Harmonic Spectrum — L1, L2 and L3",
        graph_type="grouped_bar",
        y_axis_label="Average Harmonic Magnitude (%)",
        file_name=file_name,
        harmonic_orders=available_orders,
        phases=available_phases,
        series=series,
        timestamp_start=timestamp_start,
        timestamp_end=timestamp_end,
        status="GENERATED",
        notes=[
            "Uses validated normalized individual voltage harmonic data.",
            "Harmonic orders below H2 are excluded from the distortion spectrum.",
            "Bars represent the arithmetic mean of each available harmonic time series.",
            "Missing phase/order combinations are not fabricated.",
            "No external compliance limit is shown.",
        ],
    )

    return HarmonicGraphGenerationResult(
        module="harmonic_graphs",
        module_version=MODULE_VERSION,
        source_file=source_file,
        output_directory=str(output_directory),
        graph_count=1,
        generated_graphs=[record],
        skipped_graphs=[],
        warnings=warnings,
        errors=errors,
        overall_status="PASS",
    )


def generate_thd_phase_comparison_graph(
    dataset: Any,
    output_directory: str | Path,
    *,
    parameter: str,
    graph_id: str,
    title: str,
    file_name: str,
    phases: tuple[str, ...] = ("L1", "L2", "L3"),
    dpi: int = 200,
) -> dict[str, Any]:
    """Generate a phase comparison bar chart from validated THD series.

    The graph uses the arithmetic mean of each available phase-specific THD
    time series. It does not introduce an external limit or fabricate missing
    phases.
    """
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    descriptors = dataset.find_parameters(parameter=parameter)
    selected: list[tuple[str, Any, pd.Series]] = []

    for descriptor in descriptors:
        phase = getattr(descriptor, "phase", None)
        if phase not in phases:
            continue

        parameter_id = getattr(descriptor, "parameter_id", None)
        if not parameter_id:
            continue

        values = dataset.values.get(parameter_id)
        if values is None:
            continue

        numeric = pd.to_numeric(values, errors="coerce")
        valid = numeric.dropna()
        if valid.empty:
            continue

        selected.append((str(phase), descriptor, numeric))

    phase_data: dict[str, tuple[Any, pd.Series]] = {}
    for phase, descriptor, numeric in selected:
        phase_data[phase] = (descriptor, numeric)

    available_phases = [
        phase for phase in phases
        if phase in phase_data
    ]

    if len(available_phases) < 2:
        return {
            "graph_id": graph_id,
            "title": title,
            "graph_type": "bar",
            "y_axis_label": "THD (%)",
            "file_name": file_name,
            "status": "SKIPPED",
            "notes": [
                "At least two validated phase-specific THD series are required.",
            ],
        }

    values = [
        float(phase_data[phase][1].dropna().mean())
        for phase in available_phases
    ]

    output_path = output_directory / file_name
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(available_phases, values)
    ax.set_title(title)
    ax.set_xlabel("Phase")
    ax.set_ylabel("THD (%)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    source_references = []
    for phase in available_phases:
        descriptor, numeric = phase_data[phase]
        source_references.append({
            "phase": phase,
            "parameter_id": str(getattr(descriptor, "parameter_id", "")),
            "normalized_parameter": str(
                getattr(descriptor, "normalized_parameter", "")
            ),
            "source_sheet": str(getattr(descriptor, "source_sheet", "")),
            "source_column": str(getattr(descriptor, "source_column", "")),
            "unit": getattr(descriptor, "unit", None),
            "valid_sample_count": int(numeric.notna().sum()),
        })

    return {
        "graph_id": graph_id,
        "title": title,
        "graph_type": "bar",
        "y_axis_label": "THD (%)",
        "file_name": file_name,
        "status": "GENERATED",
        "phases": available_phases,
        "source_references": source_references,
        "notes": [
            "Bars represent the arithmetic mean of each available validated phase-specific THD time series.",
            "Missing phase data is not fabricated.",
            "No external compliance limit is shown.",
        ],
    }


__all__ = [
    "MODULE_VERSION",
    "HarmonicGraphSeries",
    "HarmonicGraphRecord",
    "HarmonicGraphGenerationResult",
    "generate_individual_voltage_harmonic_spectrum",
    "generate_individual_current_harmonic_spectrum",
    "generate_thd_phase_comparison_graph",
]
