from __future__ import annotations

"""
M1 GRAPH ENGINE
===============

Generates engineering graphs only from validated, normalized data.

Design principles
-----------------
- No analyser-specific source column names are used.
- No missing series are fabricated.
- Source provenance is retained in the graph manifest.
- The normalized dataset is the only measurement interface.
- Graphs are deterministic for the same validated input.
- Graph generation does not introduce engineering limits or conclusions.

Expected normalized dataset interface
-------------------------------------
The engine expects an object exposing:

    parameters: dict[str, descriptor]
    values: dict[str, pandas.Series]

and preferably:

    get_series(parameter, phase=None, connection=None,
               measurement=None, statistic=None, unit=None)

    find_parameters(parameter=None, phase=None, connection=None,
                    measurement=None, statistic=None)

Descriptors should contain:
    parameter_id
    source_sheet
    source_column
    normalized_parameter
    phase
    connection
    measurement
    statistic
    unit
    status
    confidence
    data_quality_status
"""

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Optional
import json
import math

import matplotlib.pyplot as plt
import pandas as pd


MODULE_NAME = "graph_engine"
MODULE_VERSION = "1.2.0"


@dataclass
class GraphSeries:
    parameter_id: str
    normalized_parameter: str
    label: str
    phase: Optional[str]
    connection: Optional[str]
    measurement: Optional[str]
    unit: Optional[str]
    plotted_unit: Optional[str]
    source_sheet: str
    source_column: str
    valid_sample_count: int
    missing_sample_count: int


@dataclass
class GraphRecord:
    graph_id: str
    title: str
    y_axis_label: str
    graph_type: str
    file_name: str
    series: list[GraphSeries]
    timestamp_start: Optional[str]
    timestamp_end: Optional[str]
    sample_count: int
    status: str
    notes: list[str]
    timestamp_alignment: dict[str, Any]


@dataclass
class GraphGenerationResult:
    module: str
    module_version: str
    source_file: str
    output_directory: str
    graph_count: int
    generated_graphs: list[GraphRecord]
    skipped_graphs: list[dict[str, Any]]
    warnings: list[str]
    errors: list[str]
    overall_status: str


def _safe_name(text: str) -> str:
    value = "".join(
        ch if ch.isalnum() or ch in "_-" else "_"
        for ch in str(text)
    )
    while "__" in value:
        value = value.replace("__", "_")
    return value.strip("_") or "graph"


def _as_series(value: Any) -> Optional[pd.Series]:
    if value is None:
        return None
    if isinstance(value, pd.Series):
        return value.copy()
    try:
        return pd.Series(value)
    except Exception:
        return None


def _descriptor_matches(
    dataset: Any,
    parameter: str,
    phase: Optional[str] = None,
    connection: Optional[str] = None,
    measurement: Optional[str] = None,
    statistic: Optional[str] = None,
) -> list[Any]:
    if not hasattr(dataset, "find_parameters"):
        return []

    try:
        return dataset.find_parameters(
            parameter=parameter,
            phase=phase,
            connection=connection,
            measurement=measurement,
            statistic=statistic,
        )
    except Exception:
        return []


def _get_series(
    dataset: Any,
    descriptor: Any,
) -> Optional[pd.Series]:
    parameter = getattr(descriptor, "normalized_parameter", None)
    phase = getattr(descriptor, "phase", None)
    connection = getattr(descriptor, "connection", None)
    measurement = getattr(descriptor, "measurement", None)
    statistic = getattr(descriptor, "statistic", None)
    unit = getattr(descriptor, "unit", None)

    # Resolve by the descriptor's unique parameter_id first. Calling
    # get_series() with only electrical attributes can be ambiguous when
    # several source sheets contain the same phase/parameter.
    values = getattr(dataset, "values", {})
    parameter_id = getattr(descriptor, "parameter_id", None)
    if parameter_id in values:
        return _as_series(values[parameter_id])

    if hasattr(dataset, "get_series"):
        try:
            return _as_series(dataset.get_series(
                parameter=parameter, phase=phase, connection=connection,
                measurement=measurement, statistic=statistic, unit=unit,
            ))
        except Exception:
            return None
    return None


def _label(descriptor: Any) -> str:
    phase = getattr(descriptor, "phase", None)
    connection = getattr(descriptor, "connection", None)

    if phase == "neutral":
        return "Neutral"

    if phase:
        return str(phase)

    if connection == "phase-phase":
        source = str(getattr(descriptor, "source_column", ""))
        return source

    return "Total"


def _power_unit_conversion(parameter: str, source_unit: Optional[str]) -> tuple[float, Optional[str]]:
    unit = (source_unit or "").strip().lower().replace(" ", "")
    mapping = {
        "active_power": {"w": (0.001, "kW"), "kw": (1.0, "kW")},
        "reactive_power": {"var": (0.001, "kVAR"), "kvar": (1.0, "kVAR")},
        "apparent_power": {"va": (0.001, "kVA"), "kva": (1.0, "kVA")},
    }
    if parameter not in mapping:
        return 1.0, source_unit
    return mapping[parameter].get(unit, (float("nan"), None))


def _series_record(
    descriptor: Any,
    series: pd.Series,
    plotted_unit: Optional[str] = None,
) -> GraphSeries:
    numeric = pd.to_numeric(series, errors="coerce")

    return GraphSeries(
        parameter_id=str(getattr(descriptor, "parameter_id", "")),
        normalized_parameter=str(
            getattr(descriptor, "normalized_parameter", "")
        ),
        label=_label(descriptor),
        phase=getattr(descriptor, "phase", None),
        connection=getattr(descriptor, "connection", None),
        measurement=getattr(descriptor, "measurement", None),
        unit=getattr(descriptor, "unit", None),
        plotted_unit=(plotted_unit if plotted_unit is not None else getattr(descriptor, "unit", None)),
        source_sheet=str(getattr(descriptor, "source_sheet", "")),
        source_column=str(getattr(descriptor, "source_column", "")),
        valid_sample_count=int(numeric.notna().sum()),
        missing_sample_count=int(numeric.isna().sum()),
    )


def _plot_series(
    series_list: list[tuple[GraphSeries, pd.Series]],
    title: str,
    y_axis_label: str,
    output_path: Path,
    parameter: str,
    power_factor_axis: bool = False,
) -> tuple[Optional[str], Optional[str], int]:
    if not series_list:
        return None, "No valid series supplied.", 0

    plt.figure(figsize=(12, 5.5))

    all_timestamps = []

    for record, series in series_list:
        values = pd.to_numeric(series, errors="coerce")
        factor, _ = _power_unit_conversion(parameter, record.unit)
        if math.isnan(factor):
            plt.close()
            return None, f"Unsupported or missing source unit {record.unit!r} for {parameter}.", 0
        values = values * factor
        values = values.dropna()

        if values.empty:
            continue

        index = pd.to_datetime(values.index, errors="coerce")
        valid_index = ~index.isna()

        if valid_index.any():
            x = index[valid_index]
            y = values.loc[values.index[valid_index]]
            all_timestamps.extend(list(x))
        else:
            x = values.index
            y = values

        plt.plot(x, y, linewidth=1.0, label=record.label)

    if not all_timestamps:
        plt.close()
        return None, "Series contained no plottable timestamps.", 0

    plt.title(title)
    plt.xlabel("Time")
    plt.ylabel(y_axis_label)
    if power_factor_axis:
        plt.ylim(0, 1)
    plt.grid(True, alpha=0.25)
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()

    return str(output_path), None, len(all_timestamps)


def _build_group(
    dataset: Any,
    parameter: str,
    *,
    phases: Optional[list[str]] = None,
    connection: Optional[str] = None,
    measurement: Optional[str] = None,
    include_total: bool = False,
) -> list[tuple[GraphSeries, pd.Series]]:
    descriptors = _descriptor_matches(
        dataset,
        parameter,
        connection=connection,
        measurement=measurement,
    )

    selected: list[tuple[GraphSeries, pd.Series]] = []

    phase_order = []
    if phases:
        phase_order.extend(phases)
    if include_total:
        phase_order.append("total")

    def sort_key(item: tuple[Any, pd.Series]) -> tuple[int, str]:
        descriptor = item[0]
        phase = getattr(descriptor, "phase", None)
        if phase in phase_order:
            return (phase_order.index(phase), "")
        return (999, str(getattr(descriptor, "source_column", "")))

    candidates: list[tuple[Any, pd.Series]] = []

    for descriptor in descriptors:
        phase = getattr(descriptor, "phase", None)

        if phases is not None and phase not in phases:
            if not (include_total and phase == "total"):
                continue

        series = _get_series(dataset, descriptor)
        if series is None:
            continue

        numeric = pd.to_numeric(series, errors="coerce")
        if numeric.notna().sum() == 0:
            continue

        candidates.append((descriptor, series))

    candidates.sort(key=sort_key)

    for descriptor, series in candidates:
        selected.append((_series_record(descriptor, series, _power_unit_conversion(parameter, getattr(descriptor, "unit", None))[1]), series))

    return selected


def _generate_one(
    graph_id: str,
    dataset: Any,
    output_dir: Path,
    *,
    parameter: str,
    title: str,
    y_axis_label: str,
    file_name: str,
    phases: Optional[list[str]] = None,
    connection: Optional[str] = None,
    measurement: Optional[str] = None,
    include_total: bool = False,
    notes: Optional[list[str]] = None,
    power_factor_axis: bool = False,
) -> tuple[Optional[GraphRecord], Optional[dict[str, Any]]]:

    series_list = _build_group(
        dataset,
        parameter,
        phases=phases,
        connection=connection,
        measurement=measurement,
        include_total=include_total,
    )

    if not series_list:
        return None, {
            "graph_id": graph_id,
            "reason": f"No validated data available for {parameter}.",
        }

    output_path = output_dir / file_name

    _, error, _ = _plot_series(
        series_list,
        title,
        y_axis_label,
        output_path,
        parameter,
        power_factor_axis=power_factor_axis,
    )

    if error:
        return None, {
            "graph_id": graph_id,
            "reason": error,
        }

    records = [item[0] for item in series_list]

    # Validate timestamp coverage before combining series on one chart.
    # Different timestamp sets are retained as-is (no interpolation or
    # fabricated samples); the manifest explicitly records their alignment.
    timestamp_sets = []
    timestamps = []
    for _, series in series_list:
        parsed = pd.DatetimeIndex(pd.to_datetime(series.index, errors="coerce"))
        parsed = parsed[~parsed.isna()]
        timestamp_sets.append(set(parsed))
        timestamps.extend(parsed.tolist())

    union = set().union(*timestamp_sets) if timestamp_sets else set()
    intersection = set.intersection(*timestamp_sets) if timestamp_sets else set()
    alignment = {
        "series_count": len(timestamp_sets),
        "union_timestamp_count": len(union),
        "common_timestamp_count": len(intersection),
        "fully_aligned": bool(timestamp_sets) and all(s == timestamp_sets[0] for s in timestamp_sets),
        "per_series_timestamp_counts": [len(s) for s in timestamp_sets],
        "note": "Series are plotted at their own validated timestamps; no resampling or interpolation is applied.",
    }

    start = min(timestamps).isoformat() if timestamps else None
    end = max(timestamps).isoformat() if timestamps else None

    graph = GraphRecord(
        graph_id=graph_id,
        title=title,
        y_axis_label=y_axis_label,
        graph_type="time_series",
        file_name=file_name,
        series=records,
        timestamp_start=start,
        timestamp_end=end,
        sample_count=sum(record.valid_sample_count for record, _ in series_list),
        status="generated",
        notes=(notes or []) + ([] if alignment["fully_aligned"] else ["Timestamp sets differ between plotted series; see timestamp_alignment in manifest."]),
        timestamp_alignment=alignment,
    )

    return graph, None


def run_graph_generation(
    dataset: Any,
    output_path: Path | str,
) -> GraphGenerationResult:
    output_dir = Path(output_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    graphs: list[GraphRecord] = []
    skipped: list[dict[str, Any]] = []
    warnings: list[str] = []
    errors: list[str] = []

    specifications = [
        dict(
            graph_id="voltage_phase_phase",
            parameter="voltage_rms",
            title="Phase-to-Phase Voltage RMS Trend",
            y_axis_label="Voltage RMS (V)",
            file_name="voltage_phase_phase.png",
            connection="phase-phase",
            measurement="rms",
            notes=["Only validated phase-to-phase voltage series are included."],
        ),
        dict(
            graph_id="voltage_phase_neutral",
            parameter="voltage_rms",
            title="Phase-to-Neutral Voltage RMS Trend",
            y_axis_label="Voltage RMS (V)",
            file_name="voltage_phase_neutral.png",
            connection="phase-neutral",
            measurement="rms",
            phases=["L1", "L2", "L3"],
            notes=["Only validated phase-to-neutral voltage series are included."],
        ),
        dict(
            graph_id="current",
            parameter="current_rms",
            title="Three-Phase Current RMS Trend",
            y_axis_label="Current RMS (A)",
            connection="current_channel",
            measurement="rms",
            phases=["L1", "L2", "L3"],
            notes=[
                "Only the three measured phase-current series (L1, L2, L3) are included; neutral current is intentionally excluded."
            ],
        ),
        dict(
            graph_id="frequency",
            parameter="frequency",
            title="Frequency Trend",
            y_axis_label="Frequency (Hz)",
            file_name="frequency.png",
            measurement="frequency",
            notes=["Generated only when validated frequency data exists."],
        ),
        dict(
            graph_id="active_power",
            parameter="active_power",
            title="Active Power Trend",
            y_axis_label="Active Power (kW)",
            file_name="active_power.png",
            phases=["L1", "L2", "L3"],
            include_total=True,
            notes=["Source power values are converted to kW by the graph engine where required."],
        ),
        dict(
            graph_id="reactive_power",
            parameter="reactive_power",
            title="Reactive Power Trend",
            y_axis_label="Reactive Power (kVAR)",
            file_name="reactive_power.png",
            phases=["L1", "L2", "L3"],
            include_total=True,
            notes=["Source reactive-power values are converted to kVAR by the graph engine where required."],
        ),
        dict(
            graph_id="apparent_power",
            parameter="apparent_power",
            title="Apparent Power Trend",
            y_axis_label="Apparent Power (kVA)",
            file_name="apparent_power.png",
            phases=["L1", "L2", "L3"],
            include_total=True,
            notes=["Source apparent-power values are converted to kVA by the graph engine where required."],
        ),
        dict(
            graph_id="power_factor",
            parameter="power_factor",
            title="Power Factor Trend",
            y_axis_label="Power Factor",
            file_name="power_factor.png",
            phases=["L1", "L2", "L3"],
            include_total=True,
            power_factor_axis=True,
            notes=["Measured power-factor series only; vertical axis fixed at 0 to 1."],
        ),
        dict(
            graph_id="displacement_power_factor",
            parameter="displacement_power_factor",
            title="Displacement Power Factor Trend",
            y_axis_label="Displacement Power Factor",
            file_name="displacement_power_factor.png",
            phases=["L1", "L2", "L3"],
            include_total=True,
            power_factor_axis=True,
            notes=["Measured displacement-power-factor series only; vertical axis fixed at 0 to 1."],
        ),
        dict(
            graph_id="tan_phi",
            parameter="tan_phi",
            title="Tan Phi Trend",
            y_axis_label="Tan Phi",
            file_name="tan_phi.png",
            phases=["L1", "L2", "L3"],
            include_total=True,
            notes=["Measured Tan Phi series only."],
        ),
        dict(
            graph_id="voltage_thd_phase_neutral",
            parameter="voltage_thd",
            title="Phase-to-Neutral Voltage THD Trend",
            y_axis_label="THD (%)",
            file_name="voltage_thd_phase_neutral.png",
            connection="phase-neutral",
            phases=["L1", "L2", "L3"],
            notes=["Only validated phase-to-neutral voltage THD series are included."],
        ),
        dict(
            graph_id="voltage_thd_phase_phase",
            parameter="voltage_thd",
            title="Phase-to-Phase Voltage THD Trend",
            y_axis_label="THD (%)",
            file_name="voltage_thd_phase_phase.png",
            connection="phase-phase",
            notes=["Only validated phase-to-phase voltage THD series are included."],
        ),
        dict(
            graph_id="current_thd",
            parameter="current_thd",
            title="Current THD Trend",
            y_axis_label="THD (%)",
            file_name="current_thd.png",
            phases=["L1", "L2", "L3"],
            notes=["Only validated phase current THD series are included."],
        ),
    ]

    for spec in specifications:
        file_name = spec.get(
            "file_name",
            f"{spec['graph_id']}.png",
        )

        graph, skipped_item = _generate_one(
            spec["graph_id"],
            dataset,
            output_dir,
            parameter=spec["parameter"],
            title=spec["title"],
            y_axis_label=spec["y_axis_label"],
            file_name=file_name,
            phases=spec.get("phases"),
            connection=spec.get("connection"),
            measurement=spec.get("measurement"),
            include_total=spec.get("include_total", False),
            notes=spec.get("notes"),
            power_factor_axis=spec.get("power_factor_axis", False),
        )

        if graph is not None:
            graphs.append(graph)
        elif skipped_item is not None:
            skipped.append(skipped_item)

    if not graphs:
        errors.append("No graphs could be generated from validated data.")

    result = GraphGenerationResult(
        module=MODULE_NAME,
        module_version=MODULE_VERSION,
        source_file=str(getattr(dataset, "source_file", "")),
        output_directory=str(output_dir),
        graph_count=len(graphs),
        generated_graphs=graphs,
        skipped_graphs=skipped,
        warnings=warnings,
        errors=errors,
        overall_status="PASS" if graphs and not errors else "FAIL",
    )

    manifest_path = output_dir / "graph_manifest.json"
    manifest_path.write_text(
        json.dumps(asdict(result), indent=2, default=str),
        encoding="utf-8",
    )

    return result


def save_graph_result(
    result: GraphGenerationResult,
    output_path: Path | str,
) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(asdict(result), indent=2, default=str),
        encoding="utf-8",
    )
