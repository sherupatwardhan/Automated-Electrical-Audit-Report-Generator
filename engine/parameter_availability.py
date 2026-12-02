from __future__ import annotations

"""
Parameter Availability

Purpose
-------
Build a data-driven availability matrix from the validated normalized dataset.

This module does not calculate electrical results and does not interpret
engineering behaviour. It reports only what the normalized dataset actually
contains.

Design rules
------------
- No analyser-specific worksheet names.
- No analyser-specific source column assumptions.
- Uses normalized parameter metadata as the interface to analysis.
- Preserves source traceability.
- Does not create missing phases or parameters.
"""

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Optional
import json
import re


@dataclass(frozen=True)
class AvailabilityItem:
    parameter_id: str
    normalized_parameter: str
    source_sheet: str
    source_column: str
    phase: Optional[str]
    connection: Optional[str]
    measurement: Optional[str]
    statistic: Optional[str]
    unit: Optional[str]
    status: str
    confidence: str
    data_quality_status: str
    valid_value_count: int
    missing_value_count: int
    first_timestamp: Optional[str]
    last_timestamp: Optional[str]
    harmonic_order: Optional[int] = None


@dataclass
class ParameterAvailability:
    source_file: str
    measurement_sheets: list[str]
    parameter_count: int
    measured_parameter_count: int
    categories: dict[str, list[AvailabilityItem]]
    summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_file": self.source_file,
            "measurement_sheets": self.measurement_sheets,
            "parameter_count": self.parameter_count,
            "measured_parameter_count": self.measured_parameter_count,
            "categories": {
                category: [
                    asdict(item)
                    for item in items
                ]
                for category, items in self.categories.items()
            },
            "summary": self.summary,
        }

    def save(self, output_path: Path | str) -> None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(
                self.to_dict(),
                handle,
                indent=2,
                ensure_ascii=False,
            )


class ParameterAvailabilityAnalyzer:
    """
    Inspects NormalizedDataset metadata and builds an availability matrix.

    The classification is based on the normalized parameter interface,
    measurement metadata, and source-column harmonic order. It does not
    depend on the original worksheet names.
    """

    CATEGORY_ORDER = (
        "voltage",
        "current",
        "frequency",
        "power",
        "reactive_power",
        "apparent_power",
        "power_factor",
        "displacement_power_factor",
        "tan_phi",
        "unbalance",
        "thd",
        "crest_factor",
        "pst",
        "harmonic_voltage",
        "harmonic_current",
        "harmonic_apparent_power",
        "harmonic_other",
        "energy",
        "other",
    )

    def __init__(self, dataset: Any) -> None:
        self.dataset = dataset

    def build(self) -> ParameterAvailability:
        categories: dict[str, list[AvailabilityItem]] = {
            category: []
            for category in self.CATEGORY_ORDER
        }

        for parameter_id, descriptor in self.dataset.parameters.items():
            category = self._classify(descriptor)
            item = self._to_item(
                parameter_id,
                descriptor,
            )
            categories[category].append(item)

        # Stable ordering makes output deterministic and testable.
        for items in categories.values():
            items.sort(
                key=lambda item: (
                    item.normalized_parameter or "",
                    item.phase or "",
                    item.measurement or "",
                    item.statistic or "",
                    item.source_sheet or "",
                    item.source_column or "",
                )
            )

        categories = {
            category: items
            for category, items in categories.items()
            if items
        }

        measurement_sheets = sorted(
            {
                descriptor.source_sheet
                for descriptor in self.dataset.parameters.values()
            }
        )

        measured_count = sum(
            1
            for descriptor in self.dataset.parameters.values()
            if descriptor.status == "measured"
        )

        summary = self._build_summary(categories)

        return ParameterAvailability(
            source_file=str(self.dataset.source_file),
            measurement_sheets=measurement_sheets,
            parameter_count=len(self.dataset.parameters),
            measured_parameter_count=measured_count,
            categories=categories,
            summary=summary,
        )

    @staticmethod
    def _to_item(
        parameter_id: str,
        descriptor: Any,
    ) -> AvailabilityItem:
        return AvailabilityItem(
            parameter_id=parameter_id,
            normalized_parameter=descriptor.normalized_parameter,
            source_sheet=descriptor.source_sheet,
            source_column=descriptor.source_column,
            phase=descriptor.phase,
            connection=descriptor.connection,
            measurement=descriptor.measurement,
            statistic=descriptor.statistic,
            unit=descriptor.unit,
            status=descriptor.status,
            confidence=descriptor.confidence,
            data_quality_status=descriptor.data_quality_status,
            valid_value_count=descriptor.valid_value_count,
            missing_value_count=descriptor.missing_value_count,
            first_timestamp=descriptor.first_timestamp,
            last_timestamp=descriptor.last_timestamp,
            harmonic_order=ParameterAvailabilityAnalyzer._harmonic_order(
                descriptor.source_column
            ),
        )

    @staticmethod
    def _harmonic_order(source_column: str) -> Optional[int]:
        match = re.search(
            r"\bH(\d+)\b",
            str(source_column),
            re.IGNORECASE,
        )
        return int(match.group(1)) if match else None

    @staticmethod
    def _classify(descriptor: Any) -> str:
        normalized = str(
            descriptor.normalized_parameter or ""
        ).strip().lower()

        source = str(
            descriptor.source_column or ""
        ).strip().lower()

        measurement = str(
            descriptor.measurement or ""
        ).strip().lower()

        # Harmonic source columns are the most specific classification.
        if re.search(r"\bh\d+\b", source):
            if normalized == "voltage_harmonic":
                return "harmonic_voltage"
            if normalized == "current_harmonic":
                return "harmonic_current"
            if normalized == "apparent_power_harmonic":
                return "harmonic_apparent_power"
            return "harmonic_other"

        if normalized == "voltage_rms":
            return "voltage"
        if normalized == "current_rms":
            return "current"
        if normalized == "frequency":
            return "frequency"
        if normalized == "active_power":
            return "power"
        if normalized == "reactive_power":
            return "reactive_power"
        if normalized == "apparent_power":
            return "apparent_power"
        if normalized == "power_factor":
            return "power_factor"
        if normalized == "displacement_power_factor":
            return "displacement_power_factor"
        if normalized == "tan_phi":
            return "tan_phi"
        if normalized in {
            "voltage_unbalance",
            "current_unbalance",
        }:
            return "unbalance"
        if normalized in {
            "voltage_thd",
            "current_thd",
        }:
            return "thd"
        if "crest_factor" in normalized or measurement == "crest_factor":
            return "crest_factor"
        if normalized in {
            "pst",
            "fhl",
            "fk",
        }:
            return normalized
        if normalized in {
            "active_energy",
            "reactive_energy",
            "apparent_energy",
            "energy",
        }:
            return "energy"

        return "other"

    @staticmethod
    def _build_summary(
        categories: dict[str, list[AvailabilityItem]],
    ) -> dict[str, Any]:
        summary: dict[str, Any] = {}

        for category, items in categories.items():
            if not items:
                continue

            phases = sorted(
                {
                    item.phase
                    for item in items
                    if item.phase is not None
                }
            )

            measurements = sorted(
                {
                    item.measurement
                    for item in items
                    if item.measurement is not None
                }
            )

            statistics = sorted(
                {
                    item.statistic
                    for item in items
                    if item.statistic is not None
                }
            )

            harmonic_orders = sorted(
                {
                    item.harmonic_order
                    for item in items
                    if item.harmonic_order is not None
                }
            )

            summary[category] = {
                "count": len(items),
                "phases": phases,
                "measurements": measurements,
                "statistics": statistics,
                "harmonic_orders": harmonic_orders,
                "units": sorted(
                    {
                        item.unit
                        for item in items
                        if item.unit is not None
                    }
                ),
                "source_sheets": sorted(
                    {
                        item.source_sheet
                        for item in items
                    }
                ),
            }

        return summary


def run_parameter_availability_self_test(
    availability: ParameterAvailability,
) -> dict[str, Any]:
    """
    Lightweight structural self-test.

    This verifies only the availability artifact itself. It does not assert
    analyser-specific counts or names.
    """
    errors: list[str] = []

    flattened = [
        item
        for items in availability.categories.values()
        for item in items
    ]

    if len(flattened) != availability.parameter_count:
        errors.append(
            "Category item count does not equal parameter_count."
        )

    ids = [
        item.parameter_id
        for item in flattened
    ]

    if len(ids) != len(set(ids)):
        errors.append(
            "Duplicate parameter IDs exist in availability matrix."
        )

    for item in flattened:
        if not item.source_sheet:
            errors.append(
                f"Missing source sheet for {item.parameter_id}."
            )
        if not item.source_column:
            errors.append(
                f"Missing source column for {item.parameter_id}."
            )
        if item.valid_value_count < 0:
            errors.append(
                f"Negative valid value count for {item.parameter_id}."
            )
        if item.missing_value_count < 0:
            errors.append(
                f"Negative missing value count for {item.parameter_id}."
            )

    return {
        "PASS": not errors,
        "errors": errors,
        "parameter_count": availability.parameter_count,
        "category_count": len(availability.categories),
    }


def print_parameter_availability(
    availability: ParameterAvailability,
) -> None:
    print()
    print("=" * 72)
    print("PARAMETER AVAILABILITY")
    print("=" * 72)

    print()
    print("Dataset")
    print(f"  Source file              : {availability.source_file}")
    print(
        f"  Measurement sheets      : "
        f"{len(availability.measurement_sheets)}"
    )
    print(
        f"  Normalized parameters   : "
        f"{availability.parameter_count}"
    )
    print(
        f"  Measured parameters     : "
        f"{availability.measured_parameter_count}"
    )

    for category, items in availability.categories.items():
        summary = availability.summary.get(category, {})

        print()
        print(category.upper())
        print(f"  Count                    : {len(items)}")

        phases = summary.get("phases", [])
        if phases:
            print(
                "  Phases                   : "
                + ", ".join(str(value) for value in phases)
            )

        measurements = summary.get("measurements", [])
        if measurements:
            print(
                "  Measurements             : "
                + ", ".join(str(value) for value in measurements)
            )

        statistics = summary.get("statistics", [])
        if statistics:
            print(
                "  Statistics               : "
                + ", ".join(str(value) for value in statistics)
            )

        harmonic_orders = summary.get("harmonic_orders", [])
        if harmonic_orders:
            print(
                "  Harmonic orders          : "
                + ", ".join(str(value) for value in harmonic_orders)
            )

        units = summary.get("units", [])
        if units:
            print(
                "  Units                    : "
                + ", ".join(str(value) for value in units)
            )


def run_parameter_availability(
    dataset: Any,
    output_path: Path | str,
) -> ParameterAvailability:
    analyzer = ParameterAvailabilityAnalyzer(dataset)
    availability = analyzer.build()

    self_test = run_parameter_availability_self_test(
        availability
    )

    if not self_test["PASS"]:
        raise ValueError(
            "parameter availability self-test failed:\n"
            + "\n".join(self_test["errors"])
        )

    availability.save(output_path)
    print_parameter_availability(availability)

    print()
    print(
        "parameter availability report written to:"
    )
    print(f"  {output_path}")

    print()
    print(
        "self-test           : PASS"
    )

    return availability
