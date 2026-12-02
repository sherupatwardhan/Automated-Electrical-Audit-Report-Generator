from __future__ import annotations

"""
Data Quality Audit

Purpose
-------
Audit normalized parameters that contain no valid numeric observations.

This module does NOT:
- modify normalized data
- modify statistical results
- delete parameters
- infer engineering conditions
- apply limits
- make recommendations

It only identifies and reports parameters for which the statistical
analysis contains zero valid samples.

The audit preserves full source traceability.
"""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
import json

import pandas as pd


# ============================================================
# DATA MODEL
# ============================================================

@dataclass(frozen=True)
class NoDataParameter:
    parameter_id: str

    source_file: str
    source_sheet: str
    source_column: str

    original_parameter: str
    normalized_parameter: str

    phase: str | None
    connection: str | None
    measurement: str | None
    statistic: str | None
    unit: str | None

    mapping_status: str
    mapping_confidence: str
    data_quality_status: str

    total_samples: int
    valid_samples: int
    missing_samples: int

    first_timestamp: str | None
    last_timestamp: str | None

    reason: str


@dataclass
class DataQualityAudit:
    source_file: str

    parameter_count: int
    parameters_with_valid_data: int
    parameters_without_valid_data: int

    no_data_parameters: list[NoDataParameter]

    summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_file": self.source_file,
            "parameter_count": self.parameter_count,
            "parameters_with_valid_data": (
                self.parameters_with_valid_data
            ),
            "parameters_without_valid_data": (
                self.parameters_without_valid_data
            ),
            "no_data_parameters": [
                asdict(item)
                for item in self.no_data_parameters
            ],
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
# AUDIT ENGINE
# ============================================================

class DataQualityAuditEngine:

    def __init__(self, dataset: Any) -> None:
        self.dataset = dataset

    def build(self) -> DataQualityAudit:

        no_data_parameters: list[NoDataParameter] = []

        parameters_with_valid_data = 0

        for parameter_id, descriptor in (
            self.dataset.parameters.items()
        ):

            series = self.dataset.values.get(
                parameter_id
            )

            if series is None:
                raise ValueError(
                    "Data-quality audit stopped because the "
                    f"value series is missing for parameter "
                    f"{parameter_id}."
                )

            numeric = pd.to_numeric(
                series,
                errors="coerce",
            )

            valid_samples = int(
                numeric.notna().sum()
            )

            total_samples = int(
                len(numeric)
            )

            missing_samples = (
                total_samples - valid_samples
            )

            if valid_samples > 0:
                parameters_with_valid_data += 1
                continue

            reason = self._determine_reason(
                descriptor=descriptor,
                series=numeric,
            )

            no_data_parameters.append(
                NoDataParameter(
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
                    mapping_status=str(
                        descriptor.status
                    ),
                    mapping_confidence=str(
                        descriptor.confidence
                    ),
                    data_quality_status=str(
                        descriptor.data_quality_status
                    ),
                    total_samples=total_samples,
                    valid_samples=valid_samples,
                    missing_samples=missing_samples,
                    first_timestamp=(
                        descriptor.first_timestamp
                    ),
                    last_timestamp=(
                        descriptor.last_timestamp
                    ),
                    reason=reason,
                )
            )

        no_data_parameters.sort(
            key=lambda item: item.parameter_id
        )

        summary = self._build_summary(
            no_data_parameters
        )

        return DataQualityAudit(
            source_file=str(
                self.dataset.source_file
            ),
            parameter_count=len(
                self.dataset.parameters
            ),
            parameters_with_valid_data=(
                parameters_with_valid_data
            ),
            parameters_without_valid_data=len(
                no_data_parameters
            ),
            no_data_parameters=no_data_parameters,
            summary=summary,
        )

    # --------------------------------------------------------
    # REASON
    # --------------------------------------------------------

    @staticmethod
    def _determine_reason(
        descriptor: Any,
        series: pd.Series,
    ) -> str:

        if len(series) == 0:
            return (
                "No timestamped observations are present "
                "in the normalized series."
            )

        if series.isna().all():
            return (
                "The normalized series contains observations "
                "but all values are non-numeric or missing "
                "after numeric conversion. Raw source-cell "
                "inspection is required to determine whether "
                "the cause is blank data, non-numeric content, "
                "or another source-data condition."
            )

        return (
            "No valid numeric observations remain after "
            "data-quality conversion."
        )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    @staticmethod
    def _build_summary(
        items: list[NoDataParameter],
    ) -> dict[str, Any]:

        by_sheet: dict[str, int] = {}
        by_normalized_parameter: dict[str, int] = {}

        for item in items:

            by_sheet[item.source_sheet] = (
                by_sheet.get(
                    item.source_sheet,
                    0,
                )
                + 1
            )

            by_normalized_parameter[
                item.normalized_parameter
            ] = (
                by_normalized_parameter.get(
                    item.normalized_parameter,
                    0,
                )
                + 1
            )

        return {
            "no_data_by_source_sheet": by_sheet,
            "no_data_by_normalized_parameter": (
                by_normalized_parameter
            ),
        }


# ============================================================
# SELF-TEST
# ============================================================

def run_data_quality_audit_self_test(
    audit: DataQualityAudit,
) -> dict[str, Any]:

    errors: list[str] = []

    if (
        audit.parameter_count
        != (
            audit.parameters_with_valid_data
            + audit.parameters_without_valid_data
        )
    ):
        errors.append(
            "Parameter count does not reconcile with "
            "valid-data and no-data parameter counts."
        )

    ids = [
        item.parameter_id
        for item in audit.no_data_parameters
    ]

    if len(ids) != len(set(ids)):
        errors.append(
            "Duplicate parameter IDs exist in "
            "no-data audit results."
        )

    for item in audit.no_data_parameters:

        if item.valid_samples != 0:
            errors.append(
                "No-data audit contains a parameter with "
                f"valid_samples != 0: {item.parameter_id}"
            )

        if (
            item.valid_samples
            + item.missing_samples
            != item.total_samples
        ):
            errors.append(
                "Sample reconciliation failed for "
                f"{item.parameter_id}."
            )

        if not item.source_sheet:
            errors.append(
                f"Missing source sheet for {item.parameter_id}"
            )

        if not item.source_column:
            errors.append(
                f"Missing source column for {item.parameter_id}"
            )

    return {
        "PASS": not errors,
        "errors": errors,
        "parameter_count": audit.parameter_count,
        "parameters_without_valid_data": (
            audit.parameters_without_valid_data
        ),
    }


# ============================================================
# PUBLIC RUNNER
# ============================================================

def run_data_quality_audit(
    dataset: Any,
    output_path: Path | str,
) -> DataQualityAudit:

    engine = DataQualityAuditEngine(
        dataset
    )

    audit = engine.build()

    self_test = run_data_quality_audit_self_test(
        audit
    )

    if not self_test["PASS"]:
        raise ValueError(
            "Data-quality audit self-test failed:\n"
            + "\n".join(
                self_test["errors"]
            )
        )

    audit.save(output_path)

    print()
    print("=" * 72)
    print("DATA QUALITY AUDIT")
    print("=" * 72)

    print()
    print("Dataset")
    print(
        f"  Source file              : "
        f"{audit.source_file}"
    )
    print(
        f"  Parameters              : "
        f"{audit.parameter_count}"
    )

    print()
    print("Evidence summary")
    print(
        f"  Parameters with valid data : "
        f"{audit.parameters_with_valid_data}"
    )
    print(
        f"  Parameters without data    : "
        f"{audit.parameters_without_valid_data}"
    )

    if audit.no_data_parameters:

        print()
        print("Parameters without valid data")
        print("-" * 72)

        for index, item in enumerate(
            audit.no_data_parameters,
            start=1,
        ):

            print()
            print(f"{index}. {item.parameter_id}")
            print(
                f"   Parameter     : "
                f"{item.normalized_parameter}"
            )
            print(
                f"   Source        : "
                f"{item.source_sheet}"
            )
            print(
                f"   Column        : "
                f"{item.source_column}"
            )
            print(
                f"   Phase         : "
                f"{item.phase}"
            )
            print(
                f"   Measurement   : "
                f"{item.measurement}"
            )
            print(
                f"   Unit          : "
                f"{item.unit}"
            )
            print(
                f"   Total samples : "
                f"{item.total_samples}"
            )
            print(
                f"   Valid samples : "
                f"{item.valid_samples}"
            )
            print(
                f"   Missing       : "
                f"{item.missing_samples}"
            )
            print(
                f"   Reason        : "
                f"{item.reason}"
            )

    print()
    print(
        "Self-test                : "
        f"{'PASS' if self_test['PASS'] else 'FAIL'}"
    )

    print()
    print(
        "Data-quality audit written to:"
    )
    print(
        f"  {output_path}"
    )

    return audit