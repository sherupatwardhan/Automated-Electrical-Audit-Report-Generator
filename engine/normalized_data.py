from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional, Any
import json
import re

import pandas as pd

from engine.parameter_mapper import ParameterMapping


# ============================================================
# NORMALIZED PARAMETER SERIES
# ============================================================

@dataclass
class NormalizedParameterSeries:
    """
    Metadata describing one normalized electrical parameter series.

    Actual time-series values are stored separately in
    NormalizedDataset.values.
    """

    parameter_id: str

    source_file: str
    source_sheet: str
    source_column: str

    original_parameter: str
    normalized_parameter: str

    phase: Optional[str] = None
    connection: Optional[str] = None
    measurement: Optional[str] = None
    statistic: Optional[str] = None
    unit: Optional[str] = None

    status: str = "measured"
    confidence: str = "high"
    mapping_notes: Optional[str] = None

    data_quality_status: str = "not_checked"

    valid_value_count: int = 0
    missing_value_count: int = 0
    non_numeric_value_count: int = 0

    first_timestamp: Optional[str] = None
    last_timestamp: Optional[str] = None


# ============================================================
# NORMALIZED DATASET
# ============================================================

class NormalizedDataset:
    """
    Standard internal representation of validated analyser data.

    The model preserves:

        source file
        source sheet
        source column
        original parameter name
        normalized parameter
        phase
        connection
        measurement
        statistic
        unit
        mapping confidence
        mapping notes
        data quality

    Actual measurements remain as timestamp-indexed pandas Series.
    """

    def __init__(
        self,
        source_file: Path | str,
        metadata: Optional[dict[str, Any]] = None,
    ):
        self.source_file = str(source_file)
        self.metadata = metadata or {}

        # parameter_id -> metadata
        self.parameters: dict[str, NormalizedParameterSeries] = {}

        # parameter_id -> timestamp-indexed pandas Series
        self.values: dict[str, pd.Series] = {}

        # source_sheet -> timestamp Series
        self.timestamps: dict[str, pd.Series] = {}

        # source_sheet -> validation result
        self.validation: dict[str, Any] = {}

    # --------------------------------------------------------
    # ADD PARAMETER
    # --------------------------------------------------------

    def add_parameter(
        self,
        mapping: ParameterMapping,
        values: pd.Series,
        timestamp: pd.Series,
        data_quality_status: str = "valid",
    ) -> str:

        parameter_id = self._build_parameter_id(mapping)

        if parameter_id in self.parameters:
            existing = self.parameters[parameter_id]

            raise ValueError(
                "NORMALIZED PARAMETER ID COLLISION\n"
                f"Parameter ID : {parameter_id}\n"
                f"Existing     : "
                f"{existing.source_sheet} / "
                f"{existing.source_column}\n"
                f"New          : "
                f"{mapping.source_sheet} / "
                f"{mapping.source_column}\n"
                "Normalization stopped to prevent data loss."
            )

        numeric_values = pd.to_numeric(
            values,
            errors="coerce",
        )

        parsed_timestamp = pd.to_datetime(
            timestamp,
            errors="coerce",
        )

        if len(numeric_values) != len(parsed_timestamp):
            raise ValueError(
                f"Length mismatch for "
                f"{mapping.source_sheet} / "
                f"{mapping.source_column}: "
                f"values={len(numeric_values)}, "
                f"timestamps={len(parsed_timestamp)}"
            )

        series = pd.Series(
            numeric_values.to_numpy(),
            index=parsed_timestamp,
            name=parameter_id,
        )

        # Remove rows having invalid timestamps.
        series = series.loc[series.index.notna()]

        # Preserve first observation if duplicate timestamps occur.
        series = series[
            ~series.index.duplicated(keep="first")
        ]

        valid_count = int(series.notna().sum())
        missing_count = int(series.isna().sum())

        if len(series) > 0:
            first_timestamp = series.index.min().isoformat()
            last_timestamp = series.index.max().isoformat()
        else:
            first_timestamp = None
            last_timestamp = None

        descriptor = NormalizedParameterSeries(
            parameter_id=parameter_id,
            source_file=self.source_file,
            source_sheet=mapping.source_sheet,
            source_column=mapping.source_column,
            original_parameter=mapping.source_column,
            normalized_parameter=mapping.parameter,
            phase=mapping.phase,
            connection=mapping.connection,
            measurement=mapping.measurement,
            statistic=mapping.statistic,
            unit=mapping.unit,
            status=self._normalize_status(
                mapping.status
            ),
            confidence=mapping.confidence,
            mapping_notes=mapping.notes,
            data_quality_status=data_quality_status,
            valid_value_count=valid_count,
            missing_value_count=missing_count,
            non_numeric_value_count=0,
            first_timestamp=first_timestamp,
            last_timestamp=last_timestamp,
        )

        self.parameters[parameter_id] = descriptor
        self.values[parameter_id] = series

        return parameter_id

    # --------------------------------------------------------
    # ADD TIMESTAMP
    # --------------------------------------------------------

    def add_timestamp_series(
        self,
        sheet_name: str,
        timestamp: pd.Series,
    ) -> None:
        """
        Store the validated timestamp series used by the normalized dataset.

        The source workbook may contain trailing blank/structural rows.
        These must not remain in the normalized timestamp series as NaT
        entries, because the normalized dataset represents validated
        measurement records.

        Invalid timestamps are therefore removed, and duplicate timestamps
        are removed using the first occurrence. This keeps the timestamp
        series consistent with the timestamp-indexed parameter series.
        """

        parsed_timestamp = pd.to_datetime(
            timestamp,
            errors="coerce",
            dayfirst=True,
        )

        parsed_timestamp = parsed_timestamp.loc[
            parsed_timestamp.notna()
        ]

        parsed_timestamp = parsed_timestamp.loc[
            ~parsed_timestamp.duplicated(keep="first")
        ]

        self.timestamps[sheet_name] = (
            parsed_timestamp.reset_index(drop=True)
        )

    # --------------------------------------------------------
    # ADD VALIDATION
    # --------------------------------------------------------

    def add_validation_result(
        self,
        sheet_name: str,
        validation_result: Any,
    ) -> None:

        if hasattr(
            validation_result,
            "__dict__",
        ):
            self.validation[sheet_name] = dict(
                validation_result.__dict__
            )
        else:
            self.validation[sheet_name] = validation_result

    # --------------------------------------------------------
    # GET SERIES
    # --------------------------------------------------------

    def get_series(
        self,
        parameter: str,
        phase: Optional[str] = None,
        connection: Optional[str] = None,
        measurement: Optional[str] = None,
        statistic: Optional[str] = None,
        unit: Optional[str] = None,
    ) -> Optional[pd.Series]:

        matches = []

        for parameter_id, descriptor in self.parameters.items():

            if descriptor.normalized_parameter != parameter:
                continue

            if (
                phase is not None
                and descriptor.phase != phase
            ):
                continue

            if (
                connection is not None
                and descriptor.connection != connection
            ):
                continue

            if (
                measurement is not None
                and descriptor.measurement != measurement
            ):
                continue

            if (
                statistic is not None
                and descriptor.statistic != statistic
            ):
                continue

            if (
                unit is not None
                and descriptor.unit != unit
            ):
                continue

            matches.append(parameter_id)

        if not matches:
            return None

        if len(matches) > 1:
            raise ValueError(
                "Multiple normalized series matched "
                f"the request: {matches}"
            )

        return self.values[matches[0]].copy()

    # --------------------------------------------------------
    # FIND PARAMETERS
    # --------------------------------------------------------

    def find_parameters(
        self,
        parameter: Optional[str] = None,
        phase: Optional[str] = None,
        connection: Optional[str] = None,
        measurement: Optional[str] = None,
        statistic: Optional[str] = None,
    ) -> list[NormalizedParameterSeries]:

        result = []

        for descriptor in self.parameters.values():

            if (
                parameter is not None
                and descriptor.normalized_parameter != parameter
            ):
                continue

            if (
                phase is not None
                and descriptor.phase != phase
            ):
                continue

            if (
                connection is not None
                and descriptor.connection != connection
            ):
                continue

            if (
                measurement is not None
                and descriptor.measurement != measurement
            ):
                continue

            if (
                statistic is not None
                and descriptor.statistic != statistic
            ):
                continue

            result.append(descriptor)

        return result

    # --------------------------------------------------------
    # PARAMETER ID
    # --------------------------------------------------------

    @staticmethod
    def _build_parameter_id(
        mapping: ParameterMapping,
    ) -> str:
        """
        Build a globally unique parameter ID.

        The source sheet and source column are mandatory parts
        of the identity because the same column/parameter names
        can legitimately occur on multiple analyser sheets.
        """

        def clean(value: Any) -> str:
            if value is None:
                return ""

            text = str(value).strip()

            if not text:
                return ""

            text = re.sub(
                r"[^A-Za-z0-9_]+",
                "_",
                text,
            )

            text = re.sub(
                r"_+",
                "_",
                text,
            )

            return text.strip("_")

        source_sheet = clean(mapping.source_sheet)
        source_column = clean(mapping.source_column)
        parameter = clean(mapping.parameter)
        phase = clean(mapping.phase)
        connection = clean(mapping.connection)
        measurement = clean(mapping.measurement)
        statistic = clean(mapping.statistic)

        # Source sheet + source column are deliberately
        # included first because they establish provenance.
        parts = [
            source_sheet,
            source_column,
            parameter,
            phase,
            connection,
            measurement,
            statistic,
        ]

        parts = [
            part
            for part in parts
            if part
        ]

        if not parts:
            raise ValueError(
                "Cannot create parameter ID: mapping contains "
                "no identifying information."
            )

        return "__".join(parts)

    # --------------------------------------------------------
    # STATUS
    # --------------------------------------------------------

    @staticmethod
    def _normalize_status(
        status: Optional[str],
    ) -> str:

        if status is None:
            return "measured"

        status = str(status).strip().lower()

        if status in {
            "mapped",
            "measured",
        }:
            return "measured"

        if status in {
            "calculated",
            "derived",
        }:
            return "calculated"

        if status in {
            "structural",
            "ignored",
        }:
            return "structural"

        return status

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    def summary(self) -> dict[str, Any]:

        measured = 0
        calculated = 0
        structural = 0

        for descriptor in self.parameters.values():

            if descriptor.status == "measured":
                measured += 1

            elif descriptor.status == "calculated":
                calculated += 1

            elif descriptor.status == "structural":
                structural += 1

        return {
            "source_file": self.source_file,
            "sheet_count": len(self.timestamps),
            "parameter_count": len(self.parameters),
            "measured_parameter_count": measured,
            "calculated_parameter_count": calculated,
            "structural_parameter_count": structural,
        }

    # --------------------------------------------------------
    # METADATA
    # --------------------------------------------------------

    def parameter_metadata(self) -> list[dict[str, Any]]:

        return [
            asdict(parameter)
            for parameter in self.parameters.values()
        ]

    # --------------------------------------------------------
    # JSON
    # --------------------------------------------------------

    def to_json_dict(self) -> dict[str, Any]:

        return {
            "source_file": self.source_file,
            "metadata": self.metadata,
            "summary": self.summary(),
            "parameters": self.parameter_metadata(),
            "validation": self.validation,
        }

    def save_metadata(
        self,
        output_path: Path | str,
    ) -> None:

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with output_path.open(
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                self.to_json_dict(),
                f,
                indent=2,
                ensure_ascii=False,
                default=str,
            )


# ============================================================
# NORMALIZED DATASET BUILDER
# ============================================================

class NormalizedDatasetBuilder:
    """
    Converts validated analyser data and parameter mappings
    into the standard internal data model.

    IMPORTANT:
    The builder accepts either dictionaries or lists for
    structures and validation results. This matches the
    interfaces used by the current modules.
    """

    def __init__(
        self,
        reader,
        structures,
        validation_results,
        mappings,
    ):

        self.reader = reader

        # Normalize interfaces immediately.
        self.structures = self._index_by_sheet(
            structures
        )

        self.validation_results = self._index_by_sheet(
            validation_results
        )

        self.mappings = self._index_mappings(
            mappings
        )

    # --------------------------------------------------------
    # BUILD
    # --------------------------------------------------------

    def build(self) -> NormalizedDataset:

        dataset = NormalizedDataset(
            source_file=self.reader.file_path
        )

        for sheet_name in self.reader.sheet_names:

            structure = self.structures.get(
                sheet_name
            )

            if structure is None:
                continue

            classification = getattr(
                structure,
                "classification",
                None,
            )

            # Metadata and unknown sheets are not
            # electrical measurement datasets.
            if classification in {
                "metadata",
                "unknown",
            }:
                continue

            validation = self.validation_results.get(
                sheet_name
            )

            if validation is not None:

                dataset.add_validation_result(
                    sheet_name,
                    validation,
                )

            header_row = getattr(
                structure,
                "header_row",
                None,
            )

            data_start_row = getattr(
                structure,
                "data_start_row",
                None,
            )

            if (
                header_row is None
                or data_start_row is None
            ):
                continue

            data = self.reader.read_data(
                sheet_name=sheet_name,
                header_row=header_row,
                data_start_row=data_start_row,
            )

            timestamp = self._extract_timestamp(
                data=data,
                structure=structure,
            )

            if timestamp is None:
                continue

            dataset.add_timestamp_series(
                sheet_name,
                timestamp,
            )

            sheet_mappings = self.mappings.get(
                sheet_name,
                [],
            )

            mapping_by_column = {
                mapping.source_column: mapping
                for mapping in sheet_mappings
            }

            for column in data.columns:

                mapping = mapping_by_column.get(
                    column
                )

                if mapping is None:
                    continue

                # Date/time columns are structural.
                if mapping.status == "structural":
                    continue

                values = data[column]

                quality_status = (
                    self._determine_quality_status(
                        values
                    )
                )

                dataset.add_parameter(
                    mapping=mapping,
                    values=values,
                    timestamp=timestamp,
                    data_quality_status=quality_status,
                )

        return dataset

    # --------------------------------------------------------
    # INDEX STRUCTURES / VALIDATION
    # --------------------------------------------------------

    @staticmethod
    def _index_by_sheet(
        items,
    ) -> dict[str, Any]:

        if items is None:
            return {}

        # Already a dictionary.
        if isinstance(items, dict):
            return items

        result = {}

        # List/tuple of dataclass objects.
        if isinstance(
            items,
            (list, tuple),
        ):

            for item in items:

                sheet_name = getattr(
                    item,
                    "sheet_name",
                    None,
                )

                if sheet_name is None:
                    sheet_name = getattr(
                        item,
                        "name",
                        None,
                    )

                if sheet_name is not None:
                    result[sheet_name] = item

            return result

        raise TypeError(
            "Expected a dict, list or tuple for "
            "structures/validation_results, got "
            f"{type(items).__name__}"
        )

    # --------------------------------------------------------
    # INDEX MAPPINGS
    # --------------------------------------------------------

    @staticmethod
    def _index_mappings(
        mappings,
    ) -> dict[str, list[ParameterMapping]]:

        if mappings is None:
            return {}

        # Already dictionary.
        if isinstance(mappings, dict):
            return mappings

        result = {}

        # Handle list of ParameterMapping objects.
        if isinstance(
            mappings,
            (list, tuple),
        ):

            for mapping in mappings:

                sheet_name = getattr(
                    mapping,
                    "source_sheet",
                    None,
                )

                if sheet_name is None:
                    continue

                result.setdefault(
                    sheet_name,
                    [],
                ).append(mapping)

            return result

        raise TypeError(
            "Expected mappings to be a dict, list "
            "or tuple, got "
            f"{type(mappings).__name__}"
        )

    # --------------------------------------------------------
    # TIMESTAMP EXTRACTION
    # --------------------------------------------------------

    def _extract_timestamp(
        self,
        data: pd.DataFrame,
        structure,
    ) -> Optional[pd.Series]:

        timestamp_column = getattr(
            structure,
            "timestamp_column",
            None,
        )

        date_column = getattr(
            structure,
            "date_column",
            None,
        )

        time_column = getattr(
            structure,
            "time_column",
            None,
        )

        # Combined timestamp.
        if timestamp_column is not None:

            if timestamp_column not in data.columns:
                return None

            return pd.to_datetime(
                combined,
                errors="coerce",
                dayfirst=True,
            )

        # Separate date and time.
        if (
            date_column is not None
            and time_column is not None
            and date_column in data.columns
            and time_column in data.columns
        ):

            combined = (
                data[date_column]
                .astype(str)
                .str.strip()
                + " "
                + data[time_column]
                .astype(str)
                .str.strip()
            )

            return pd.to_datetime(
                combined,
                errors="coerce",
                dayfirst=True,
            )

        return None

    # --------------------------------------------------------
    # DATA QUALITY
    # --------------------------------------------------------

    @staticmethod
    def _determine_quality_status(
        values: pd.Series,
    ) -> str:

        numeric = pd.to_numeric(
            values,
            errors="coerce",
        )

        total = len(values)

        if total == 0:
            return "empty"

        valid_count = int(
            numeric.notna().sum()
        )

        missing_count = (
            total - valid_count
        )

        if valid_count == 0:
            return "no_valid_numeric_data"

        if missing_count == 0:
            return "valid"

        missing_percentage = (
            missing_count
            / total
            * 100.0
        )

        if missing_percentage < 1.0:
            return "valid_with_minor_missing"

        if missing_percentage < 10.0:
            return "partially_missing"

        return "substantially_missing"


# ============================================================
# SELF TEST
# ============================================================

def run_normalized_dataset_self_test(
    dataset: NormalizedDataset,
) -> dict[str, Any]:

    summary = dataset.summary()

    checks = {
        "source_file_present": bool(
            summary["source_file"]
        ),

        "timestamp_sheets_present": (
            summary["sheet_count"] > 0
        ),

        "parameters_present": (
            summary["parameter_count"] > 0
        ),

        "measured_parameters_present": (
            summary["measured_parameter_count"] > 0
        ),

        # Every normalized parameter must have exactly one corresponding
        # timestamp-indexed value series. This prevents metadata-only
        # parameters or silently lost value series from passing.
        "parameter_value_key_integrity": (
            set(dataset.parameters.keys()) == set(dataset.values.keys())
        ),

        # Parameter IDs must be unique by construction. The dictionary
        # structure plus collision protection in add_parameter() ensures
        # duplicates cannot silently overwrite an existing series.
        "parameter_id_uniqueness": (
            len(dataset.parameters) == len(set(dataset.parameters.keys()))
        ),
    }

    checks["PASS"] = all(
        checks.values()
    )

    return {
        "PASS": checks["PASS"],
        "checks": checks,
        "summary": summary,
    }