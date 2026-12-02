from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import re
from typing import Any

import pandas as pd


@dataclass
class SheetStructure:
    """
    Machine-readable structure detected in one worksheet.

    No analyser manufacturer, model, worksheet name,
    sampling interval, or parameter set is assumed.
    """

    sheet_name: str

    classification: str

    header_row: int | None
    unit_row: int | None
    data_start_row: int | None

    date_column: str | None
    time_column: str | None
    timestamp_column: str | None

    column_count_preview: int
    non_empty_rows_preview: int

    detected_features: list[str]
    notes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class StructureDetector:
    """
    Generic workbook structure detector.

    Responsibilities:
        - identify header
        - identify unit row
        - identify candidate data start
        - identify timestamp structure
        - identify broad sheet characteristics
        - classify worksheet role

    It does NOT:
        - identify analyser manufacturer
        - hard-code worksheet names
        - impose electrical limits
        - calculate engineering results
        - map parameters to engineering meanings
    """

    HEADER_KEYWORDS = (
        "date",
        "time",
        "timestamp",
        "voltage",
        "current",
        "power",
        "frequency",
        "energy",
        "harmonic",
        "thd",
        "pf",
        "rms",
        "unb",
        "phase",
    )

    METADATA_KEYWORDS = (
        "config",
        "configuration",
        "instrument",
        "model",
        "serial",
        "firmware",
        "hardware",
        "probe",
        "probes",
        "electrical hook-up",
        "electrical hookup",
        "date started",
        "time started",
        "date ended",
        "time ended",
        "setup",
        "settings",
    )

    def detect(
        self,
        sheet_name: str,
        preview: pd.DataFrame,
    ) -> SheetStructure:

        if preview is None or preview.empty:
            return SheetStructure(
                sheet_name=sheet_name,
                classification="unknown",
                header_row=None,
                unit_row=None,
                data_start_row=None,
                date_column=None,
                time_column=None,
                timestamp_column=None,
                column_count_preview=0,
                non_empty_rows_preview=0,
                detected_features=[],
                notes=[
                    "Worksheet preview is empty."
                ],
            )

        header_row = self._detect_header_row(preview)

        unit_row = None
        data_start_row = None

        if header_row is not None:

            unit_row = self._detect_unit_row(
                preview,
                header_row,
            )

            if unit_row is not None:
                data_start_row = unit_row + 1
            else:
                data_start_row = header_row + 1

        headers: list[str] = []

        date_column = None
        time_column = None
        timestamp_column = None

        if header_row is not None:

            headers = [
                self._clean_text(value)
                for value in preview.iloc[
                    header_row
                ].tolist()
            ]

            date_column = self._find_column(
                headers,
                ("date",),
            )

            time_column = self._find_column(
                headers,
                ("time",),
            )

            timestamp_column = self._find_column(
                headers,
                ("timestamp",),
            )

        features = self._detect_features(
            preview,
            headers,
        )

        classification = self._classify(
            preview=preview,
            headers=headers,
            features=features,
            date_column=date_column,
            time_column=time_column,
            timestamp_column=timestamp_column,
        )

        notes = self._generate_notes(
            preview=preview,
            header_row=header_row,
            unit_row=unit_row,
            data_start_row=data_start_row,
            classification=classification,
            date_column=date_column,
            time_column=time_column,
            timestamp_column=timestamp_column,
        )

        return SheetStructure(
            sheet_name=sheet_name,
            classification=classification,
            header_row=header_row,
            unit_row=unit_row,
            data_start_row=data_start_row,
            date_column=date_column,
            time_column=time_column,
            timestamp_column=timestamp_column,
            column_count_preview=preview.shape[1],
            non_empty_rows_preview=self._count_non_empty_rows(
                preview
            ),
            detected_features=features,
            notes=notes,
        )

    # ------------------------------------------------------------------
    # HEADER
    # ------------------------------------------------------------------

    def _detect_header_row(
        self,
        preview: pd.DataFrame,
    ) -> int | None:

        best_row = None
        best_score = 0

        for row_index in range(len(preview)):

            values = [
                self._clean_text(value)
                for value in preview.iloc[
                    row_index
                ].tolist()
                if pd.notna(value)
            ]

            if not values:
                continue

            score = min(len(values), 100)

            for value in values:

                lower = value.lower()

                for keyword in self.HEADER_KEYWORDS:

                    if keyword in lower:
                        score += 3

            textual_values = sum(
                1
                for value in values
                if not self._looks_like_number(value)
            )

            score += min(
                textual_values,
                50,
            )

            if score > best_score:
                best_score = score
                best_row = row_index

        return best_row

    # ------------------------------------------------------------------
    # UNIT ROW
    # ------------------------------------------------------------------

    def _detect_unit_row(
        self,
        preview: pd.DataFrame,
        header_row: int,
    ) -> int | None:

        candidate = header_row + 1

        if candidate >= len(preview):
            return None

        values = [
            self._clean_text(value).lower()
            for value in preview.iloc[
                candidate
            ].tolist()
            if pd.notna(value)
        ]

        if not values:
            return None

        unit_matches = sum(
            1
            for value in values
            if self._looks_like_unit(value)
        )

        # A unit row normally contains many unit-like cells.
        if unit_matches >= 2:
            return candidate

        return None

    def _looks_like_unit(
        self,
        value: str,
    ) -> bool:

        value = value.strip().lower()

        if not value:
            return False

        # Exact units
        exact_units = {
            "v",
            "mv",
            "kv",
            "a",
            "ma",
            "ka",
            "hz",
            "w",
            "kw",
            "mw",
            "var",
            "kvar",
            "mvar",
            "va",
            "kva",
            "mva",
            "wh",
            "kwh",
            "varh",
            "kvarh",
            "vah",
            "kvah",
            "%",
            "s",
            "ms",
        }

        if value in exact_units:
            return True

        # Composite analyser units such as:
        #   % f
        #   % r
        #   V rms
        #   A rms
        #   V
        #   A
        #
        # We deliberately recognise these as units,
        # but do not assign engineering meaning here.
        tokens = re.split(
            r"[\s/()]+",
            value,
        )

        tokens = [
            token
            for token in tokens
            if token
        ]

        if not tokens:
            return False

        recognised_tokens = {
            "v",
            "mv",
            "kv",
            "a",
            "ma",
            "ka",
            "hz",
            "w",
            "kw",
            "mw",
            "var",
            "kvar",
            "mvar",
            "va",
            "kva",
            "mva",
            "wh",
            "kwh",
            "varh",
            "kvarh",
            "vah",
            "kvah",
            "%",
            "f",
            "r",
            "rms",
            "thd",
            "pf",
            "pu",
            "s",
            "ms",
        }

        return all(
            token in recognised_tokens
            for token in tokens
        )

    # ------------------------------------------------------------------
    # COLUMN DETECTION
    # ------------------------------------------------------------------

    def _find_column(
        self,
        headers: list[str],
        keywords: tuple[str, ...],
    ) -> str | None:

        for header in headers:

            if not header:
                continue

            lower = header.lower().strip()

            for keyword in keywords:

                if (
                    lower == keyword
                    or lower.startswith(
                        keyword + ":"
                    )
                    or keyword in lower
                ):
                    return header

        return None

    # ------------------------------------------------------------------
    # FEATURES
    # ------------------------------------------------------------------

    def _detect_features(
        self,
        preview: pd.DataFrame,
        headers: list[str],
    ) -> list[str]:

        header_text = " ".join(
            header.lower()
            for header in headers
            if header
        )

        preview_text = " ".join(
            self._clean_text(value).lower()
            for value in preview.to_numpy().flatten()
            if pd.notna(value)
        )

        text = (
            header_text
            + " "
            + preview_text
        )

        features = []

        if (
            "harmonic" in text
            or re.search(
                r"\bh\d+\b",
                text,
            )
        ):
            features.append("harmonics")

        if "thd" in text:
            features.append("thd")

        if "rms" in text:
            features.append("rms")

        if (
            "power factor" in text
            or re.search(
                r"\bpf\b",
                text,
            )
        ):
            features.append("power_factor")

        if (
            "energy" in text
            or "wh" in text
            or "varh" in text
            or "vah" in text
        ):
            features.append("energy")

        if (
            "frequency" in text
            or re.search(
                r"\bhz\b",
                text,
            )
        ):
            features.append("frequency")

        if (
            "voltage" in text
            or re.search(
                r"\bv[123]\b",
                text,
            )
            or "v1-" in text
            or "v2-" in text
            or "v3-" in text
        ):
            features.append("voltage")

        if (
            "current" in text
            or re.search(
                r"\ba[123]\b",
                text,
            )
            or "a1" in text
            or "a2" in text
            or "a3" in text
        ):
            features.append("current")

        if (
            "unb" in text
            or "unbalance" in text
        ):
            features.append("unbalance")

        if (
            "power" in text
            or re.search(
                r"\bp[123]\b",
                text,
            )
        ):
            features.append("power")

        return self._unique_preserve_order(
            features
        )

    # ------------------------------------------------------------------
    # CLASSIFICATION
    # ------------------------------------------------------------------

    def _classify(
        self,
        preview: pd.DataFrame,
        headers: list[str],
        features: list[str],
        date_column: str | None,
        time_column: str | None,
        timestamp_column: str | None,
    ) -> str:

        # Metadata first.
        if self._looks_like_metadata_sheet(
            preview,
            headers,
        ):
            return "metadata"

        has_time_structure = (
            (
                date_column is not None
                and time_column is not None
            )
            or timestamp_column is not None
        )

        if not has_time_structure:
            return "unknown"

        # Harmonic data gets priority.
        if "harmonics" in features:
            return "harmonic_timeseries"

        # Energy must be recognised before general
        # measurement classification.
        #
        # The Energy sheet can legitimately also contain
        # power-like column names such as P1/P2/PT.
        if "energy" in features:
            return "energy_timeseries"

        return "measurement_timeseries"

    # ------------------------------------------------------------------
    # METADATA DETECTION
    # ------------------------------------------------------------------

    def _looks_like_metadata_sheet(
        self,
        preview: pd.DataFrame,
        headers: list[str],
    ) -> bool:

        text = " ".join(
            self._clean_text(value).lower()
            for value in preview.to_numpy().flatten()
            if pd.notna(value)
        )

        header_text = " ".join(
            header.lower()
            for header in headers
            if header
        )

        combined = (
            text
            + " "
            + header_text
        )

        score = 0

        for keyword in self.METADATA_KEYWORDS:

            if keyword in combined:
                score += 1

        start_end_fields = sum(
            1
            for field in (
                "date started",
                "time started",
                "date ended",
                "time ended",
            )
            if field in combined
        )

        if start_end_fields >= 2:
            score += 4

        instrument_fields = sum(
            1
            for field in (
                "model",
                "instrument serial",
                "serial number",
                "firmware",
                "hardware",
                "probe",
                "probes",
            )
            if field in combined
        )

        if instrument_fields >= 2:
            score += 4

        non_empty_rows = self._count_non_empty_rows(
            preview
        )

        if (
            non_empty_rows <= 8
            and score >= 2
        ):
            score += 2

        return score >= 4

    # ------------------------------------------------------------------
    # NOTES
    # ------------------------------------------------------------------

    def _generate_notes(
        self,
        preview: pd.DataFrame,
        header_row: int | None,
        unit_row: int | None,
        data_start_row: int | None,
        classification: str,
        date_column: str | None,
        time_column: str | None,
        timestamp_column: str | None,
    ) -> list[str]:

        notes = []

        if classification == "metadata":
            notes.append(
                "Worksheet appears to contain configuration "
                "or metadata rather than repeated measurements."
            )

        if classification == "unknown":
            notes.append(
                "Worksheet could not be confidently classified "
                "from the available preview."
            )

        if header_row is not None:
            notes.append(
                f"Header row detected at zero-based index "
                f"{header_row}."
            )
        else:
            notes.append(
                "No sufficiently strong header row detected."
            )

        if unit_row is not None:
            notes.append(
                f"Unit row detected at zero-based index "
                f"{unit_row}."
            )
        else:
            notes.append(
                "No separate unit row confidently detected."
            )

        if data_start_row is not None:
            notes.append(
                f"Candidate data start row: "
                f"zero-based index {data_start_row}."
            )

        if (
            date_column is not None
            and time_column is not None
        ):
            notes.append(
                "Separate date and time columns detected."
            )

        elif timestamp_column is not None:
            notes.append(
                "Combined timestamp column detected."
            )

        else:
            notes.append(
                "No complete timestamp structure detected."
            )

        return notes

    # ------------------------------------------------------------------
    # UTILITIES
    # ------------------------------------------------------------------

    @staticmethod
    def _clean_text(
        value: Any,
    ) -> str:

        if pd.isna(value):
            return ""

        return str(value).strip()

    @staticmethod
    def _looks_like_number(
        value: str,
    ) -> bool:

        value = value.strip()

        if not value:
            return False

        try:
            float(value)
            return True
        except ValueError:
            return False

    @staticmethod
    def _unique_preserve_order(
        values: list[str],
    ) -> list[str]:

        result = []

        for value in values:
            if value not in result:
                result.append(value)

        return result

    @staticmethod
    def _count_non_empty_rows(
        preview: pd.DataFrame,
    ) -> int:

        if preview.empty:
            return 0

        return int(
            preview.notna()
            .any(axis=1)
            .sum()
        )


def save_structure_report(
    structures: list[SheetStructure],
    output_file,
) -> None:

    report = [
        structure.to_dict()
        for structure in structures
    ]

    with open(
        output_file,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            report,
            f,
            indent=2,
            ensure_ascii=False,
        )