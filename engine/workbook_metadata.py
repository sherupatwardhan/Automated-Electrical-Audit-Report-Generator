from __future__ import annotations

"""
Generic workbook metadata extraction for the report layer.

The extractor is deliberately workbook-structure driven. It does not
assume an analyser manufacturer or a fixed worksheet name.
"""

import re
from pathlib import Path
from typing import Any

from openpyxl import load_workbook


def _text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _next_value(row: list[Any], index: int) -> str | None:
    for value in row[index + 1:]:
        text = _text(value)
        if text:
            return text
    return None


def _find_value(rows: list[list[Any]], labels: tuple[str, ...]) -> str | None:
    labels_l = tuple(x.lower() for x in labels)
    for row in rows:
        texts = [_text(v) for v in row]
        for i, text in enumerate(texts):
            low = text.lower()
            for label in labels_l:
                if low == label or low.startswith(label + ":"):
                    if ":" in text and low.startswith(label + ":"):
                        value = text.split(":", 1)[1].strip()
                        if value:
                            return value
                    value = _next_value(row, i)
                    if value:
                        return value
    return None


def _find_inline(rows: list[list[Any]], patterns: tuple[str, ...]) -> str | None:
    for row in rows:
        for value in row:
            text = _text(value)
            for pattern in patterns:
                match = re.search(pattern, text, flags=re.IGNORECASE)
                if match:
                    return match.group(1).strip()
    return None


def extract_workbook_metadata(source_file: str | Path) -> dict[str, Any]:
    path = Path(source_file)
    wb = load_workbook(path, read_only=True, data_only=True)

    rows_by_sheet: dict[str, list[list[Any]]] = {}
    for ws in wb.worksheets:
        rows = []
        for row in ws.iter_rows(values_only=True):
            rows.append(list(row))
        rows_by_sheet[ws.title] = rows

    all_rows = [row for rows in rows_by_sheet.values() for row in rows]

    metadata = {
        "instrument_model": _find_inline(
            all_rows,
            (r"\bModel\s+(.+)",),
        ),
        "instrument_serial": _find_value(
            all_rows,
            ("Instrument serial number", "Serial number", "Instrument serial"),
        ),
        "hardware": _find_inline(
            all_rows,
            (r"\bHardware\s+Rev\s+(.+)", r"\bHardware\s+(.+)"),
        ),
        "firmware": _find_inline(
            all_rows,
            (r"\bFirmware\s+(.+)",),
        ),
        "electrical_configuration": _find_value(
            all_rows,
            ("Electrical hook-up", "Electrical hookup", "Electrical configuration"),
        ),
        "probe_information": _find_value(
            all_rows,
            ("Probes", "Probe", "Probe information"),
        ),
        "aggregation": _find_value(
            all_rows,
            ("Aggregation", "Recording interval", "Sampling interval"),
        ),
        "configured_start_time": _find_value(
            all_rows,
            ("Start time", "Start Time", "Recording start", "Measurement start"),
        ),
        "configured_end_time": _find_value(
            all_rows,
            ("End time", "End Time", "Recording end", "Measurement end"),
        ),
        "source_sheets": list(rows_by_sheet.keys()),
    }

    return metadata
