from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass
class SheetData:
    name: str
    data: pd.DataFrame


class WorkbookReader:
    """
    Generic Excel workbook reader.

    No analyser manufacturer, sheet name, column name,
    sampling interval, or electrical configuration is assumed.
    """

    def __init__(self, file_path: Path):
        self.file_path = Path(file_path)

        if not self.file_path.exists():
            raise FileNotFoundError(
                f"Input workbook not found: {self.file_path}"
            )

        self.excel_file = pd.ExcelFile(self.file_path)

    @property
    def sheet_names(self) -> list[str]:
        return self.excel_file.sheet_names

    def read_preview(
        self,
        sheet_name: str,
        rows: int = 12,
    ) -> pd.DataFrame:
        """Read only the first few rows for structure detection."""
        return pd.read_excel(
            self.excel_file,
            sheet_name=sheet_name,
            header=None,
            nrows=rows,
        )

    def read_raw(self, sheet_name: str) -> pd.DataFrame:
        """Read the complete worksheet without assuming headers."""
        return pd.read_excel(
            self.excel_file,
            sheet_name=sheet_name,
            header=None,
        )

    def read_data(
        self,
        sheet_name: str,
        header_row: int,
        data_start_row: int,
    ) -> pd.DataFrame:
        """
        Read a worksheet after structure detection.

        header_row and data_start_row are zero-based.
        """

        raw = self.read_raw(sheet_name)

        if header_row >= len(raw):
            raise ValueError(
                f"Header row {header_row} is outside worksheet "
                f"'{sheet_name}'."
            )

        columns = raw.iloc[header_row].tolist()

        data = raw.iloc[data_start_row:].copy()
        data.columns = columns

        return data.reset_index(drop=True)