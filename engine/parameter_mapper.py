"""
Parameter Mapping Engine
========================

Parameter Mapping

Purpose
-------
Convert analyser-specific source column names into a normalized,
manufacturer-independent parameter representation.

The mapper preserves:
    - original source worksheet
    - original source column
    - normalized parameter
    - phase/channel
    - connection
    - measurement
    - statistic
    - source unit
    - mapping status
    - mapping confidence
    - engineering notes

Important
---------
This module performs PARAMETER IDENTIFICATION only.

It does not:
    - calculate electrical quantities
    - apply electrical limits
    - determine compliance
    - determine root cause
    - estimate savings
    - make engineering conclusions

Every source column must be explicitly accounted for as one of:

    mapped
    structural
    ignored
    unsupported
    unmapped
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional, Sequence

import pandas as pd


# =====================================================================
# DATA MODEL
# =====================================================================


@dataclass
class ParameterMapping:
    """
    Normalized representation of one source column.
    """

    source_sheet: str
    source_column: str

    parameter: str

    phase: Optional[str] = None
    connection: Optional[str] = None
    measurement: Optional[str] = None
    statistic: Optional[str] = None
    unit: Optional[str] = None

    status: str = "mapped"
    confidence: str = "high"

    notes: Optional[str] = None


# =====================================================================
# PARAMETER MAPPER
# =====================================================================


class ParameterMapper:
    """
    Manufacturer-independent parameter mapper.

    The mapper operates on detected source column names and source
    units. It does not depend on a particular analyser model.
    """

    def __init__(self) -> None:
        pass

    # -----------------------------------------------------------------
    # PUBLIC API
    # -----------------------------------------------------------------

    def map_sheet(
        self,
        sheet_name: str,
        columns: Optional[Sequence[object]] = None,
        unit_row: Optional[Sequence[object] | pd.Series] = None,
        data: Optional[pd.DataFrame] = None,
    ) -> list[ParameterMapping]:
        """
        Map all columns in one worksheet.

        unit_row may be:
            - a pandas Series indexed by column name
            - a list/tuple aligned positionally with columns
            - a dictionary keyed by column name
        """

        if columns is None:

            if data is None:
                raise ValueError(
                    "ParameterMapper.map_sheet() requires either "
                    "'columns' or 'data'."
                )

            columns = list(data.columns)

        columns = list(columns)

        mappings: list[ParameterMapping] = []

        for column_index, raw_column in enumerate(columns):

            column = self._clean_column_name(
                raw_column
            )

            unit = self._get_unit(
                column=column,
                unit_row=unit_row,
                column_index=column_index,
            )

            mapping = self._map_column(
                sheet_name=sheet_name,
                column=column,
                unit=unit,
            )

            mappings.append(mapping)

        return mappings

    def map_workbook(
        self,
        workbook_data: dict[str, pd.DataFrame],
        unit_rows: Optional[dict[str, pd.Series]] = None,
    ) -> list[ParameterMapping]:
        """
        Map all sheets in a workbook.
        """

        all_mappings: list[ParameterMapping] = []

        unit_rows = unit_rows or {}

        for sheet_name, data in workbook_data.items():

            sheet_mappings = self.map_sheet(
                sheet_name=sheet_name,
                data=data,
                unit_row=unit_rows.get(sheet_name),
            )

            all_mappings.extend(
                sheet_mappings
            )

        return all_mappings

    # =================================================================
    # MAIN DISPATCHER
    # =================================================================

    def _map_column(
        self,
        sheet_name: str,
        column: str,
        unit: Optional[str],
    ) -> ParameterMapping:
        """
        Try mapping families in a controlled order.
        """

        # -------------------------------------------------------------
        # Date / time
        # -------------------------------------------------------------

        mapping = self._map_datetime_column(
            sheet_name,
            column,
            unit,
        )

        if mapping is not None:
            return mapping

        # -------------------------------------------------------------
        # Energy
        # -------------------------------------------------------------

        mapping = self._map_energy(
            sheet_name,
            column,
            unit,
        )

        if mapping is not None:
            return mapping

        # -------------------------------------------------------------
        # Voltage
        # -------------------------------------------------------------

        mapping = self._map_voltage(
            sheet_name,
            column,
            unit,
        )

        if mapping is not None:
            return mapping

        # -------------------------------------------------------------
        # Current
        # -------------------------------------------------------------

        mapping = self._map_current(
            sheet_name,
            column,
            unit,
        )

        if mapping is not None:
            return mapping

        # -------------------------------------------------------------
        # Frequency
        # -------------------------------------------------------------

        mapping = self._map_frequency(
            sheet_name,
            column,
            unit,
        )

        if mapping is not None:
            return mapping

        # -------------------------------------------------------------
        # Power
        # -------------------------------------------------------------

        mapping = self._map_power(
            sheet_name,
            column,
            unit,
        )

        if mapping is not None:
            return mapping

        # -------------------------------------------------------------
        # Power factor / DPF / Tan phi
        # -------------------------------------------------------------

        mapping = self._map_power_factor(
            sheet_name,
            column,
            unit,
        )

        if mapping is not None:
            return mapping

        # -------------------------------------------------------------
        # Unbalance
        # -------------------------------------------------------------

        mapping = self._map_unbalance(
            sheet_name,
            column,
            unit,
        )

        if mapping is not None:
            return mapping

        # -------------------------------------------------------------
        # THD
        # -------------------------------------------------------------

        mapping = self._map_thd(
            sheet_name,
            column,
            unit,
        )

        if mapping is not None:
            return mapping

        # -------------------------------------------------------------
        # Flicker
        # -------------------------------------------------------------

        mapping = self._map_flicker(
            sheet_name,
            column,
            unit,
        )

        if mapping is not None:
            return mapping

        # -------------------------------------------------------------
        # FHL / FK
        # -------------------------------------------------------------

        mapping = self._map_harmonic_metric(
            sheet_name,
            column,
            unit,
        )

        if mapping is not None:
            return mapping

        # -------------------------------------------------------------
        # Harmonics
        # -------------------------------------------------------------

        mapping = self._map_harmonic_column(
            sheet_name,
            column,
            unit,
        )

        if mapping is not None:
            return mapping

        # -------------------------------------------------------------
        # Unknown
        # -------------------------------------------------------------

        return ParameterMapping(
            source_sheet=sheet_name,
            source_column=column,
            parameter="unknown",
            unit=unit,
            status="unmapped",
            confidence="low",
            notes=(
                "No reliable normalized parameter mapping "
                "identified."
            ),
        )

    # =================================================================
    # GENERAL HELPERS
    # =================================================================

    @staticmethod
    def _clean_column_name(
        column: object,
    ) -> str:

        if column is None:
            return ""

        try:
            if pd.isna(column):
                return ""
        except TypeError:
            pass

        return str(column).strip()

    @staticmethod
    def _clean_unit(
        unit: object,
    ) -> Optional[str]:

        if unit is None:
            return None

        try:
            if pd.isna(unit):
                return None
        except TypeError:
            pass

        value = str(unit).strip()

        if not value:
            return None

        return value

    def _get_unit(
        self,
        column: str,
        unit_row: Optional[Sequence[object] | pd.Series],
        column_index: Optional[int] = None,
    ) -> Optional[str]:

        if unit_row is None:
            return None

        # ---------------------------------------------------------
        # pandas Series
        # ---------------------------------------------------------

        if isinstance(unit_row, pd.Series):

            try:
                if column in unit_row.index:
                    return self._clean_unit(
                        unit_row[column]
                    )
            except Exception:
                pass

            # Fall back to positional lookup.
            if (
                column_index is not None
                and column_index < len(unit_row)
            ):
                return self._clean_unit(
                    unit_row.iloc[column_index]
                )

            return None

        # ---------------------------------------------------------
        # Dictionary
        # ---------------------------------------------------------

        if isinstance(unit_row, dict):

            if column in unit_row:
                return self._clean_unit(
                    unit_row[column]
                )

            return None

        # ---------------------------------------------------------
        # List / tuple / other positional sequence
        # ---------------------------------------------------------

        if column_index is not None:

            try:
                if column_index < len(unit_row):
                    return self._clean_unit(
                        unit_row[column_index]
                    )
            except (
                TypeError,
                IndexError,
            ):
                pass

        return None

    @staticmethod
    def _phase_from_number(
        number: str,
    ) -> Optional[str]:

        mapping = {
            "1": "L1",
            "2": "L2",
            "3": "L3",
            "T": "total",
        }

        return mapping.get(
            number.upper()
        )

    # =================================================================
    # DATE / TIME
    # =================================================================

    def _map_datetime_column(
        self,
        sheet_name: str,
        column: str,
        unit: Optional[str],
    ) -> Optional[ParameterMapping]:

        lower = column.lower().strip()

        if lower in {
            "date:",
            "date",
            "time:",
            "time",
            "timestamp",
            "datetime",
            "date time",
        }:

            if "date" in lower:

                parameter = "date"
                measurement = "date"

            elif "time" in lower:

                parameter = "time"
                measurement = "time"

            else:

                parameter = "timestamp"
                measurement = "timestamp"

            return ParameterMapping(
                source_sheet=sheet_name,
                source_column=column,
                parameter=parameter,
                measurement=measurement,
                unit=unit,
                status="structural",
                confidence="high",
                notes=(
                    "Source date/time field retained for "
                    "time-series alignment."
                ),
            )

        return None

    # =================================================================
    # ENERGY
    # =================================================================

    def _map_energy(
        self,
        sheet_name: str,
        column: str,
        unit: Optional[str],
    ) -> Optional[ParameterMapping]:

        # -------------------------------------------------------------
        # Active energy
        # -------------------------------------------------------------

        match = re.match(
            r"^P(1|2|3|T)\s*\(Wh\)$",
            column,
            re.IGNORECASE,
        )

        if match:

            phase_code = match.group(1).upper()

            return ParameterMapping(
                source_sheet=sheet_name,
                source_column=column,
                parameter="active_energy",
                phase=self._phase_from_number(
                    phase_code
                ),
                measurement="accumulated_energy",
                statistic="cumulative",
                unit=unit or "Wh",
                status="mapped",
                confidence="high",
                notes=(
                    "Source accumulated active-energy channel."
                ),
            )

        # -------------------------------------------------------------
        # Reactive energy
        # -------------------------------------------------------------

        match = re.match(
            r"^N(1|2|3|T)\s*\(varh\)$",
            column,
            re.IGNORECASE,
        )

        if match:

            phase_code = match.group(1).upper()

            return ParameterMapping(
                source_sheet=sheet_name,
                source_column=column,
                parameter="reactive_energy",
                phase=self._phase_from_number(
                    phase_code
                ),
                measurement="accumulated_energy",
                statistic="cumulative",
                unit=unit or "varh",
                status="mapped",
                confidence="high",
                notes=(
                    "Source accumulated reactive-energy channel."
                ),
            )

        # -------------------------------------------------------------
        # Apparent energy
        # -------------------------------------------------------------

        match = re.match(
            r"^S(1|2|3|T)\s*\(VAh\)$",
            column,
            re.IGNORECASE,
        )

        if match:

            phase_code = match.group(1).upper()

            return ParameterMapping(
                source_sheet=sheet_name,
                source_column=column,
                parameter="apparent_energy",
                phase=self._phase_from_number(
                    phase_code
                ),
                measurement="accumulated_energy",
                statistic="cumulative",
                unit=unit or "VAh",
                status="mapped",
                confidence="high",
                notes=(
                    "Source accumulated apparent-energy channel."
                ),
            )

        return None

    # =================================================================
    # VOLTAGE
    # =================================================================

    def _map_voltage(
        self,
        sheet_name: str,
        column: str,
        unit: Optional[str],
    ) -> Optional[ParameterMapping]:

        # -------------------------------------------------------------
        # Voltage RMS
        # -------------------------------------------------------------

        match = re.match(
            r"^(V[123])-(N|[123])\s+rms"
            r"(?:\s+1/2\s+cycle\s+(MIN|MAX))?$",
            column,
            re.IGNORECASE,
        )

        if match:

            voltage_channel = (
                match.group(1).upper()
            )

            connection = (
                match.group(2).upper()
            )

            statistic = match.group(3)

            if connection == "N":

                phase = self._phase_from_number(
                    voltage_channel[-1]
                )

                connection_name = (
                    "phase-neutral"
                )

            else:

                phase = None
                connection_name = (
                    "phase-phase"
                )

            measurement = "rms"

            if statistic:
                measurement = (
                    f"rms_{statistic.lower()}"
                )

            return ParameterMapping(
                source_sheet=sheet_name,
                source_column=column,
                parameter="voltage_rms",
                phase=phase,
                connection=connection_name,
                measurement=measurement,
                statistic=(
                    statistic.lower()
                    if statistic
                    else None
                ),
                unit=unit or "V rms",
                status="mapped",
                confidence="high",
                notes=(
                    "Voltage RMS measurement identified "
                    "from source column name."
                ),
            )

        # -------------------------------------------------------------
        # Voltage crest factor
        # -------------------------------------------------------------

        match = re.match(
            r"^(V[123])-(N|[123])\s+CF$",
            column,
            re.IGNORECASE,
        )

        if match:

            voltage_channel = (
                match.group(1).upper()
            )

            connection = (
                match.group(2).upper()
            )

            if connection == "N":

                phase = self._phase_from_number(
                    voltage_channel[-1]
                )

                connection_name = (
                    "phase-neutral"
                )

            else:

                phase = None
                connection_name = (
                    "phase-phase"
                )

            return ParameterMapping(
                source_sheet=sheet_name,
                source_column=column,
                parameter="voltage_crest_factor",
                phase=phase,
                connection=connection_name,
                measurement="crest_factor",
                unit=unit,
                status="mapped",
                confidence="high",
                notes=(
                    "Voltage crest factor identified "
                    "from source column name."
                ),
            )

        return None

    # =================================================================
    # CURRENT
    # =================================================================

    def _map_current(
        self,
        sheet_name: str,
        column: str,
        unit: Optional[str],
    ) -> Optional[ParameterMapping]:

        # -------------------------------------------------------------
        # Current RMS
        # -------------------------------------------------------------

        match = re.match(
            r"^(A1|A2|A3|AN)\s+rms"
            r"(?:\s+1/2\s+cycle\s+(MIN|MAX))?$",
            column,
            re.IGNORECASE,
        )

        if match:

            channel = (
                match.group(1).upper()
            )

            statistic = match.group(2)

            if channel == "AN":

                phase = "neutral"

            else:

                phase = self._phase_from_number(
                    channel[-1]
                )

            measurement = "rms"

            if statistic:
                measurement = (
                    f"rms_{statistic.lower()}"
                )

            return ParameterMapping(
                source_sheet=sheet_name,
                source_column=column,
                parameter="current_rms",
                phase=phase,
                connection="current_channel",
                measurement=measurement,
                statistic=(
                    statistic.lower()
                    if statistic
                    else None
                ),
                unit=unit or "A rms",
                status="mapped",
                confidence="high",
                notes=(
                    "Current RMS measurement identified "
                    "from source column name."
                ),
            )

        # -------------------------------------------------------------
        # Current crest factor
        # -------------------------------------------------------------

        match = re.match(
            r"^(A1|A2|A3|AN)\s+CF$",
            column,
            re.IGNORECASE,
        )

        if match:

            channel = (
                match.group(1).upper()
            )

            if channel == "AN":

                phase = "neutral"

            else:

                phase = self._phase_from_number(
                    channel[-1]
                )

            return ParameterMapping(
                source_sheet=sheet_name,
                source_column=column,
                parameter="current_crest_factor",
                phase=phase,
                connection="current_channel",
                measurement="crest_factor",
                unit=unit,
                status="mapped",
                confidence="high",
                notes=(
                    "Current crest factor identified "
                    "from source column name."
                ),
            )

        return None

    # =================================================================
    # FREQUENCY
    # =================================================================

    def _map_frequency(
        self,
        sheet_name: str,
        column: str,
        unit: Optional[str],
    ) -> Optional[ParameterMapping]:

        if column.strip().lower() in {
            "hz",
            "frequency",
            "frequency (hz)",
        }:

            return ParameterMapping(
                source_sheet=sheet_name,
                source_column=column,
                parameter="frequency",
                measurement="frequency",
                unit=unit or "Hz",
                status="mapped",
                confidence="high",
                notes="System frequency measurement.",
            )

        return None

    # =================================================================
    # POWER
    # =================================================================

    def _map_power(
        self,
        sheet_name: str,
        column: str,
        unit: Optional[str],
    ) -> Optional[ParameterMapping]:

        # -------------------------------------------------------------
        # Active power
        # -------------------------------------------------------------

        match = re.match(
            r"^P(1|2|3|T)\s+\(W\)$",
            column,
            re.IGNORECASE,
        )

        if match:

            phase_code = (
                match.group(1).upper()
            )

            return ParameterMapping(
                source_sheet=sheet_name,
                source_column=column,
                parameter="active_power",
                phase=self._phase_from_number(
                    phase_code
                ),
                measurement="power",
                unit=unit or "W",
                status="mapped",
                confidence="high",
                notes="Source active-power measurement.",
            )

        # -------------------------------------------------------------
        # Reactive power
        # -------------------------------------------------------------

        match = re.match(
            r"^N(1|2|3|T)\s+\(var\)$",
            column,
            re.IGNORECASE,
        )

        if match:

            phase_code = (
                match.group(1).upper()
            )

            return ParameterMapping(
                source_sheet=sheet_name,
                source_column=column,
                parameter="reactive_power",
                phase=self._phase_from_number(
                    phase_code
                ),
                measurement="power",
                unit=unit or "var",
                status="mapped",
                confidence="high",
                notes="Source reactive-power measurement.",
            )

        # -------------------------------------------------------------
        # Apparent power
        # -------------------------------------------------------------

        match = re.match(
            r"^S(1|2|3|T)\s+\(VA\)$",
            column,
            re.IGNORECASE,
        )

        if match:

            phase_code = (
                match.group(1).upper()
            )

            return ParameterMapping(
                source_sheet=sheet_name,
                source_column=column,
                parameter="apparent_power",
                phase=self._phase_from_number(
                    phase_code
                ),
                measurement="power",
                unit=unit or "VA",
                status="mapped",
                confidence="high",
                notes="Source apparent-power measurement.",
            )

        return None

    # =================================================================
    # POWER FACTOR
    # =================================================================

    def _map_power_factor(
        self,
        sheet_name: str,
        column: str,
        unit: Optional[str],
    ) -> Optional[ParameterMapping]:

        # -------------------------------------------------------------
        # True power factor
        # -------------------------------------------------------------

        match = re.match(
            r"^PF(1|2|3|T)$",
            column,
            re.IGNORECASE,
        )

        if match:

            phase_code = (
                match.group(1).upper()
            )

            return ParameterMapping(
                source_sheet=sheet_name,
                source_column=column,
                parameter="power_factor",
                phase=self._phase_from_number(
                    phase_code
                ),
                measurement="power_factor",
                unit=unit,
                status="mapped",
                confidence="high",
                notes=(
                    "True power factor identified "
                    "from source column."
                ),
            )

        # -------------------------------------------------------------
        # Displacement power factor
        # -------------------------------------------------------------

        match = re.match(
            r"^Cos\s+φ(1|2|3|T)\s+\(DPF\)$",
            column,
            re.IGNORECASE,
        )

        if match:

            phase_code = (
                match.group(1).upper()
            )

            return ParameterMapping(
                source_sheet=sheet_name,
                source_column=column,
                parameter="displacement_power_factor",
                phase=self._phase_from_number(
                    phase_code
                ),
                measurement="cos_phi",
                unit=unit,
                status="mapped",
                confidence="high",
                notes=(
                    "Source displacement power factor "
                    "(Cos φ)."
                ),
            )

        # -------------------------------------------------------------
        # Tan phi
        # -------------------------------------------------------------

        match = re.match(
            r"^Tan\s+φ(1|2|3|T)$",
            column,
            re.IGNORECASE,
        )

        if match:

            phase_code = (
                match.group(1).upper()
            )

            return ParameterMapping(
                source_sheet=sheet_name,
                source_column=column,
                parameter="tan_phi",
                phase=self._phase_from_number(
                    phase_code
                ),
                measurement="tan_phi",
                unit=unit,
                status="mapped",
                confidence="high",
                notes="Source Tan φ measurement.",
            )

        return None

    # =================================================================
    # UNBALANCE
    # =================================================================

    def _map_unbalance(
        self,
        sheet_name: str,
        column: str,
        unit: Optional[str],
    ) -> Optional[ParameterMapping]:

        patterns = [
            (
                r"^Vφ-N\s+unb\s+\(u2\)$",
                "voltage_unbalance_phase_neutral_u2",
                "phase-neutral",
            ),
            (
                r"^Vφ-φ\s+unb\s+\(IEEE\s+112\)$",
                "voltage_unbalance_phase_phase_ieee_112",
                "phase-phase",
            ),
            (
                r"^Vφ-N\s+unb\s+\(IEEE\s+112\)$",
                "voltage_unbalance_phase_neutral_ieee_112",
                "phase-neutral",
            ),
            (
                r"^Aunb\s+\(u2\)$",
                "current_unbalance_u2",
                "current",
            ),
            (
                r"^Aunb\s+\(IEEE\s+112\)$",
                "current_unbalance_ieee_112",
                "current",
            ),
        ]

        for pattern, parameter, connection in patterns:

            if re.match(
                pattern,
                column,
                re.IGNORECASE,
            ):

                return ParameterMapping(
                    source_sheet=sheet_name,
                    source_column=column,
                    parameter=parameter,
                    connection=connection,
                    measurement="unbalance",
                    unit=unit,
                    status="mapped",
                    confidence="high",
                    notes=(
                        "Source-defined unbalance metric "
                        "retained with its stated method."
                    ),
                )

        return None

    # =================================================================
    # THD
    # =================================================================

    def _map_thd(
        self,
        sheet_name: str,
        column: str,
        unit: Optional[str],
    ) -> Optional[ParameterMapping]:

        match = re.match(
            r"^(V1-N|V2-N|V3-N|V1-2|V2-3|V3-1|A1|A2|A3)\s+THDf$",
            column,
            re.IGNORECASE,
        )

        if not match:
            return None

        channel = (
            match.group(1).upper()
        )

        if channel.startswith("V"):
            parameter = "voltage_thd"
        else:
            parameter = "current_thd"

        if channel in {
            "A1",
            "A2",
            "A3",
        }:

            phase = self._phase_from_number(
                channel[-1]
            )

            connection = "current"

        elif "-N" in channel:

            phase = self._phase_from_number(
                channel[1]
            )

            connection = "phase-neutral"

        else:

            phase = None
            connection = "phase-phase"

        return ParameterMapping(
            source_sheet=sheet_name,
            source_column=column,
            parameter=parameter,
            phase=phase,
            connection=connection,
            measurement="THD",
            unit=unit or "%",
            status="mapped",
            confidence="high",
            notes="Source THDf measurement retained.",
        )

    # =================================================================
    # FLICKER
    # =================================================================

    def _map_flicker(
        self,
        sheet_name: str,
        column: str,
        unit: Optional[str],
    ) -> Optional[ParameterMapping]:

        match = re.match(
            r"^Pst(1|2|3)$",
            column,
            re.IGNORECASE,
        )

        if match:

            phase = self._phase_from_number(
                match.group(1)
            )

            return ParameterMapping(
                source_sheet=sheet_name,
                source_column=column,
                parameter="flicker_pst",
                phase=phase,
                measurement="Pst",
                unit=unit,
                status="mapped",
                confidence="high",
                notes=(
                    "Source Pst flicker metric retained. "
                    "Source unit was not supplied."
                ),
            )

        return None

    # =================================================================
    # FHL / FK
    # =================================================================

    def _map_harmonic_metric(
        self,
        sheet_name: str,
        column: str,
        unit: Optional[str],
    ) -> Optional[ParameterMapping]:

        # -------------------------------------------------------------
        # FHL
        #
        # FHL = Harmonic Loss Factor
        #
        # This is a source-provided transformer harmonic-loss metric.
        # It is mapped here; it is NOT calculated here.
        # -------------------------------------------------------------

        match = re.match(
            r"^FHL(1|2|3)$",
            column,
            re.IGNORECASE,
        )

        if match:

            phase = self._phase_from_number(
                match.group(1)
            )

            return ParameterMapping(
                source_sheet=sheet_name,
                source_column=column,
                parameter="harmonic_loss_factor",
                phase=phase,
                measurement="FHL",
                statistic="harmonic_loss_factor",
                unit=unit,
                status="mapped",
                confidence="high",
                notes=(
                    "FHL (Harmonic Loss Factor) source metric. "
                    "Used as an indicator of harmonic-current-related "
                    "eddy-current loss relative to the corresponding "
                    "undistorted RMS-current condition."
                ),
            )

        # -------------------------------------------------------------
        # FK
        #
        # FK = K-Factor
        #
        # This is a source-provided transformer harmonic-heating
        # weighting metric. It is mapped here; it is NOT calculated
        # here.
        # -------------------------------------------------------------

        match = re.match(
            r"^FK(1|2|3)$",
            column,
            re.IGNORECASE,
        )

        if match:

            phase = self._phase_from_number(
                match.group(1)
            )

            return ParameterMapping(
                source_sheet=sheet_name,
                source_column=column,
                parameter="k_factor",
                phase=phase,
                measurement="FK",
                statistic="k_factor",
                unit=unit,
                status="mapped",
                confidence="high",
                notes=(
                    "FK (K-Factor) source metric. "
                    "Used as a harmonic-current weighting factor "
                    "associated with transformer winding heating."
                ),
            )

        return None

    # =================================================================
    # HARMONICS
    # =================================================================

    def _map_harmonic_column(
        self,
        sheet_name: str,
        column: str,
        unit: Optional[str],
    ) -> Optional[ParameterMapping]:

        # -------------------------------------------------------------
        # Voltage harmonics
        #
        # Examples:
        #   V1-N H0
        #   V2-N H1
        #   V3-N H48
        #   V1-2 H5
        # -------------------------------------------------------------

        match = re.match(
            r"^(V1-N|V2-N|V3-N|V1-2|V2-3|V3-1)\s+H(\d+)$",
            column,
            re.IGNORECASE,
        )

        if match:

            channel = (
                match.group(1).upper()
            )

            harmonic_order = (
                match.group(2)
            )

            if "-N" in channel:

                phase = self._phase_from_number(
                    channel[1]
                )

                connection = (
                    "phase-neutral"
                )

            else:

                phase = None
                connection = (
                    "phase-phase"
                )

            if unit and "%" in unit:

                parameter = (
                    "voltage_harmonic_percent"
                )

            elif unit and "V" in unit.upper():

                parameter = (
                    "voltage_harmonic_rms"
                )

            else:

                parameter = (
                    "voltage_harmonic"
                )

            return ParameterMapping(
                source_sheet=sheet_name,
                source_column=column,
                parameter=parameter,
                phase=phase,
                connection=connection,
                measurement=f"H{harmonic_order}",
                statistic="harmonic",
                unit=unit,
                status="mapped",
                confidence="high",
                notes=(
                    "Voltage harmonic order identified "
                    "from source column."
                ),
            )

        # -------------------------------------------------------------
        # Current harmonics
        #
        # Examples:
        #   A1 H0
        #   A2 H15
        #   A3 H50
        # -------------------------------------------------------------

        match = re.match(
            r"^(A1|A2|A3)\s+H(\d+)$",
            column,
            re.IGNORECASE,
        )

        if match:

            channel = (
                match.group(1).upper()
            )

            harmonic_order = (
                match.group(2)
            )

            phase = self._phase_from_number(
                channel[-1]
            )

            if unit and "%" in unit:

                parameter = (
                    "current_harmonic_percent"
                )

            elif unit and "A" in unit.upper():

                parameter = (
                    "current_harmonic_rms"
                )

            else:

                parameter = (
                    "current_harmonic"
                )

            return ParameterMapping(
                source_sheet=sheet_name,
                source_column=column,
                parameter=parameter,
                phase=phase,
                connection="current",
                measurement=f"H{harmonic_order}",
                statistic="harmonic",
                unit=unit,
                status="mapped",
                confidence="high",
                notes=(
                    "Current harmonic order identified "
                    "from source column."
                ),
            )

        # -------------------------------------------------------------
        # Apparent-power harmonics
        #
        # Examples:
        #   S1 (VA) H0
        #   S2 (VA) H25
        #   S3 (VA) H50
        #
        # Source sheet:
        #   S (VA) H Harmonic %
        # -------------------------------------------------------------

        match = re.match(
            r"^(S1|S2|S3)\s+\(VA\)\s+H(\d+)$",
            column,
            re.IGNORECASE,
        )

        if match:

            channel = (
                match.group(1).upper()
            )

            harmonic_order = (
                match.group(2)
            )

            phase = self._phase_from_number(
                channel[-1]
            )

            return ParameterMapping(
                source_sheet=sheet_name,
                source_column=column,
                parameter="apparent_power_harmonic",
                phase=phase,
                measurement=f"H{harmonic_order}",
                statistic="harmonic",
                unit=unit,
                status="mapped",
                confidence="high",
                notes=(
                    "Source apparent-power harmonic channel "
                    "retained. Source unit is preserved."
                ),
            )

        return None

    # =================================================================
    # REPORTING
    # =================================================================

    @staticmethod
    def summarize(
        mappings: list[ParameterMapping],
    ) -> dict:

        total = len(mappings)

        status_counts: dict[str, int] = {}

        for mapping in mappings:

            status = mapping.status

            status_counts[status] = (
                status_counts.get(
                    status,
                    0,
                )
                + 1
            )

        return {
            "total_columns": total,
            "status_counts": status_counts,
            "mapped": status_counts.get(
                "mapped",
                0,
            ),
            "unmapped": status_counts.get(
                "unmapped",
                0,
            ),
            "ignored": status_counts.get(
                "ignored",
                0,
            ),
            "structural": status_counts.get(
                "structural",
                0,
            ),
            "unsupported": status_counts.get(
                "unsupported",
                0,
            ),
        }

    @staticmethod
    def summarize_by_sheet(
        mappings: list[ParameterMapping],
    ) -> dict[str, dict]:

        result: dict[str, dict] = {}

        sheets = sorted(
            {
                mapping.source_sheet
                for mapping in mappings
            }
        )

        for sheet_name in sheets:

            sheet_mappings = [
                mapping
                for mapping in mappings
                if mapping.source_sheet == sheet_name
            ]

            result[sheet_name] = (
                ParameterMapper.summarize(
                    sheet_mappings
                )
            )

        return result

    @staticmethod
    def unmapped_columns(
        mappings: list[ParameterMapping],
    ) -> list[ParameterMapping]:

        return [
            mapping
            for mapping in mappings
            if mapping.status == "unmapped"
        ]

    @staticmethod
    def validate_mapping_completeness(
        mappings: list[ParameterMapping],
    ) -> dict:

        summary = ParameterMapper.summarize(
            mappings
        )

        unmapped = (
            ParameterMapper.unmapped_columns(
                mappings
            )
        )

        return {
            "complete": (
                len(unmapped) == 0
            ),
            "total_columns": (
                summary["total_columns"]
            ),
            "mapped": summary["mapped"],
            "structural": summary["structural"],
            "ignored": summary["ignored"],
            "unsupported": summary["unsupported"],
            "unmapped": summary["unmapped"],
            "unmapped_columns": [
                {
                    "sheet": item.source_sheet,
                    "column": item.source_column,
                    "unit": item.unit,
                }
                for item in unmapped
            ],
        }

    # =================================================================
    # JSON EXPORT
    # =================================================================

    @staticmethod
    def save_mapping_report(
        mappings: list[ParameterMapping],
        output_path: Path,
    ) -> None:

        output_path = Path(
            output_path
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        report = {
            "summary": (
                ParameterMapper.summarize(
                    mappings
                )
            ),
            "by_sheet": (
                ParameterMapper.summarize_by_sheet(
                    mappings
                )
            ),
            "completeness": (
                ParameterMapper.validate_mapping_completeness(
                    mappings
                )
            ),
            "mappings": [
                asdict(mapping)
                for mapping in mappings
            ],
        }

        with output_path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                report,
                file,
                indent=2,
                ensure_ascii=False,
            )


# =====================================================================
# CONVENIENCE FUNCTION
# =====================================================================


def map_dataframe(
    sheet_name: str,
    data: pd.DataFrame,
    unit_row: Optional[pd.Series] = None,
) -> list[ParameterMapping]:
    """
    Convenience wrapper for mapping one DataFrame.
    """

    mapper = ParameterMapper()

    return mapper.map_sheet(
        sheet_name=sheet_name,
        data=data,
        unit_row=unit_row,
    )


# =====================================================================
# SELF TEST
# =====================================================================


if __name__ == "__main__":

    mapper = ParameterMapper()

    test_columns = [
        "Date:",
        "Time:",

        "V1-N rms",
        "V2-N rms",
        "V3-N rms",

        "A1 rms",
        "A2 rms",
        "A3 rms",
        "AN rms",

        "Hz",

        "P1 (W)",
        "P2 (W)",
        "P3 (W)",
        "PT (W)",

        "N1 (var)",
        "N2 (var)",
        "N3 (var)",
        "NT (var)",

        "S1 (VA)",
        "S2 (VA)",
        "S3 (VA)",
        "ST (VA)",

        "PF1",
        "PFT",

        "Cos φ1 (DPF)",
        "Tan φ1",

        "V1-N THDf",
        "A1 THDf",

        "Pst1",

        "FHL1",
        "FHL2",
        "FHL3",

        "FK1",
        "FK2",
        "FK3",

        "V1-N H0",
        "V1-N H5",

        "A1 H0",
        "A1 H7",

        "S1 (VA) H0",
        "S2 (VA) H25",
        "S3 (VA) H50",
    ]

    unit_values = {
        "V1-N rms": "V rms",
        "A1 rms": "A rms",

        "P1 (W)": "W",
        "N1 (var)": "var",
        "S1 (VA)": "VA",

        "V1-N THDf": "% f",
        "A1 THDf": "% f",

        "V1-N H0": "% f",
        "A1 H0": "% f",

        "S1 (VA) H0": "% f",
    }

    unit_row = pd.Series(
        {
            column: unit_values.get(
                column
            )
            for column in test_columns
        }
    )

    mappings = mapper.map_sheet(
        sheet_name="TEST",
        columns=test_columns,
        unit_row=unit_row,
    )

    for mapping in mappings:

        print(
            f"{mapping.source_column:25} -> "
            f"{mapping.parameter:35} "
            f"phase={str(mapping.phase):10} "
            f"measurement={str(mapping.measurement):25} "
            f"status={mapping.status}"
        )

    print()
    print(
        json.dumps(
            mapper.summarize(
                mappings
            ),
            indent=2,
        )
    )

    print()
    print(
        json.dumps(
            mapper.validate_mapping_completeness(
                mappings
            ),
            indent=2,
        )
    )