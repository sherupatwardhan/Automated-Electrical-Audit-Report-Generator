from __future__ import annotations

"""
M1 GRAPH ENGINE TEST

Builds a lightweight normalized-dataset adapter from the real M1 workbook,
runs the production graph engine, then runs independent graph QA.

This test intentionally uses the real workbook rather than synthetic
electrical measurements.
"""

from dataclasses import dataclass
from pathlib import Path
import json
import sys
import importlib.util

import pandas as pd


ROOT = Path(__file__).resolve().parent
WORKBOOK = ROOT.parent / "input" / "M1.xlsx"
OUTPUT = ROOT / "graph_test_output"

sys.path.insert(0, str(ROOT))


@dataclass
class Descriptor:
    parameter_id: str
    source_file: str
    source_sheet: str
    source_column: str
    original_parameter: str
    normalized_parameter: str
    phase: str | None = None
    connection: str | None = None
    measurement: str | None = None
    statistic: str | None = None
    unit: str | None = None
    status: str = "measured"
    confidence: str = "high"
    data_quality_status: str = "valid"


class WorkbookDataset:
    def __init__(self, workbook: Path):
        self.source_file = str(workbook)
        self.parameters = {}
        self.values = {}

        xls = pd.ExcelFile(workbook)

        for sheet in xls.sheet_names:
            if sheet == "Config Info":
                continue

            df = pd.read_excel(
                workbook,
                sheet_name=sheet,
                header=1,
            )

            date_col = next(
                (
                    c for c in df.columns
                    if str(c).strip().lower() == "date"
                ),
                None,
            )
            time_col = next(
                (
                    c for c in df.columns
                    if str(c).strip().lower() == "time"
                ),
                None,
            )

            if date_col is None or time_col is None:
                continue

            timestamps = pd.to_datetime(
                df[date_col].astype(str).str.strip()
                + " "
                + df[time_col].astype(str).str.strip(),
                format="mixed",
                errors="coerce",
            )

            for column in df.columns:
                column_text = str(column).strip()

                if not column_text or column_text in {
                    "Date", "Time", "Date/Time"
                }:
                    continue

                normalized = self._map(column_text)

                if normalized is None:
                    continue

                parameter, phase, connection, measurement, unit = normalized

                parameter_id = (
                    f"{sheet}__{column_text}"
                    .replace(" ", "_")
                )

                descriptor = Descriptor(
                    parameter_id=parameter_id,
                    source_file=str(WORKBOOK),
                    source_sheet=sheet,
                    source_column=column_text,
                    original_parameter=column_text,
                    normalized_parameter=parameter,
                    phase=phase,
                    connection=connection,
                    measurement=measurement,
                    unit=unit,
                )

                series = pd.Series(
                    pd.to_numeric(
                        df[column],
                        errors="coerce",
                    ).to_numpy(),
                    index=timestamps,
                    name=parameter_id,
                )

                self.parameters[parameter_id] = descriptor
                self.values[parameter_id] = series

    @staticmethod
    def _phase(number: str) -> str:
        return {"1": "L1", "2": "L2", "3": "L3"}[number]

    @classmethod
    def _map(cls, column: str):
        import re

        m = re.match(
            r"^(V[123])-(N|[123])\\s+rms$",
            column,
            re.I,
        )
        if m:
            phase = cls._phase(m.group(1)[-1]) if m.group(2).upper() == "N" else None
            connection = "phase-neutral" if m.group(2).upper() == "N" else "phase-phase"
            return "voltage_rms", phase, connection, "rms", "V rms"

        m = re.match(r"^(A1|A2|A3|AN)\\s+rms$", column, re.I)
        if m:
            channel = m.group(1).upper()
            phase = "neutral" if channel == "AN" else cls._phase(channel[-1])
            return "current_rms", phase, "current_channel", "rms", "A rms"

        if column == "Hz":
            return "frequency", None, None, "frequency", "Hz"

        m = re.match(r"^P(1|2|3|T)\\s+\\(W\\)$", column, re.I)
        if m:
            phase = "total" if m.group(1).upper() == "T" else cls._phase(m.group(1))
            return "active_power", phase, None, None, "W"

        m = re.match(r"^N(1|2|3|T)\\s+\\(var\\)$", column, re.I)
        if m:
            phase = "total" if m.group(1).upper() == "T" else cls._phase(m.group(1))
            return "reactive_power", phase, None, None, "var"

        m = re.match(r"^S(1|2|3|T)\\s+\\(VA\\)$", column, re.I)
        if m:
            phase = "total" if m.group(1).upper() == "T" else cls._phase(m.group(1))
            return "apparent_power", phase, None, None, "VA"

        m = re.match(r"^PF(1|2|3|T)$", column, re.I)
        if m:
            phase = "total" if m.group(1).upper() == "T" else cls._phase(m.group(1))
            return "power_factor", phase, None, None, None

        m = re.match(r"^Cos\\s+φ(1|2|3|T)\\s+\\(DPF\\)$", column, re.I)
        if m:
            phase = "total" if m.group(1).upper() == "T" else cls._phase(m.group(1))
            return "displacement_power_factor", phase, None, None, None

        m = re.match(r"^Tan\\s+φ(1|2|3|T)$", column, re.I)
        if m:
            phase = "total" if m.group(1).upper() == "T" else cls._phase(m.group(1))
            return "tan_phi", phase, None, None, None

        m = re.match(
            r"^(V1-N|V2-N|V3-N|V1-2|V2-3|V3-1|A1|A2|A3)\\s+THDf$",
            column,
            re.I,
        )
        if m:
            channel = m.group(1).upper()
            if channel.startswith("A"):
                return "current_thd", cls._phase(channel[-1]), "current", "THD", "%"

            if "-N" in channel:
                return "voltage_thd", cls._phase(channel[1]), "phase-neutral", "THD", "%"

            return "voltage_thd", None, "phase-phase", "THD", "%"

        return None

    def find_parameters(self, parameter=None, phase=None,
                         connection=None, measurement=None,
                         statistic=None):
        result = []
        for descriptor in self.parameters.values():
            if parameter is not None and descriptor.normalized_parameter != parameter:
                continue
            if phase is not None and descriptor.phase != phase:
                continue
            if connection is not None and descriptor.connection != connection:
                continue
            if measurement is not None and descriptor.measurement != measurement:
                continue
            if statistic is not None and descriptor.statistic != statistic:
                continue
            result.append(descriptor)
        return result

    def get_series(self, parameter, phase=None, connection=None,
                   measurement=None, statistic=None, unit=None):
        matches = self.find_parameters(
            parameter=parameter,
            phase=phase,
            connection=connection,
            measurement=measurement,
            statistic=statistic,
        )
        if unit is not None:
            matches = [d for d in matches if d.unit == unit]

        if len(matches) != 1:
            return None

        return self.values[matches[0].parameter_id].copy()


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to create an import specification for {path}")

    module = importlib.util.module_from_spec(spec)

    # dataclasses (and other module introspection) expect the module to be
    # registered under its import name while exec_module() executes it.
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise

    return module


def main():
    graph_engine = load_module(
        ROOT / "graph_engine.py",
        "graph_engine",
    )
    graph_qa = load_module(
        ROOT / "graph_engine_qa.py",
        "graph_engine_qa",
    )

    dataset = WorkbookDataset(WORKBOOK)

    result = graph_engine.run_graph_generation(
        dataset,
        OUTPUT,
    )

    qa = graph_qa.run_graph_engine_qa(
        source_file=WORKBOOK,
        manifest_file=OUTPUT / "graph_manifest.json",
        output_path=OUTPUT / "graph_engine_qa.json",
    )

    summary = {
        "graph_generation_status": result.overall_status,
        "graphs_generated": result.graph_count,
        "graphs_skipped": len(result.skipped_graphs),
        "graph_qa_status": qa.overall_status,
        "qa_checked": qa.checked_graph_count,
        "qa_passed": qa.passed_graph_count,
        "qa_failed": qa.failed_graph_count,
        "qa_warnings": qa.warning_graph_count,
        "qa_errors": qa.errors,
    }

    (OUTPUT / "test_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("=" * 72)
    print("M1 GRAPH ENGINE TEST")
    print("=" * 72)
    print(f"Graph generation : {result.overall_status}")
    print(f"Graphs generated : {result.graph_count}")
    print(f"Graphs skipped   : {len(result.skipped_graphs)}")
    print(f"Graph QA         : {qa.overall_status}")
    print(f"QA checked       : {qa.checked_graph_count}")
    print(f"QA passed        : {qa.passed_graph_count}")
    print(f"QA failed        : {qa.failed_graph_count}")
    print(f"QA warnings      : {qa.warning_graph_count}")
    print("=" * 72)

    if result.overall_status != "PASS" or qa.overall_status != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
