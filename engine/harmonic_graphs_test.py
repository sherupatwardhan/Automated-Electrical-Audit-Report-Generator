"""Test voltage and current individual harmonic spectrum graphs with M1.xlsx."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
MODULE_PATH = ROOT / "harmonic_graphs.py"
INPUT_FILE = ROOT / "M1.xlsx"
OUTPUT_DIR = ROOT / "test_harmonic_graphs_output"


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class MinimalNormalizedDataset:
    """Minimal normalized-data adapter for the two harmonic graph functions."""

    def __init__(self, source_file: Path):
        self.source_file = str(source_file)
        self.values = {}
        self._descriptors = []

        self._load_sheet(
            "Vφ N H Harmonic %",
            parameter_prefix="voltage_harmonic",
            normalized_parameter="voltage_harmonic",
            source_prefixes={
                "L1": "V1-N",
                "L2": "V2-N",
                "L3": "V3-N",
            },
        )

        self._load_sheet(
            "A H Harmonic %",
            parameter_prefix="current_harmonic",
            normalized_parameter="current_harmonic",
            source_prefixes={
                "L1": "A1",
                "L2": "A2",
                "L3": "A3",
            },
        )

    def _load_sheet(
        self,
        sheet_name: str,
        parameter_prefix: str,
        normalized_parameter: str,
        source_prefixes: dict[str, str],
    ):
        raw = pd.read_excel(
            INPUT_FILE,
            sheet_name=sheet_name,
            header=None,
        )

        columns = raw.iloc[1].tolist()
        data = raw.iloc[3:].copy()
        data.columns = columns

        timestamps = pd.to_datetime(
            data.iloc[:, 0].astype(str).str.strip()
            + " "
            + data.iloc[:, 1].astype(str).str.strip(),
            format="mixed",
            errors="coerce",
        )

        for phase, prefix in source_prefixes.items():
            for column in columns:
                if not (
                    isinstance(column, str)
                    and column.strip().startswith(prefix + " H")
                ):
                    continue

                order = int(column.strip().split("H")[-1])
                parameter_id = (
                    f"{parameter_prefix}_{phase}_H{order}"
                )

                series = pd.Series(
                    pd.to_numeric(
                        data[column],
                        errors="coerce",
                    ).to_numpy(),
                    index=timestamps,
                    name=parameter_id,
                )

                descriptor = type(
                    "Descriptor",
                    (),
                    {
                        "parameter_id": parameter_id,
                        "normalized_parameter": normalized_parameter,
                        "phase": phase,
                        "measurement": f"H{order}",
                        "unit": "%",
                        "source_sheet": sheet_name,
                        "source_column": column,
                    },
                )()

                self._descriptors.append(descriptor)
                self.values[parameter_id] = series

    def find_parameters(self):
        return list(self._descriptors)


def main():
    module = load_module(
        MODULE_PATH,
        "harmonic_graphs_test_module_v11",
    )

    dataset = MinimalNormalizedDataset(INPUT_FILE)

    voltage = module.generate_individual_voltage_harmonic_spectrum(
        dataset,
        OUTPUT_DIR,
    )
    current = module.generate_individual_current_harmonic_spectrum(
        dataset,
        OUTPUT_DIR,
    )

    assert voltage.overall_status == "PASS", voltage.to_dict()
    assert voltage.graph_count == 1
    assert voltage.generated_graphs[0].phases == ["L1", "L2", "L3"]
    assert voltage.generated_graphs[0].harmonic_orders[0] == 2
    assert voltage.generated_graphs[0].harmonic_orders[-1] == 50

    assert current.overall_status == "PASS", current.to_dict()
    assert current.graph_count == 1
    assert current.generated_graphs[0].phases == ["L1", "L2", "L3"]
    assert current.generated_graphs[0].harmonic_orders[0] == 2
    assert current.generated_graphs[0].harmonic_orders[-1] == 50

    voltage_path = (
        OUTPUT_DIR
        / "voltage_individual_harmonic_spectrum_L1_L2_L3.png"
    )
    current_path = (
        OUTPUT_DIR
        / "current_individual_harmonic_spectrum_L1_L2_L3.png"
    )

    assert voltage_path.exists() and voltage_path.stat().st_size > 0
    assert current_path.exists() and current_path.stat().st_size > 0

    print("HARMONIC GRAPH TEST")
    print("-------------------")
    print(f"Voltage status  : {voltage.overall_status}")
    print(f"Voltage graph   : {voltage_path}")
    print(
        "Voltage orders  : "
        f"H{voltage.generated_graphs[0].harmonic_orders[0]}"
        " to "
        f"H{voltage.generated_graphs[0].harmonic_orders[-1]}"
    )
    print(f"Current status  : {current.overall_status}")
    print(f"Current graph   : {current_path}")
    print(
        "Current orders  : "
        f"H{current.generated_graphs[0].harmonic_orders[0]}"
        " to "
        f"H{current.generated_graphs[0].harmonic_orders[-1]}"
    )


if __name__ == "__main__":
    main()
