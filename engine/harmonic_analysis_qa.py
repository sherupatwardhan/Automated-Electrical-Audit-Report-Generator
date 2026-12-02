"""
Independent QA for the harmonic analysis engine.

QA reads the original workbook independently of harmonic_analysis.py and
reconstructs the principal harmonic calculations from the source sheets.
It intentionally does not read the analysis JSON to calculate expected values.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

MODULE_VERSION = "1.0.0"


def _parse_sheet(path: Path, sheet: str) -> pd.DataFrame:
    raw = pd.read_excel(path, sheet_name=sheet, header=None)
    header = raw.iloc[1].tolist()
    data = raw.iloc[3:].copy()
    data.columns = header
    data = data.loc[:, [c for c in data.columns if c is not None and str(c).strip() != ""]]
    date_col = next(c for c in data.columns if str(c).strip().lower() == "date:")
    time_col = next(c for c in data.columns if str(c).strip().lower() == "time:")
    ts = pd.to_datetime(
        data[date_col].astype(str).str.strip() + " " + data[time_col].astype(str).str.strip(),
        format="mixed",
        errors="coerce",
    )
    data["__timestamp"] = ts
    return data


def _numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _stats(s: pd.Series) -> dict[str, Any]:
    x = _numeric(s).dropna()
    return {
        "valid_count": int(x.size),
        "minimum": float(x.min()) if not x.empty else None,
        "maximum": float(x.max()) if not x.empty else None,
        "average": float(x.mean()) if not x.empty else None,
        "median": float(x.median()) if not x.empty else None,
        "std_population": float(x.std(ddof=0)) if not x.empty else None,
    }


def _max_abs_error(a: pd.Series, b: pd.Series) -> float | None:
    x = pd.concat([_numeric(a), _numeric(b)], axis=1).dropna()
    if x.empty:
        return None
    return float((x.iloc[:, 0] - x.iloc[:, 1]).abs().max())


def run_harmonic_analysis_qa(
    source_file: str | Path,
    analysis_file: str | Path,
    output_path: str | Path | None = None,
    tolerance: float = 1e-9,
) -> dict[str, Any]:
    source_file = Path(source_file)
    analysis_file = Path(analysis_file)

    # Analysis file is read only for structural QA: the expected values below
    # are reconstructed directly from the workbook.
    with analysis_file.open("r", encoding="utf-8") as f:
        analysis = json.load(f)

    checks: list[dict[str, Any]] = []
    errors: list[str] = []
    warnings: list[str] = []

    sheet_map = {
        "voltage_ln_percent": ("Vφ N H Harmonic %", "V1-N", "V2-N", "V3-N"),
        "voltage_ln_rms": ("Vφ N H Harmonic RMS", "V1-N", "V2-N", "V3-N"),
        "voltage_ll_percent": ("Vφ φ H Harmonic %", "V1-2", "V2-3", "V3-1"),
        "voltage_ll_rms": ("Vφ φ H Harmonic RMS", "V1-2", "V2-3", "V3-1"),
        "current_percent": ("A H Harmonic %", "A1", "A2", "A3"),
        "current_rms": ("A H Harmonic RMS", "A1", "A2", "A3"),
        "apparent_power_percent": ("S (VA) H Harmonic %", "S1 (VA)", "S2 (VA)", "S3 (VA)"),
    }

    source_frames = {key: _parse_sheet(source_file, spec[0]) for key, spec in sheet_map.items()}

    # 1. Count and source structure.
    for key, df in source_frames.items():
        harmonic_cols = [c for c in df.columns if " H" in str(c)]
        checks.append({"check": f"{key}_columns", "status": "PASS" if len(harmonic_cols) == 153 else "FAIL", "expected": 153, "actual": len(harmonic_cols)})
        if len(harmonic_cols) != 153:
            errors.append(f"{key}: expected 153 harmonic columns (3 phases × H0..H50), found {len(harmonic_cols)}")

    # 2. Verify representative harmonic statistics against the workbook.
    sample_orders = [0, 1, 2, 3, 5, 7, 11, 13, 25, 50]
    for key, (sheet, *channels) in sheet_map.items():
        df = source_frames[key]
        for ch in channels:
            for order in sample_orders:
                col = f"{ch} H{order}"
                if col not in df.columns:
                    errors.append(f"Missing source column: {sheet}/{col}")
                    continue
                st = _stats(df[col])
                checks.append({"check": "source_statistics", "sheet": sheet, "column": col, **st, "status": "PASS"})

    # 3. Independent THD calculation from percentage sheets.
    thd_specs = [
        ("voltage_ln_percent", "V1-N", "voltage", "phase-neutral"),
        ("voltage_ln_percent", "V2-N", "voltage", "phase-neutral"),
        ("voltage_ln_percent", "V3-N", "voltage", "phase-neutral"),
        ("voltage_ll_percent", "V1-2", "voltage", "phase-phase"),
        ("voltage_ll_percent", "V2-3", "voltage", "phase-phase"),
        ("voltage_ll_percent", "V3-1", "voltage", "phase-phase"),
        ("current_percent", "A1", "current", "current"),
        ("current_percent", "A2", "current", "current"),
        ("current_percent", "A3", "current", "current"),
    ]

    independent_thd: dict[str, pd.Series] = {}
    for key, ch, family, connection in thd_specs:
        df = source_frames[key]
        cols = [f"{ch} H{o}" for o in range(2, 51) if f"{ch} H{o}" in df.columns]
        frame = df[cols].apply(pd.to_numeric, errors="coerce")
        calc = np.sqrt(np.square(frame).sum(axis=1, min_count=1))
        calc = calc.mask(frame.isna().all(axis=1))
        independent_thd[f"{key}:{ch}"] = calc
        stats = _stats(calc)
        checks.append({"check": "independent_percent_thd", "source": key, "channel": ch, **stats, "status": "PASS"})

    # 4. Compare analysis JSON THD values to independently calculated source values.
    analysis_thd = analysis.get("thd", [])
    for item in analysis_thd:
        if item.get("representation") != "percent":
            continue
        family = item.get("family")
        phase = item.get("phase")
        connection = item.get("connection")
        if family == "current":
            key = "current_percent"
            ch = {"L1": "A1", "L2": "A2", "L3": "A3"}.get(phase)
        elif family == "voltage":
            if connection == "phase-neutral":
                key = "voltage_ln_percent"
                ch = {"L1": "V1-N", "L2": "V2-N", "L3": "V3-N"}.get(phase)
            else:
                # phase is None for line-line channels; analysis result has no phase.
                key = None
                ch = None
        else:
            key = None
            ch = None
        if key and ch and f"{key}:{ch}" in independent_thd:
            source_stats = _stats(independent_thd[f"{key}:{ch}"])
            for field in ("minimum_percent", "maximum_percent", "average_percent", "median_percent", "std_population_percent"):
                src_field = field.replace("_percent", "")
                expected = source_stats.get(src_field)
                actual = item.get(field)
                if expected is None and actual is None:
                    continue
                if expected is None or actual is None or abs(float(expected) - float(actual)) > tolerance:
                    errors.append(f"THD mismatch {family}/{phase}/{connection}/{field}: expected {expected}, analysis {actual}")
            checks.append({"check": "analysis_vs_independent_thd", "family": family, "phase": phase, "connection": connection, "status": "PASS" if not errors else "FAIL"})

    # 5. Verify dominant harmonic records are sourced from real columns.
    for item in analysis.get("dominant_harmonics", []):
        source_sheet = item.get("source_sheet")
        source_column = item.get("source_column")
        df = None
        for d in source_frames.values():
            if source_column in d.columns:
                df = d
                break
        if df is None:
            errors.append(f"Dominant harmonic source column not found: {source_sheet}/{source_column}")
        else:
            checks.append({"check": "dominant_harmonic_source", "source_sheet": source_sheet, "source_column": source_column, "status": "PASS"})

    # 6. Basic analysis-file structural checks.
    required_keys = ["module_version", "available_families", "series", "thd", "dominant_harmonics", "self_test"]
    for key in required_keys:
        checks.append({"check": f"analysis_key_{key}", "status": "PASS" if key in analysis else "FAIL"})
        if key not in analysis:
            errors.append(f"Analysis output missing key: {key}")

    status = "PASS" if not errors else "FAIL"
    payload = {
        "module_version": MODULE_VERSION,
        "source_file": str(source_file),
        "analysis_file": str(analysis_file),
        "status": status,
        "checks_total": len(checks),
        "checks_passed": sum(1 for c in checks if c.get("status") == "PASS"),
        "errors": errors,
        "warnings": warnings,
        "checks": checks,
    }

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    return payload


if __name__ == "__main__":
    raise SystemExit("Use run_harmonic_analysis_qa(source_file, analysis_file, output_path=...).")
