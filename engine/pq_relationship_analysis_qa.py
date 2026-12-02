from __future__ import annotations

"""
Independent QA for P-Q-S-PF relationship analysis.

This module independently reads the original analyser workbook and
reconstructs the principal relationship checks from the source columns.
It does not call the production relationship-analysis calculations.
"""

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Optional
import json
import math

import numpy as np
import pandas as pd


MODULE_NAME = "pq_relationship_analysis_qa"
MODULE_VERSION = "1.0.0"

PHASES = ("L1", "L2", "L3", "total")
SOURCE_PHASE = {
    "L1": "1",
    "L2": "2",
    "L3": "3",
    "total": "T",
}


@dataclass
class RelationshipQAResult:
    phase: str
    status: str
    sample_count: int
    checks: dict[str, Any]
    errors: list[str]
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PQRelationshipAnalysisQA:
    module: str
    module_version: str
    phase_count: int
    checked_phase_count: int
    passed_phase_count: int
    failed_phase_count: int
    warning_phase_count: int
    overall_status: str
    results: list[RelationshipQAResult]
    errors: list[str]
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


def _round(value: Any, digits: int = 8) -> Optional[float]:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x):
        return None
    return round(x, digits)


def _read_recording(source_file: Path) -> pd.DataFrame:
    raw = pd.read_excel(
        source_file,
        sheet_name="Recording",
        header=1,
    )

    timestamps = pd.to_datetime(
        raw["Date:"].astype(str).str.strip()
        + " "
        + raw["Time:"].astype(str).str.strip(),
        format="mixed",
        errors="coerce",
    )

    raw["__timestamp"] = timestamps
    raw = raw.loc[raw["__timestamp"].notna()].copy()
    raw = raw.set_index("__timestamp")
    return raw


def _col(prefix: str, phase: str, unit: str) -> str:
    return f"{prefix}{SOURCE_PHASE[phase]} ({unit})"


def _pf_col(phase: str) -> str:
    return f"PF{SOURCE_PHASE[phase]}"


def _dpf_col(phase: str) -> str:
    return f"Cos φ{SOURCE_PHASE[phase]} (DPF)"


def _series(df: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(df[column], errors="coerce")


def _pearson(x: pd.Series, y: pd.Series) -> Optional[float]:
    pair = pd.concat([x, y], axis=1).dropna()
    if len(pair) < 2:
        return None
    if pair.iloc[:, 0].nunique() < 2 or pair.iloc[:, 1].nunique() < 2:
        return None
    return _round(pair.iloc[:, 0].corr(pair.iloc[:, 1]))


def _check_phase(df: pd.DataFrame, phase: str, analysis_phase: dict[str, Any]) -> RelationshipQAResult:
    errors: list[str] = []
    warnings: list[str] = []
    checks: dict[str, Any] = {}

    p_col = _col("P", phase, "W")
    q_col = _col("N", phase, "var")
    s_col = _col("S", phase, "VA")
    pf_col = _pf_col(phase)
    dpf_col = _dpf_col(phase)

    required = [p_col, q_col, s_col, pf_col, dpf_col]
    missing = [c for c in required if c not in df.columns]

    if missing:
        return RelationshipQAResult(
            phase=phase,
            status="FAIL",
            sample_count=0,
            checks={"source_columns": "FAIL"},
            errors=[f"Missing source columns: {missing}"],
            warnings=[],
        )

    p = _series(df, p_col) / 1000.0
    q = _series(df, q_col) / 1000.0
    s = _series(df, s_col) / 1000.0
    pf = _series(df, pf_col)
    dpf = _series(df, dpf_col)

    pair = pd.concat([p, q, s], axis=1).dropna()
    pair.columns = ["P", "Q", "S"]

    if pair.empty:
        errors.append("No valid coincident P-Q-S samples.")
    else:
        calculated_s = np.sqrt(pair["P"] ** 2 + pair["Q"] ** 2)
        absolute_error = (pair["S"] - calculated_s).abs()
        relative_error = (
            absolute_error
            / calculated_s.replace(0, np.nan)
            * 100.0
        ).dropna()

        expected_reconciliation = analysis_phase["reconciliation"]
        comparisons = {
            "sample_count": len(pair),
            "mean_absolute_error_kVA": _round(absolute_error.mean()),
            "max_absolute_error_kVA": _round(absolute_error.max()),
            "mean_absolute_relative_error_percent": _round(relative_error.mean()),
            "max_absolute_relative_error_percent": _round(relative_error.max()),
        }

        for key, expected in comparisons.items():
            actual = expected_reconciliation.get(key)
            if actual != expected:
                errors.append(
                    f"{phase}: reconciliation {key} mismatch: "
                    f"analysis={actual!r}, source={expected!r}"
                )

        checks["p_q_s_reconciliation"] = "PASS" if not errors else "FAIL"
        checks["p_q_s_reconciliation_values"] = comparisons

    calculated_pf = (
        p.abs() / s.abs()
    ).replace([np.inf, -np.inf], np.nan)
    pf_pair = pd.concat([calculated_pf, pf], axis=1).dropna()
    pf_pair.columns = ["calculated_pf", "measured_pf"]

    expected_metrics = {
        metric["name"]: metric
        for metric in analysis_phase.get("metrics", [])
    }

    if not pf_pair.empty:
        difference = (
            pf_pair["calculated_pf"]
            - pf_pair["measured_pf"]
        ).abs()

        checks["pf_consistency"] = "PASS"

        for name, value in {
            "Measured PF vs |P|/S mean absolute difference": _round(difference.mean()),
            "Measured PF vs |P|/S maximum absolute difference": _round(difference.max()),
        }.items():
            expected = expected_metrics.get(name, {}).get("value")
            if expected != value:
                errors.append(
                    f"{phase}: {name} mismatch: "
                    f"analysis={expected!r}, source={value!r}"
                )
    else:
        warnings.append("Insufficient coincident PF and P/S data for PF consistency check.")

    correlation_pairs = [
        ("PF vs kW", pf, p),
        ("PF vs kVA", pf, s),
        ("kVAR vs kW", q, p),
        ("kVAR vs kVA", q, s),
        ("kW vs kVA", p, s),
        ("PF vs DPF", pf, dpf),
    ]

    for name, a, b in correlation_pairs:
        expected = expected_metrics.get(name, {}).get("value")
        actual = _pearson(a, b)
        if expected != actual:
            errors.append(
                f"{phase}: {name} mismatch: "
                f"analysis={expected!r}, source={actual!r}"
            )

    q_share = (
        q.abs() / s.abs()
    ).replace([np.inf, -np.inf], np.nan).dropna() * 100.0

    for name, actual in {
        "Reactive-power share |Q|/S mean": _round(q_share.mean()) if not q_share.empty else None,
        "Reactive-power share |Q|/S maximum": _round(q_share.max()) if not q_share.empty else None,
    }.items():
        expected = expected_metrics.get(name, {}).get("value")
        if expected != actual:
            errors.append(
                f"{phase}: {name} mismatch: "
                f"analysis={expected!r}, source={actual!r}"
            )

    sample_count = int(
        pd.concat([p, q, s, pf, dpf], axis=1)
        .dropna(how="all")
        .shape[0]
    )

    status = "FAIL" if errors else "PASS"

    return RelationshipQAResult(
        phase=phase,
        status=status,
        sample_count=sample_count,
        checks=checks,
        errors=errors,
        warnings=warnings,
    )


def run_pq_relationship_analysis_qa(
    source_file: Path | str,
    analysis_file: Path | str,
    output_path: Optional[Path | str] = None,
) -> PQRelationshipAnalysisQA:
    source_file = Path(source_file)
    analysis_file = Path(analysis_file)

    payload = json.loads(
        analysis_file.read_text(encoding="utf-8")
    )

    analysis_phases = {
        phase["phase"]: phase
        for phase in payload.get("phases", [])
    }

    df = _read_recording(source_file)

    results = []
    for phase in PHASES:
        if phase not in analysis_phases:
            continue
        results.append(
            _check_phase(
                df,
                phase,
                analysis_phases[phase],
            )
        )

    errors = [e for r in results for e in r.errors]
    warnings = [w for r in results for w in r.warnings]
    passed = sum(r.status == "PASS" for r in results)
    failed = sum(r.status == "FAIL" for r in results)

    qa = PQRelationshipAnalysisQA(
        module=MODULE_NAME,
        module_version=MODULE_VERSION,
        phase_count=len(analysis_phases),
        checked_phase_count=len(results),
        passed_phase_count=passed,
        failed_phase_count=failed,
        warning_phase_count=sum(bool(r.warnings) for r in results),
        overall_status="PASS" if failed == 0 else "FAIL",
        results=results,
        errors=errors,
        warnings=warnings,
    )

    if output_path is not None:
        qa.save(output_path)

    return qa


if __name__ == "__main__":
    raise SystemExit(
        "This module is library code. Run it through main.py."
    )
