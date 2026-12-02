from __future__ import annotations

"""Generic QA for descriptive time-series analysis artifacts.

This QA layer validates internal consistency of voltage, current and frequency
analysis outputs without applying external engineering limits or inventing
acceptance criteria.
"""

import json
from pathlib import Path
from typing import Any


MODULE_NAME = "basic_analysis_qa"
MODULE_VERSION = "1.0.0"


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def run_basic_analysis_qa(
    *,
    source_file: str | Path,
    analysis_file: str | Path,
    output_path: str | Path,
    analysis_name: str,
) -> dict[str, Any]:
    analysis_path = Path(analysis_file)
    output_path = Path(output_path)

    errors: list[str] = []
    warnings: list[str] = []
    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, detail: str) -> None:
        checks.append({
            "check": name,
            "status": "PASS" if passed else "FAIL",
            "detail": detail,
        })
        if not passed:
            errors.append(detail)

    check(
        "analysis_file_exists",
        analysis_path.exists(),
        f"Analysis artifact exists: {analysis_path}",
    )

    data: dict[str, Any] | None = None
    if analysis_path.exists():
        try:
            data = _load(analysis_path)
        except Exception as exc:
            errors.append(f"Analysis artifact could not be read: {exc}")

    if data is not None:
        series = data.get("series_results")
        check(
            "series_results_present",
            isinstance(series, list) and len(series) > 0,
            f"{analysis_name}: series_results contains "
            f"{len(series) if isinstance(series, list) else 0} records.",
        )

        source_match = (
            not data.get("source_file")
            or Path(str(data["source_file"])).name
            == Path(str(source_file)).name
        )
        check(
            "source_file_traceability",
            source_match,
            f"{analysis_name}: source_file is traceable to the supplied workbook.",
        )

        if isinstance(series, list):
            for index, item in enumerate(series, start=1):
                valid = int(item.get("valid_samples") or 0)
                total = int(item.get("total_samples") or 0)
                missing = int(item.get("missing_samples") or 0)

                check(
                    f"sample_counts_{index}",
                    0 <= valid <= total and missing == total - valid,
                    f"{analysis_name}: sample counts are internally consistent for record {index}.",
                )

                minimum = item.get("minimum")
                maximum = item.get("maximum")
                mean = item.get("mean")

                ordered = (
                    minimum is None
                    or maximum is None
                    or mean is None
                    or float(minimum) <= float(mean) <= float(maximum)
                )
                check(
                    f"statistics_order_{index}",
                    ordered,
                    f"{analysis_name}: minimum <= mean <= maximum for record {index}.",
                )

                if valid > 0:
                    check(
                        f"timestamps_{index}",
                        bool(item.get("first_timestamp"))
                        and bool(item.get("last_timestamp")),
                        f"{analysis_name}: valid record {index} has first/last timestamps.",
                    )

                sampling = item.get("median_sampling_seconds")
                if sampling is not None:
                    check(
                        f"sampling_{index}",
                        float(sampling) >= 0,
                        f"{analysis_name}: sampling interval is non-negative for record {index}.",
                    )

        check(
            "analysis_self_test",
            str(data.get("self_test", {}).get("status", "PASS")).upper()
            not in {"FAIL", "FAILED"},
            f"{analysis_name}: analysis self-test is not failed.",
        )

    result = {
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "analysis_name": analysis_name,
        "source_file": str(source_file),
        "analysis_file": str(analysis_file),
        "checks_total": len(checks),
        "checks_passed": sum(
            1 for item in checks if item["status"] == "PASS"
        ),
        "errors": errors,
        "warnings": warnings,
        "status": "PASS" if not errors else "FAIL",
        "checks": checks,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return result
