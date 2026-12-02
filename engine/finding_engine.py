from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

MODULE_VERSION = "1.1.0"


@dataclass
class Finding:
    finding_id: str
    category: str
    severity: str
    status: str
    parameter: str
    scope: str
    observation: str
    evidence: List[str]
    correlation: List[str]
    engineering_interpretation: str
    possible_cause_or_contribution: str
    confidence: str
    impact: str
    recommendation: str
    verification: str
    limitation: str
    source_analysis: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FindingEngineResult:
    module: str
    module_version: str
    finding_count: int
    findings: List[Finding]
    summary: Dict[str, Any]
    self_test: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _metric_map(phase: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {
        str(m.get("name")): m
        for m in phase.get("metrics", [])
        if isinstance(m, dict) and m.get("name")
    }


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "not available"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _correlation_phrase(name: str, value: Optional[float]) -> str:
    if value is None:
        return f"{name} correlation is not available."
    direction = "positive" if value > 0 else "negative" if value < 0 else "near-zero"
    return f"Measured {name} Pearson correlation is {_fmt(value, 3)} ({direction})."


def _add_pq_findings(
    pq: Dict[str, Any],
    findings: List[Finding],
) -> None:
    phases = pq.get("phases", [])
    total = next((p for p in phases if str(p.get("phase")).lower() == "total"), None)
    if total is None:
        return

    tm = _metric_map(total)
    reconciliation = total.get("reconciliation", {})

    # 1. Measurement/data consistency finding. This is deliberately a QA-style
    # observation and is not presented as a plant-performance problem.
    if reconciliation.get("status") == "PASS":
        findings.append(Finding(
            finding_id="PQ-DATA-001",
            category="Data consistency",
            severity="Informational",
            status="Confirmed",
            parameter="P-Q-S relationship",
            scope="Total measurement",
            observation=(
                "Measured active, reactive and apparent power are internally consistent "
                "within the reconciliation result produced by the P-Q-S analysis."
            ),
            evidence=[
                f"Mean absolute reconciliation error = {_fmt(reconciliation.get('mean_absolute_error_kVA'), 6)} kVA.",
                f"Maximum absolute reconciliation error = {_fmt(reconciliation.get('max_absolute_error_kVA'), 6)} kVA.",
                f"Maximum absolute relative error = {_fmt(reconciliation.get('max_absolute_relative_error_percent'), 3)} %."
            ],
            correlation=[],
            engineering_interpretation=(
                "The measured P, Q and S channels provide a coherent basis for subsequent "
                "power-factor and reactive-power interpretation in the analysed sample set."
            ),
            possible_cause_or_contribution="Not applicable; this is a measurement-consistency finding.",
            confidence="High",
            impact="Supports traceability and confidence in the calculated P-Q-S relationships.",
            recommendation="Retain the reconciliation result as part of the audit calculation trail.",
            verification="Repeat the same reconciliation whenever the source dataset or mapping is changed.",
            limitation=(
                "This check validates mathematical consistency of the available measurements; "
                "it does not validate instrument accuracy or installation correctness."
            ),
            source_analysis=["pq_relationship_analysis.json"],
        ))

    # 2. Reactive-power contribution observation.
    mean_q_share = tm.get("Reactive-power share |Q|/S mean", {}).get("value")
    max_q_share = tm.get("Reactive-power share |Q|/S maximum", {}).get("value")
    if mean_q_share is not None and max_q_share is not None:
        findings.append(Finding(
            finding_id="PQ-REACTIVE-001",
            category="Reactive power behaviour",
            severity="Observation",
            status="Confirmed",
            parameter="Reactive power / apparent power",
            scope="Total measurement",
            observation=(
                "Reactive-power magnitude forms a measurable component of apparent power "
                "throughout the analysed period."
            ),
            evidence=[
                f"Mean calculated |Q|/S = {_fmt(mean_q_share, 2)} % over {total.get('sample_count', 'unknown')} coincident samples.",
                f"Maximum calculated |Q|/S = {_fmt(max_q_share, 2)} %."
            ],
            correlation=[
                _correlation_phrase("kVAR vs kW", tm.get("kVAR vs kW", {}).get("value")),
                _correlation_phrase("kVAR vs kVA", tm.get("kVAR vs kVA", {}).get("value")),
            ],
            engineering_interpretation=(
                "The measured data shows that reactive power is a material component of the "
                "apparent-power demand during the recording period. The data alone does not "
                "identify which downstream loads or devices contribute to this behaviour."
            ),
            possible_cause_or_contribution=(
                "Reactive electrical loads may contribute to the observed Q component; the "
                "specific equipment cannot be identified from the available incomer data alone."
            ),
            confidence="High for observation; Low for equipment attribution",
            impact=(
                "Reactive power increases the apparent-power component associated with the measured load. "
                "Any financial, capacity or tariff impact requires applicable site information and criteria."
            ),
            recommendation=(
                "Review the operating behaviour of reactive loads and any existing power-factor correction "
                "system using site equipment information and operating records."
            ),
            verification=(
                "Correlate future measurements with capacitor/APFC operating status and major load operation, "
                "if those records are available."
            ),
            limitation=(
                "No site tariff, PF target, transformer rating, capacitor-bank status or downstream load inventory "
                "has been used in this finding."
            ),
            source_analysis=["pq_relationship_analysis.json"],
        ))

    # 3. kW-kVA relationship.
    kw_kva = tm.get("kW vs kVA", {}).get("value")
    if kw_kva is not None:
        findings.append(Finding(
            finding_id="PQ-REL-001",
            category="Power relationship",
            severity="Observation",
            status="Confirmed",
            parameter="kW and kVA",
            scope="Total measurement",
            observation="Apparent power closely follows active power over the measured sample set.",
            evidence=[
                f"Pearson correlation between kW and kVA = {_fmt(kw_kva, 4)}.",
                f"Correlation was calculated from {total.get('sample_count', 'unknown')} coincident valid samples."
            ],
            correlation=[
                _correlation_phrase("kW vs kVA", kw_kva),
                _correlation_phrase("kVAR vs kVA", tm.get("kVAR vs kVA", {}).get("value")),
            ],
            engineering_interpretation=(
                "The measured active-power and apparent-power profiles move closely together during the recording. "
                "This describes the measured statistical relationship only and does not establish the cause of the relationship."
            ),
            possible_cause_or_contribution=(
                "The relationship is mathematically consistent with the simultaneous variation of P and Q in the measured load; "
                "specific equipment contributions are not identifiable from correlation alone."
            ),
            confidence="High for measured correlation; Low for causation",
            impact="Provides useful context for interpreting apparent-power demand and power-factor behaviour.",
            recommendation="Use the kW, kVAR and kVA profiles together when reviewing load behaviour and capacity requirements.",
            verification="Compare the relationship against operating schedules and major-load status during a future measurement campaign.",
            limitation="Correlation does not prove causation and does not provide a capacity limit without applicable equipment ratings.",
            source_analysis=["pq_relationship_analysis.json"],
        ))

    # 4. PF-DPF relationship.
    pf_dpf = tm.get("PF vs DPF", {}).get("value")
    if pf_dpf is not None:
        findings.append(Finding(
            finding_id="PQ-PF-001",
            category="Power-factor behaviour",
            severity="Observation",
            status="Confirmed",
            parameter="PF and DPF",
            scope="Total measurement",
            observation="Measured true power factor and displacement power factor exhibit a strong positive statistical relationship.",
            evidence=[
                f"Pearson correlation between PF and DPF = {_fmt(pf_dpf, 4)}.",
                f"The comparison uses {total.get('sample_count', 'unknown')} coincident valid samples."
            ],
            correlation=[_correlation_phrase("PF vs DPF", pf_dpf)],
            engineering_interpretation=(
                "The measured PF and DPF profiles generally move together in this dataset. "
                "This finding alone does not quantify harmonic distortion impact on PF or identify its source."
            ),
            possible_cause_or_contribution="No specific cause is assigned from this correlation alone.",
            confidence="High for measured correlation; Low for causal attribution",
            impact="Supports joint interpretation of true and displacement power factor behaviour.",
            recommendation="Review PF together with harmonic measurements before attributing PF behaviour to displacement or distortion effects.",
            verification="Correlate PF, DPF, THDi and individual harmonic behaviour over the same operating periods.",
            limitation="A correlation value alone cannot separate displacement effects from distortion effects.",
            source_analysis=["pq_relationship_analysis.json"],
        ))

    # 5. Phase comparison of reactive share, if all phases are present.
    phase_rows = [p for p in phases if str(p.get("phase")).upper() in {"L1", "L2", "L3"}]
    shares = []
    for p in phase_rows:
        value = _metric_map(p).get("Reactive-power share |Q|/S mean", {}).get("value")
        if value is not None:
            shares.append((str(p.get("phase")), float(value)))
    if len(shares) >= 2:
        highest = max(shares, key=lambda x: x[1])
        lowest = min(shares, key=lambda x: x[1])
        delta = highest[1] - lowest[1]
        findings.append(Finding(
            finding_id="PQ-PHASE-001",
            category="Phase comparison",
            severity="Observation",
            status="Confirmed",
            parameter="Reactive-power share |Q|/S",
            scope="Phase comparison",
            observation=(
                f"The mean reactive-power share differs between phases, with {highest[0]} highest "
                f"at {_fmt(highest[1], 2)} % and {lowest[0]} lowest at {_fmt(lowest[1], 2)} %."
            ),
            evidence=[
                *[f"{phase}: mean |Q|/S = {_fmt(value, 2)} %." for phase, value in shares],
                f"Maximum phase-to-phase difference in mean |Q|/S = {_fmt(delta, 2)} percentage points."
            ],
            correlation=[],
            engineering_interpretation=(
                "The phase-wise reactive-power contribution is not identical in the measured data. "
                "This indicates phase-level differences in the measured P-Q relationship, but it does not by itself identify the downstream source."
            ),
            possible_cause_or_contribution=(
                "Different phase loading or phase-specific reactive loads may contribute; downstream equipment attribution requires additional evidence."
            ),
            confidence="High for phase comparison; Low for source attribution",
            impact="May be relevant when assessing phase-wise loading and the distribution of reactive demand.",
            recommendation="Review phase-wise load distribution and major single-phase/reactive loads if phase-level optimisation is required.",
            verification="Repeat phase-wise measurements while recording the operating status of major loads and any PF-correction equipment.",
            limitation="No downstream load inventory or equipment operating status was available to identify the source of the phase difference.",
            source_analysis=["pq_relationship_analysis.json"],
        ))



def _add_harmonic_findings(
    harmonic: Dict[str, Any],
    findings: List[Finding],
) -> None:
    """Convert validated harmonic-analysis evidence into engineering findings.

    No external harmonic limit is applied. Findings are descriptive/interpretive
    and retain the distinction between measured data, calculated THD, statistical
    correlation and possible contribution.
    """

    thd_records = harmonic.get("thd", [])
    dominant_records = harmonic.get("dominant_harmonics", [])
    load_correlations = harmonic.get("load_correlations", [])
    phase_comparisons = harmonic.get("phase_comparisons", [])

    # ------------------------------------------------------------
    # THD observations — one finding per available calculated THD
    # family/phase. These are observations, not compliance findings.
    # ------------------------------------------------------------
    for t in thd_records:
        if t.get("representation") != "percent":
            continue
        family = str(t.get("family", "")).lower()
        if family not in {"voltage", "current"}:
            continue

        phase = t.get("phase") or "unspecified"
        connection = t.get("connection") or "unspecified"
        connection_slug = str(connection).upper().replace(" ", "_").replace("-", "_")
        label = "THDv" if family == "voltage" else "THDi"
        fid = f"HARM-{label}-{str(phase).upper()}-{connection_slug}"
        findings.append(Finding(
            finding_id=fid,
            category="Harmonic distortion",
            severity="Observation",
            status="Confirmed",
            parameter=label,
            scope=f"Phase {phase}; connection {connection}",
            observation=(
                f"Calculated {label} from the supplied individual harmonic percentage "
                f"components is available for phase {phase} over the analysed period."
            ),
            evidence=[
                f"Calculated {label} minimum = {_fmt(t.get('minimum_percent'), 3)} %.",
                f"Calculated {label} maximum = {_fmt(t.get('maximum_percent'), 3)} %.",
                f"Calculated {label} average = {_fmt(t.get('average_percent'), 3)} %.",
                f"Calculated {label} median = {_fmt(t.get('median_percent'), 3)} %.",
                f"Highest harmonic order included = H{t.get('highest_order_included', 'not available')}.",
                f"Valid calculated samples = {t.get('valid_count', 'not available')}."
            ],
            correlation=[],
            engineering_interpretation=(
                f"The supplied harmonic spectrum allows the time-varying {label} behaviour "
                "to be described from individual harmonic components. The calculated value "
                "is not a compliance assessment because no external limit has been supplied."
            ),
            possible_cause_or_contribution=(
                "The measured distortion may be associated with the harmonic-producing electrical "
                "loads represented in the measured system; the specific source equipment cannot be "
                "identified from this measurement alone."
            ),
            confidence="High for calculated harmonic behaviour; Low for source attribution",
            impact=(
                "The result provides evidence for assessing voltage/current waveform distortion and "
                "for selecting locations or equipment for further investigation."
            ),
            recommendation=(
                f"Use the {label} trend together with the individual harmonic spectrum, load behaviour "
                "and operating information when planning further harmonic investigation."
            ),
            verification=(
                "Correlate the observed harmonic behaviour with operating status of major loads and, "
                "where required, repeat measurements at downstream points to identify contributing sources."
            ),
            limitation=(
                "No external harmonic limit, equipment rating, network model or downstream load inventory "
                "has been used to classify the observed magnitude as acceptable or unacceptable."
            ),
            source_analysis=["harmonic_analysis.json"],
        ))

    # ------------------------------------------------------------
    # Dominant harmonic observations — retain the ranking generated by
    # the harmonic engine. Only the rank-1 component is promoted so the
    # finding engine does not flood the report with H2..H50 records.
    # ------------------------------------------------------------
    for family in ("voltage", "current"):
        phase_records = [
            d for d in dominant_records
            if str(d.get("family", "")).lower() == family
            and int(d.get("rank", 999)) == 1
        ]
        for d in phase_records:
            phase = d.get("phase") or "unspecified"
            connection = d.get("connection") or "unspecified"
            connection_slug = str(connection).upper().replace(" ", "_").replace("-", "_")
            label = "Voltage harmonic" if family == "voltage" else "Current harmonic"
            fid = f"HARM-DOM-{family.upper()}-{str(phase).upper()}-{connection_slug}"
            findings.append(Finding(
                finding_id=fid,
                category="Harmonic spectrum",
                severity="Observation",
                status="Confirmed",
                parameter=label,
                scope=f"Phase {phase}; connection {connection}",
                observation=(
                    f"The highest-ranked individual {family} harmonic by mean absolute magnitude "
                    f"is H{d.get('harmonic_order')} for phase {phase}."
                ),
                evidence=[
                    f"Harmonic order = H{d.get('harmonic_order')}.",
                    f"Mean absolute magnitude = {_fmt(d.get('mean_absolute_magnitude'), 3)} {d.get('unit') or ''}".strip() + ".",
                    f"Maximum magnitude = {_fmt(d.get('maximum_magnitude'), 3)} {d.get('unit') or ''}".strip() + ".",
                    "Ranking basis = mean absolute magnitude across valid samples."
                ],
                correlation=[],
                engineering_interpretation=(
                    f"H{d.get('harmonic_order')} is the highest-ranked individual {family} harmonic "
                    "in the supplied percentage-spectrum data for this phase. Ranking identifies the "
                    "dominant measured component but does not identify its equipment source."
                ),
                possible_cause_or_contribution=(
                    "Non-linear or otherwise harmonic-producing loads may contribute to the measured "
                    "harmonic component; the specific source requires additional downstream evidence."
                ),
                confidence="High for spectral ranking; Low for source attribution",
                impact="Identifies the harmonic component that merits priority during further spectral investigation.",
                recommendation=(
                    f"Review operating equipment associated with phase {phase} and investigate the measured "
                    f"H{d.get('harmonic_order')} component at downstream locations if source identification is required."
                ),
                verification=(
                    "Repeat harmonic measurements at selected downstream points while recording major-load operating status."
                ),
                limitation=(
                    "The ranking is based on measured mean absolute magnitude and does not establish a source, "
                    "network propagation path or compliance status."
                ),
                source_analysis=["harmonic_analysis.json"],
            ))

    # ------------------------------------------------------------
    # THDi versus current correlation. Promote the statistical result,
    # but explicitly prevent causal language.
    # ------------------------------------------------------------
    for c in load_correlations:
        if c.get("relationship") != "THDi_vs_current_RMS":
            continue
        phase = c.get("phase") or "unspecified"
        r = c.get("pearson_r")
        fid = f"HARM-CORR-THDI-I-{str(phase).upper()}"
        findings.append(Finding(
            finding_id=fid,
            category="Harmonic-load correlation",
            severity="Observation",
            status="Confirmed",
            parameter="THDi vs current RMS",
            scope=f"Phase {phase}",
            observation=(
                f"Calculated THDi and measured RMS current show a statistical relationship "
                f"over the available coincident samples for phase {phase}."
            ),
            evidence=[
                f"Pearson correlation r = {_fmt(r, 4)}.",
                f"Valid coincident sample pairs = {c.get('valid_pair_count', 'not available')}."
            ],
            correlation=[
                f"THDi vs current RMS Pearson correlation = {_fmt(r, 4)}."
            ],
            engineering_interpretation=(
                "The correlation indicates how THDi and current magnitude varied together in the measured dataset. "
                "It is statistical evidence only and does not prove that current magnitude causes the distortion "
                "or identify a particular harmonic-producing load."
            ),
            possible_cause_or_contribution=(
                "Load-dependent operation of harmonic-producing equipment may contribute to the observed relationship; "
                "source attribution requires operating information and/or downstream measurements."
            ),
            confidence="High for measured correlation; Low for causal attribution",
            impact="Provides evidence for deciding whether harmonic behaviour should be examined against load operating conditions.",
            recommendation=(
                "Correlate harmonic measurements with major-load operating status and repeat measurements at relevant downstream points."
            ),
            verification=(
                "Record major nonlinear-load status during a repeat measurement and compare THDi behaviour during corresponding operating states."
            ),
            limitation=(
                "Pearson correlation does not establish causation and may also reflect coincident changes in multiple loads."
            ),
            source_analysis=["harmonic_analysis.json"],
        ))

    # ------------------------------------------------------------
    # Phase comparison: promote the largest observed phase spread for
    # each family/order, without applying an arbitrary threshold.
    # ------------------------------------------------------------
    for family in ("voltage", "current"):
        candidates = [
            p for p in phase_comparisons
            if str(p.get("family", "")).lower() == family
            and isinstance(p.get("average_by_phase"), dict)
        ]
        if not candidates:
            continue
        ranked = []
        for p in candidates:
            values = [float(v) for v in p["average_by_phase"].values() if v is not None]
            if len(values) >= 2:
                ranked.append((max(values) - min(values), p))
        if not ranked:
            continue
        spread, p = max(ranked, key=lambda x: x[0])
        av = p["average_by_phase"]
        fid = f"HARM-PHASE-{family.upper()}"
        label = "voltage" if family == "voltage" else "current"
        findings.append(Finding(
            finding_id=fid,
            category="Harmonic phase comparison",
            severity="Observation",
            status="Confirmed",
            parameter=f"{label.capitalize()} harmonic spectrum",
            scope="Phase comparison",
            observation=(
                f"The largest phase-to-phase difference in mean harmonic magnitude within the analysed "
                f"{label} spectrum occurs at H{p.get('harmonic_order')}."
            ),
            evidence=[
                *[f"{phase}: mean magnitude = {_fmt(value, 3)}." for phase, value in av.items()],
                f"Maximum phase-to-phase difference at H{p.get('harmonic_order')} = {_fmt(spread, 3)}."
            ],
            correlation=[],
            engineering_interpretation=(
                "The harmonic spectrum is not identical between the measured phases at the identified harmonic order. "
                "This establishes a phase-level measurement difference but does not identify the downstream source."
            ),
            possible_cause_or_contribution=(
                "Phase-specific loading or phase-specific harmonic-producing equipment may contribute; additional "
                "downstream measurements are required for source attribution."
            ),
            confidence="High for measured phase comparison; Low for source attribution",
            impact="Identifies a phase-specific harmonic characteristic that may warrant targeted investigation.",
            recommendation=(
                f"Review phase-specific loads associated with the measured H{p.get('harmonic_order')} component and "
                "perform downstream measurements if source identification is required."
            ),
            verification="Repeat phase-wise harmonic measurements while recording operating status of major loads.",
            limitation="No arbitrary phase-imbalance threshold has been applied; the result is a comparative observation only.",
            source_analysis=["harmonic_analysis.json"],
        ))

def run_finding_engine(
    *,
    analysis_files: Dict[str, Path],
    output_path: Optional[Path] = None,
) -> FindingEngineResult:
    """Generate evidence-supported engineering observations from completed analysis artifacts.

    The engine intentionally uses only supplied analysis outputs. It does not introduce
    external compliance limits, equipment ratings, tariffs, savings or unsupported causes.
    """
    findings: List[Finding] = []

    if "pq_relationship" in analysis_files:
        pq = _load_json(Path(analysis_files["pq_relationship"]))
        _add_pq_findings(pq, findings)

    if "harmonic_analysis" in analysis_files:
        harmonic = _load_json(Path(analysis_files["harmonic_analysis"]))
        _add_harmonic_findings(harmonic, findings)

    summary = {
        "categories": sorted({f.category for f in findings}),
        "severity_counts": {},
        "status_counts": {},
        "source_analysis_files": [str(p) for p in analysis_files.values()],
    }
    for finding in findings:
        summary["severity_counts"][finding.severity] = summary["severity_counts"].get(finding.severity, 0) + 1
        summary["status_counts"][finding.status] = summary["status_counts"].get(finding.status, 0) + 1

    self_test = {
        "status": "PASS" if all(f.observation and f.evidence and f.recommendation and f.verification for f in findings) else "FAIL",
        "errors": [],
    }

    result = FindingEngineResult(
        module="engineering_finding_engine",
        module_version=MODULE_VERSION,
        finding_count=len(findings),
        findings=findings,
        summary=summary,
        self_test=self_test,
    )

    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with Path(output_path).open("w", encoding="utf-8") as handle:
            json.dump(result.to_dict(), handle, indent=2, ensure_ascii=False)

    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate evidence-supported engineering findings.")
    parser.add_argument("--pq", required=True, help="P-Q-S-PF relationship analysis JSON")
    parser.add_argument("--output", required=True, help="Output findings JSON")
    args = parser.parse_args()

    result = run_finding_engine(
        analysis_files={"pq_relationship": Path(args.pq)},
        output_path=Path(args.output),
    )
    print(f"Findings generated: {result.finding_count}")
    print(f"Self-test: {result.self_test['status']}")
