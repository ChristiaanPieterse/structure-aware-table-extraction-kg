"""Standalone, non-mutating W3C SHACL validation unit test suite.

Instantiates dynamic placeholders ({{HEADER_ROW_INDEX}}, {{STUB_COLUMN_INDEX}})
in ``table_shapes.base.ttl`` and runs ``pyshacl.validate`` with the profile
reported in Sections 3.3 and 4 of the IJDAR manuscript:
    inference="rdfs", advanced=True, abort_on_first=False, allow_warnings=True

Executes 4 verification suites (in memory, writing ZERO files unless --out-dir
is explicitly supplied):
  1. Single-tier header conforming fixture (HEADER_ROW_INDEX=0) -> conforms=True
  2. Multi-tier 2-row header conforming fixture (HEADER_ROW_INDEX=1) -> conforms=True
  3. Dedicated in-memory ragged 2x2 grid missing cell (1, 1) -> conforms=False
  4. Comprehensive violating fixture exercising every schema constraint and all
     3 provenance warnings -> conforms=False
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import csv
import json
from pathlib import Path

import pyshacl
import rdflib
from pyshacl import validate as shacl_validate
from rdflib.namespace import RDF, SH


SCRIPT_DIR = Path(__file__).resolve().parent
BASE_SHAPES_PATH = SCRIPT_DIR / "table_shapes.base.ttl"
FIXTURES_DIR = SCRIPT_DIR / "fixtures"

SINGLE_HEADER_FIXTURE = FIXTURES_DIR / "sample_conforming_single_header.ttl"
MULTITIER_HEADER_FIXTURE = FIXTURES_DIR / "sample_conforming_multitier_header.ttl"
COMPREHENSIVE_VIOLATING_FIXTURE = FIXTURES_DIR / "sample_violating_comprehensive.ttl"

# Dedicated in-memory ragged 2x2 grid missing cell (1, 1):
# Row indices {0, 1} and column indices {0, 1} are individually contiguous,
# so ONLY true 2D Cartesian grid completeness catches the missing (1, 1) cell.
RAGGED_2X2_TTL = """
@prefix ex:  <http://example.org/table#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix wdt: <http://www.wikidata.org/prop/direct/> .

ex:TableGraph a ex:TableGraph ;
    ex:hasCpaAssertion ex:CpaAssertion_0_1 .

ex:CpaAssertion_0_1 a ex:CpaAssertion ;
    ex:subjectColumn ex:Column_0 ;
    ex:objectColumn ex:Column_1 ;
    ex:predicate wdt:P1114 .

ex:Row_0 a ex:Row .
ex:Row_1 a ex:Row .
ex:Column_0 a ex:Column .
ex:Column_1 a ex:Column .

ex:Cell_0_0 a ex:Cell, ex:ColumnHeaderCell ;
    ex:rowIndex 0 ; ex:colIndex 0 ;
    ex:belongsToRow ex:Row_0 ; ex:belongsToColumn ex:Column_0 ;
    ex:hasText "Item" ;
    ex:pageNumber 1 ; ex:bbox "0,0,1,1" ; ex:polygon "0 0 1 0 1 1 0 1" .

ex:Cell_0_1 a ex:Cell, ex:ColumnHeaderCell ;
    ex:rowIndex 0 ; ex:colIndex 1 ;
    ex:belongsToRow ex:Row_0 ; ex:belongsToColumn ex:Column_1 ;
    ex:hasText "Count" ;
    ex:pageNumber 1 ; ex:bbox "1,0,2,1" ; ex:polygon "1 0 2 0 2 1 1 1" .

ex:Cell_1_0 a ex:Cell, ex:RowHeaderCell ;
    ex:rowIndex 1 ; ex:colIndex 0 ;
    ex:belongsToRow ex:Row_1 ; ex:belongsToColumn ex:Column_0 ;
    ex:hasText "Row 1" ;
    ex:pageNumber 1 ; ex:bbox "0,1,1,2" ; ex:polygon "0 1 1 1 1 2 0 2" .
"""


def _localname(term) -> str:
    if term is None:
        return ""
    s = str(term)
    if "#" in s:
        return s.split("#")[-1]
    return s.rsplit("/", 1)[-1]


def instantiate_shapes(
    base_path: Path, header_row_index: int = 0, stub_col_index: int = 0
) -> rdflib.Graph:
    raw_ttl = base_path.read_text(encoding="utf-8")
    instantiated = (
        raw_ttl.replace("{{HEADER_ROW_INDEX}}", str(header_row_index))
        .replace("{{STUB_COLUMN_INDEX}}", str(stub_col_index))
    )
    assert "{{HEADER_ROW_INDEX}}" not in instantiated
    assert "{{STUB_COLUMN_INDEX}}" not in instantiated
    g = rdflib.Graph()
    g.parse(data=instantiated, format="turtle")
    return g


def validate_graph(
    label: str,
    data_graph: rdflib.Graph,
    shapes_graph: rdflib.Graph,
    out_dir: Path | None = None,
    out_prefix: str = "",
) -> dict:
    conforms, report_graph, _ = shacl_validate(
        data_graph=data_graph,
        shacl_graph=shapes_graph,
        inference="rdfs",
        advanced=True,
        abort_on_first=False,
        allow_warnings=True,
    )

    rows = []
    for res in report_graph.subjects(RDF.type, SH.ValidationResult):
        sev = _localname(report_graph.value(res, SH.resultSeverity)) or "Violation"
        msg = str(report_graph.value(res, SH.resultMessage) or "")
        foc = str(report_graph.value(res, SH.focusNode) or "")
        shp = str(report_graph.value(res, SH.sourceShape) or "")
        comp = _localname(report_graph.value(res, SH.sourceConstraintComponent))
        path = str(report_graph.value(res, SH.resultPath) or "")
        val = str(report_graph.value(res, SH.value) or "")
        rows.append(
            {
                "focusNode": foc,
                "severity": sev,
                "message": msg,
                "path": path,
                "value": val,
                "sourceShape": shp,
                "constraint": comp,
            }
        )

    rows.sort(key=lambda r: (r["severity"], r["focusNode"], r["constraint"], r["message"]))

    status = {
        "case": label,
        "conforms": bool(conforms),
        "violations": sum(1 for r in rows if r["severity"] == "Violation"),
        "warnings": sum(1 for r in rows if r["severity"] == "Warning"),
        "results": rows,
    }

    if out_dir is not None and out_prefix:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{out_prefix}_shacl_report.json").write_text(
            report_graph.serialize(format="json-ld", indent=2) + "\n",
            encoding="utf-8",
        )
        fieldnames = [
            "focusNode",
            "severity",
            "message",
            "path",
            "value",
            "sourceShape",
            "constraint",
        ]
        with (out_dir / f"{out_prefix}_results.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        (out_dir / f"{out_prefix}_status.json").write_text(
            json.dumps({k: v for k, v in status.items() if k != "results"}, indent=2) + "\n",
            encoding="utf-8",
        )

    return status


def run_all_suites(out_dir: Path | None = None) -> dict:
    shapes_single = instantiate_shapes(BASE_SHAPES_PATH, header_row_index=0, stub_col_index=0)
    shapes_multi = instantiate_shapes(BASE_SHAPES_PATH, header_row_index=1, stub_col_index=0)

    # Suite 1: Single-tier header conforming fixture
    g_single = rdflib.Graph().parse(str(SINGLE_HEADER_FIXTURE), format="turtle")
    res_single = validate_graph(
        label="Suite 1: Single-tier header conforming fixture (HEADER_ROW_INDEX=0)",
        data_graph=g_single,
        shapes_graph=shapes_single,
        out_dir=out_dir,
        out_prefix="suite1_conforming_single",
    )
    assert res_single["conforms"] is True, f"Suite 1 failed: {res_single}"
    assert res_single["violations"] == 0, f"Suite 1 unexpected violations: {res_single['results']}"
    assert res_single["warnings"] == 0, f"Suite 1 unexpected warnings: {res_single['results']}"

    # Suite 2: Multi-tier 2-row header conforming fixture
    g_multi = rdflib.Graph().parse(str(MULTITIER_HEADER_FIXTURE), format="turtle")
    res_multi = validate_graph(
        label="Suite 2: Multi-tier 2-row header conforming fixture (HEADER_ROW_INDEX=1)",
        data_graph=g_multi,
        shapes_graph=shapes_multi,
        out_dir=out_dir,
        out_prefix="suite2_conforming_multitier",
    )
    assert res_multi["conforms"] is True, f"Suite 2 failed: {res_multi}"
    assert res_multi["violations"] == 0, f"Suite 2 unexpected violations: {res_multi['results']}"
    assert res_multi["warnings"] == 0, f"Suite 2 unexpected warnings: {res_multi['results']}"

    # Suite 3: Dedicated in-memory ragged 2x2 grid missing cell (1, 1)
    g_ragged = rdflib.Graph().parse(data=RAGGED_2X2_TTL, format="turtle")
    res_ragged = validate_graph(
        label="Suite 3: In-memory ragged 2x2 grid missing cell (1, 1)",
        data_graph=g_ragged,
        shapes_graph=shapes_single,
        out_dir=out_dir,
        out_prefix="suite3_ragged_2x2",
    )
    assert res_ragged["conforms"] is False, "Suite 3 expected ragged 2x2 grid to fail!"
    assert res_ragged["violations"] == 1, f"Suite 3 expected exactly 1 violation, got {res_ragged['violations']}"
    assert res_ragged["warnings"] == 0, f"Suite 3 unexpected warnings: {res_ragged['warnings']}"
    assert "(1, 1)" in res_ragged["results"][0]["message"], f"Suite 3 missing (1, 1) diagnostic: {res_ragged['results']}"

    # Suite 4: Comprehensive violating fixture exercising every constraint + all 3 warnings
    g_viol = rdflib.Graph().parse(str(COMPREHENSIVE_VIOLATING_FIXTURE), format="turtle")
    res_viol = validate_graph(
        label="Suite 4: Comprehensive violating fixture (all constraints + 3 provenance warnings)",
        data_graph=g_viol,
        shapes_graph=shapes_single,
        out_dir=out_dir,
        out_prefix="suite4_violating_comprehensive",
    )
    assert res_viol["conforms"] is False, "Suite 4 expected violating graph to fail!"

    viol_msgs = [r["message"] for r in res_viol["results"] if r["severity"] == "Violation"]
    warn_msgs = [r["message"] for r in res_viol["results"] if r["severity"] == "Warning"]

    expected_violation_markers = [
        "CellShape: Every ex:Cell must have exactly one non-negative xsd:integer ex:colIndex",
        "Role exclusivity violation",
        "SpanShape: ex:colStart must be a non-negative integer <= ex:colEnd",
        "GlobalContiguity: Duplicate cell coordinates detected at (1, 1)",
        "GlobalContiguity: Non-contiguous row index sequence",
        "GlobalContiguity: Non-contiguous column index sequence",
        "GlobalContiguity: Incomplete 2D Cartesian grid",
        "RowShape: Orphan ex:Row container",
        "ColumnShape: Orphan ex:Column container",
        "Header alignment violation: ex:ColumnHeaderCell must lie within header rows 0..0",
        "Stub alignment violation: row header cells must align with stub column 0",
        "CpaPresence: Multi-column candidate graph lacks CPA relational predicate grounding",
    ]
    for marker in expected_violation_markers:
        assert any(marker in m for m in viol_msgs), f"Suite 4 missing expected violation: {marker!r}"

    expected_warning_markers = [
        "Missing ex:pageNumber",
        "Missing ex:bbox",
        "Missing ex:polygon",
    ]
    for marker in expected_warning_markers:
        assert any(marker in m for m in warn_msgs), f"Suite 4 missing expected warning: {marker!r}"
    assert res_viol["warnings"] == 3, f"Suite 4 expected 3 provenance warnings, got {res_viol['warnings']}"

    return {
        "suite1": res_single,
        "suite2": res_multi,
        "suite3": res_ragged,
        "suite4": res_viol,
    }


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    parser = argparse.ArgumentParser(
        description="Non-mutating W3C SHACL validation unit test suite (Section 4)."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional output directory to export JSON-LD/CSV validation reports (none written by default).",
    )
    args = parser.parse_args()

    print("=" * 78)
    print("  IJDAR W3C SHACL SCHEMA VERIFICATION SUITE")
    print("=" * 78)
    print(f"rdflib  version : {rdflib.__version__}")
    print(f"pyshacl version : {pyshacl.__version__}")
    print(f"Schema template : {BASE_SHAPES_PATH.name}")

    results = run_all_suites(out_dir=args.out_dir)

    for key in ("suite1", "suite2", "suite3", "suite4"):
        st = results[key]
        print(f"\n[{st['case']}]")
        print(f"  conforms={st['conforms']} | violations={st['violations']} | warnings={st['warnings']}")
        if not st["conforms"]:
            for idx, r in enumerate(st["results"], 1):
                print(
                    f"   {idx:2d}. [{r['severity']:<9}] {_localname(r['focusNode']):<20} | "
                    f"{r['constraint']:<32} | {r['message']}"
                )

    print("\n[PASS] All 4 SHACL conformance and fault-injection suites succeeded.")
    if args.out_dir is not None:
        print(f"[INFO] Optional reports exported to: {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
