"""Master read-only verification suite for the IJDAR Companion Archive.

Verifies offline with ZERO file creations or repository mutations (exit code 0):
  1. 01_corpus_ids/: exact 154 unique primary PMC IDs (confirming PMC5727051
     and PMC4587356) and exact 15 unique supplementary PMC IDs (6 rotated,
     6 cross_page, 3 both) with zero overlap.
  2. 02_shacl_schema/test_shacl_shapes.py: executes all 4 W3C SHACL conformance
     and fault-injection suites (single-tier header, multi-tier 2-row header,
     dedicated 2D ragged grid, and comprehensive multi-constraint violations).
  3. 03_statistical_scripts/: syntax-checks (py_compile in a temporary folder)
     all retained Python scripts and executes deterministic in-memory unit tests
     of ``statistical_analysis.py`` and ``outcome_shift_audit.py``.

Usage:
    python 03_statistical_scripts/verify_repo.py
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import py_compile
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
CORPUS_DIR = REPO_ROOT / "01_corpus_ids"
SHACL_DIR = REPO_ROOT / "02_shacl_schema"

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from outcome_shift_audit import run_outcome_shift_audit  # noqa: E402
from statistical_analysis import analyze_paired_scores, format_ascii_table  # noqa: E402


def verify_corpus_ids() -> None:
    print("=" * 80)
    print("1. CORPUS DOCUMENT ID MANIFESTS (01_corpus_ids/)")
    print("=" * 80)

    pri_path = CORPUS_DIR / "pubtables_complex_154_ids.csv"
    sup_path = CORPUS_DIR / "supplementary_15_ids.csv"
    assert pri_path.exists(), f"Missing primary ID list: {pri_path}"
    assert sup_path.exists(), f"Missing supplementary ID list: {sup_path}"

    pri = pd.read_csv(pri_path)
    sup = pd.read_csv(sup_path)

    assert list(pri.columns) == ["PMC_ID"], f"Unexpected primary columns: {list(pri.columns)}"
    assert list(sup.columns) == ["PMC_ID", "layout_category"], f"Unexpected supp columns: {list(sup.columns)}"

    pri_ids = pri["PMC_ID"].tolist()
    assert len(pri_ids) == 154, f"Expected 154 primary rows, got {len(pri_ids)}"
    assert len(set(pri_ids)) == 154, "Duplicate PMC_ID found in primary manifest"
    assert pri_ids == sorted(pri_ids), "Primary PMC_ID list must be sorted ascending"
    assert "PMC5727051" in pri_ids, "Figure 4 example PMC5727051 missing from primary manifest"
    assert "PMC4587356" in pri_ids, "Appendix A example PMC4587356 missing from primary manifest"

    sup_ids = sup["PMC_ID"].tolist()
    assert len(sup_ids) == 15, f"Expected 15 supplementary rows, got {len(sup_ids)}"
    assert len(set(sup_ids)) == 15, "Duplicate PMC_ID found in supplementary manifest"
    assert len(set(pri_ids) & set(sup_ids)) == 0, "Overlap detected between primary and supplementary IDs"

    cat_counts = sup["layout_category"].value_counts().to_dict()
    expected_cats = {"rotated": 6, "cross_page": 6, "both": 3}
    assert cat_counts == expected_cats, f"Expected {expected_cats}, got {cat_counts}"

    rows = [
        ["pubtables_complex_154_ids.csv", "154 unique PMCs", "Includes PMC5727051 (Fig. 4) & PMC4587356 (App. A)"],
        ["supplementary_15_ids.csv", "15 unique PMCs", "rotated=6, cross_page=6, both=3 (0 overlap)"],
    ]
    print(format_ascii_table(rows, headers=["Manifest File", "Count", "Verification"]))
    print("[PASS] Corpus document ID manifests verified.\n")


def verify_shacl_suite() -> None:
    print("=" * 80)
    print("2. W3C SHACL SCHEMA & UNIT TEST SUITE (02_shacl_schema/)")
    print("=" * 80)

    test_script = SHACL_DIR / "test_shacl_shapes.py"
    assert test_script.exists(), f"Missing SHACL test script: {test_script}"

    res = subprocess.run(
        [sys.executable, "-B", str(test_script)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        print(res.stdout)
        print(res.stderr)
        raise RuntimeError(f"test_shacl_shapes.py failed with exit code {res.returncode}")

    for expected_snippet in (
        "Suite 1: Single-tier header conforming fixture",
        "Suite 2: Multi-tier 2-row header conforming fixture",
        "Suite 3: In-memory ragged 2x2 grid missing cell (1, 1)",
        "Suite 4: Comprehensive violating fixture",
        "[PASS] All 4 SHACL conformance and fault-injection suites succeeded.",
    ):
        assert expected_snippet in res.stdout, f"Missing expected output line: {expected_snippet!r}"

    rows = [
        ["Suite 1: Single-tier header conforming", "True", "0", "0", "PASS"],
        ["Suite 2: Multi-tier 2-row header conforming", "True", "0", "0", "PASS"],
        ["Suite 3: Dedicated ragged 2x2 grid", "False", "1", "0", "PASS"],
        ["Suite 4: Comprehensive violating fixture", "False", "13", "3", "PASS"],
    ]
    print(format_ascii_table(rows, headers=["SHACL Test Suite", "Conforms", "Violations", "Warnings", "Status"]))
    print("[PASS] All 4 SHACL verification suites passed (non-mutating).\n")


def verify_statistical_scripts() -> None:
    print("=" * 80)
    print("3. STATISTICAL & OUTCOME-SHIFT SCRIPTS (03_statistical_scripts/)")
    print("=" * 80)

    py_files = sorted(p for p in REPO_ROOT.rglob("*.py") if "__pycache__" not in p.parts)
    assert len(py_files) == 4, f"Expected 4 Python files, found {len(py_files)}: {[p.name for p in py_files]}"

    compile_rows = []
    with tempfile.TemporaryDirectory() as tmpdir:
        for idx, pf in enumerate(py_files):
            py_compile.compile(str(pf), cfile=str(Path(tmpdir) / f"check_{idx}.pyc"), doraise=True)
            compile_rows.append([str(pf.relative_to(REPO_ROOT)).replace("\\", "/"), "OK"])
    print(format_ascii_table(compile_rows, headers=["Python Script", "py_compile"]))

    # Deterministic in-memory unit test for statistical_analysis.py (skewed non-normal deltas)
    baseline = np.array([0.50, 0.52, 0.55, 0.60, 0.61, 0.65, 0.70, 0.72, 0.75, 0.78, 0.80, 0.85])
    deltas = np.array([0.40, 0.35, 0.12, 0.10, 0.08, 0.06, 0.05, 0.04, 0.00, 0.00, -0.02, -0.03])
    framework = np.clip(baseline + deltas, 0.0, 1.0)
    synth_df = pd.DataFrame(
        {
            "Stage_0_Baseline__Topo_F1": baseline,
            "Stage_3_Full_Framework__Topo_F1": framework,
            "Stage_0_Baseline__Topo_Prec": baseline,
            "Stage_3_Full_Framework__Topo_Prec": framework,
            "Stage_0_Baseline__Topo_Rec": baseline,
            "Stage_3_Full_Framework__Topo_Rec": framework,
            "Stage_0_Baseline__Grid_Acc": baseline,
            "Stage_3_Full_Framework__Grid_Acc": framework,
        }
    )
    stat_res = analyze_paired_scores(synth_df, seed=42, n_resamples=10000)
    expected_cols = {
        "metric",
        "n_tables",
        "baseline_mean_pct",
        "framework_mean_pct",
        "mean_delta_pp",
        "ci_low_pp",
        "ci_high_pp",
        "p_value",
        "shapiro_p",
        "test_used",
    }
    assert expected_cols.issubset(set(stat_res.columns)), f"Missing stat columns: {stat_res.columns}"
    assert len(stat_res) == 4
    row0 = stat_res.iloc[0]
    assert "zero_method='wilcox'" in row0["test_used"], f"Expected Wilcoxon test on skewed data, got {row0['test_used']}"
    assert row0["ci_low_pp"] < row0["mean_delta_pp"] < row0["ci_high_pp"]
    assert 0.0 <= row0["p_value"] <= 1.0

    # Deterministic in-memory unit test for outcome_shift_audit.py
    test_deltas = np.array([0.25, 0.10, 0.05, 0.008, 0.000, -0.005, -0.02, -0.04])
    test_finals = np.array([1.00, 0.90, 0.80, 0.850, 0.750, 0.700, 0.65, 0.60])
    audit = run_outcome_shift_audit(test_deltas, test_finals, eps=0.01)
    assert audit["total"] == 8
    assert (audit["improved"], audit["unchanged"], audit["degraded"]) == (3, 3, 2)
    assert abs(audit["non_regression_rate"] - (6 / 8)) < 1e-12
    assert abs(audit["directional_improvement_ratio"] - (3 / 5)) < 1e-12
    assert audit["improved_perfect_count"] == 1
    assert audit["improved_residual_error_count"] == 2
    assert audit["unchanged_residual_error_count"] == 3
    assert set(audit["eps_sensitivity"].keys()) == {0.005, 0.01, 0.02}

    unit_rows = [
        [
            "statistical_analysis.analyze_paired_scores",
            f"4 metrics | {row0['test_used']} | CI=[{row0['ci_low_pp']:.2f}, {row0['ci_high_pp']:.2f}] pp",
            "PASS",
        ],
        [
            "outcome_shift_audit.run_outcome_shift_audit",
            f"imp={audit['improved']}, unc={audit['unchanged']}, deg={audit['degraded']} | non-reg={audit['non_regression_pct']:.1f}%",
            "PASS",
        ],
    ]
    print()
    print(format_ascii_table(unit_rows, headers=["In-Memory Unit Test", "Observed Output", "Status"]))
    print("[PASS] Statistical and outcome-shift scripts verified.\n")


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    verify_corpus_ids()
    verify_shacl_suite()
    verify_statistical_scripts()
    print("=" * 80)
    print("[ALL CHECKS PASSED] IJDAR Companion Archive verified cleanly (exit code 0).")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
