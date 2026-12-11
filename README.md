# Companion Archive — *An Approach Towards Structure-Aware Tabular Extraction Using Knowledge Graphs* (IJDAR)

This standalone companion archive accompanies the IJDAR manuscript *"An approach towards structure-aware tabular extraction using knowledge graphs"*. All verification scripts run **100% offline** with zero external API keys, credentials, or tracked-file mutations.

---

## 1. Intellectual Property & Scope Note

Because this research forms part of an ongoing doctoral programme conducted in collaboration with an anonymous industry partner, proprietary pipeline source code and raw internal pipeline dumps are restricted under institutional and industry-partner intellectual-property agreements and are omitted from this public archive.

To support methodological transparency and independent verification within those boundaries, this companion archive provides:
- **Non-proprietary corpus document ID manifests (`01_corpus_ids/`)**: exact PubMed Central (PMC) document identifiers for the `154`-document *PubTables-Complex* primary corpus and the `15`-document supplementary corpus (`6` `rotated`, `6` `cross_page`, `3` `both`).
- **Executable W3C SHACL reference schema and unit test suite (`02_shacl_schema/`)**: complete template schema (`table_shapes.base.ttl`) with non-mutating `pyshacl` unit tests covering single-tier headers, multi-tier hierarchical headers, 2D Cartesian `R x C` grid completeness, span bounds, container referential integrity, role exclusivity, CPA relational predicate completeness (`ex:CpaPresence`), and PDF provenance warnings (`ex:CellProvenance`).
- **Standalone statistical and outcome-shift reference scripts (`03_statistical_scripts/`)**: exact paired table-level statistical testing (Shapiro-Wilk, two-sided Wilcoxon signed-rank with `zero_method="wilcox"`, and 10,000-resample 95% percentile bootstrap CIs) and Section 5.1 outcome-shift / non-regression audit implementations.

**Algorithms 1–4** and **Sections 3–4** of the manuscript document the complete generic architecture, operational thresholds, software versions, and RDF/SHACL formulations to enable independent re-implementation.

---

## 2. Directory Structure

```text
IJDAR_Reproducibility_Package/
├── .gitignore
├── README.md
├── requirements.txt
├── 01_corpus_ids/
│   ├── pubtables_complex_154_ids.csv              # 154 unique primary PMC IDs (sorted ascending)
│   └── supplementary_15_ids.csv                   # 15 unique supplementary PMC IDs (6 rotated, 6 cross_page, 3 both)
├── 02_shacl_schema/
│   ├── table_shapes.base.ttl                      # Executable W3C SHACL schema template (Section 4)
│   ├── test_shacl_shapes.py                       # Non-mutating pyshacl verification suite (4 test suites)
│   └── fixtures/
│       ├── sample_conforming_single_header.ttl    # Conforming 3x3 single-tier header fixture
│       ├── sample_conforming_multitier_header.ttl # Conforming 4x5 two-tier hierarchical header fixture
│       └── sample_violating_comprehensive.ttl     # Synthetic fault-injection fixture covering all constraints
└── 03_statistical_scripts/
    ├── statistical_analysis.py                    # Paired Wilcoxon (zero_method="wilcox") + 10,000-resample 95% CI
    ├── outcome_shift_audit.py                     # Section 5.1 outcome-shift, non-regression & epsilon sensitivity
    └── verify_repo.py                             # Master read-only offline repository verifier
```

---

## 3. Installation

Verified on **Python 3.11.15**. Create an isolated virtual environment and install the offline verification dependencies:

```bash
python -m venv .venv
# Linux/macOS:       source .venv/bin/activate
# Windows PowerShell: .venv/Scripts/Activate.ps1
pip install -r requirements.txt
```

---

## 4. Quickstart Verification (Read-Only, Cross-Platform)

All commands below are single-line commands compatible with both Windows PowerShell and bash, and create or modify **zero files** inside the repository by default.

### 4.1 Run W3C SHACL Schema Verification (`pyshacl`)

```bash
python 02_shacl_schema/test_shacl_shapes.py
```

Executes `pyshacl.validate(..., inference="rdfs", advanced=True, abort_on_first=False, allow_warnings=True)` across 4 test suites:
1. `sample_conforming_single_header.ttl` (`HEADER_ROW_INDEX=0`) -> `conforms = True` (`0` violations, `0` warnings).
2. `sample_conforming_multitier_header.ttl` (`HEADER_ROW_INDEX=1`) -> `conforms = True` (`0` violations, `0` warnings).
3. In-memory ragged `2 x 2` grid missing cell `(1, 1)` -> `conforms = False` (`1` violation from 2D Cartesian `ex:GlobalContiguity`).
4. `sample_violating_comprehensive.ttl` -> `conforms = False` (`13` violations covering every constraint in `table_shapes.base.ttl` + `3` provenance `sh:Warning` entries for missing `ex:pageNumber`, `ex:bbox`, and `ex:polygon`).

To optionally export JSON-LD and CSV validation reports outside the tracked tree, pass `--out-dir outputs/shacl_reports`.

### 4.2 Run Master Repository Verification Suite

```bash
python 03_statistical_scripts/verify_repo.py
```

Verifies:
- `01_corpus_ids/` exact counts (`154` unique primary PMC IDs including Figure 4 `PMC5727051` and Appendix A `PMC4587356`; `15` unique supplementary PMC IDs split `6` `rotated`, `6` `cross_page`, `3` `both` with zero overlap).
- All 4 W3C SHACL verification suites via `02_shacl_schema/test_shacl_shapes.py`.
- Python syntax (`py_compile` in a temporary directory) across all 4 `.py` scripts plus deterministic in-memory unit tests of `statistical_analysis.py` and `outcome_shift_audit.py`.

### 4.3 Standalone Statistical & Outcome-Shift CLI Usage

Researchers evaluating independent pipeline re-implementations can apply the statistical and outcome-shift scripts directly to compatible per-table CSV files:

```bash
python 03_statistical_scripts/statistical_analysis.py --input path/to/per_table_scores.csv
python 03_statistical_scripts/outcome_shift_audit.py --raw-csv path/to/baseline.csv --fw-csv path/to/framework.csv
```

Pass `--out-csv outputs/summary.csv` to either script if you wish to save tabular outputs to disk.

---

## 5. Reference Implementation Details (Manuscript Sections 3–4)

For independent re-implementation of Modules 1–5 documented in Algorithms 1–4 and Sections 3–4:
- **Visual Extraction (Module 1):** Azure AI Document Intelligence (`azure-ai-documentintelligence==1.0.2`, `prebuilt-layout`, API version `2024-11-30`), decoupled behind a spatial-textual sidecar interface so alternative OCR engines can be substituted.
- **Cross-Page Merging (Module 3):** Column-count match, page-noise check, column-width variance tolerance `alpha = 10 px`, terminal summary keyword guard (`total`, `summary`, `balance`), and duplicate header stripping.
- **Semantic Table Interpretation (Module 4):** Subject-column ranking via `spaCy` (`spacy==3.8.14`, `en_core_web_sm` v3.8.0) on columns with `< 50%` numeric cells; Wikidata Action API `wbsearchentities` (`requests==2.33.1`, top-5 candidates, English, 3 linear-backoff retries) for CEA; Wikidata SPARQL endpoint (`SPARQLWrapper==2.0.0`, first 50 linked QIDs per column) for CTA and unordered column-pair CPA.
- **Reconciliation & Validation (Modules 4–5):** Column header alignment via `SequenceMatcher` (`tau = 0.6`), uniform `R x C` grid rectangularisation, horizontal multi-tier header span grouping, and closed-world `pyshacl` (`pyshacl==0.31.0`, `rdflib==7.6.0`) conformance validation against `02_shacl_schema/table_shapes.base.ttl`.
