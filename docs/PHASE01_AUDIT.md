# Phase 1 official data audit

Run from the repository root using the existing locked Python 3.12 environment.

```powershell
.\.venv\Scripts\python.exe scripts/acquire_uci.py
.\.venv\Scripts\python.exe scripts/audit_uci.py
.\.venv\Scripts\python.exe scripts/acquire_uci.py --verify
.\.venv\Scripts\python.exe scripts/run_tests.py
.\.venv\Scripts\python.exe scripts/serve.py --no-browser
node scripts/capture_phase01.mjs
```

Acquisition retrieves only the UCI path documented on the official dataset page. HTTPS provenance, CRC, byte sizes and local SHA-256 are recorded in the acquisition manifest. A complete existing directory is verified and reused. The acquisition command rejects a changed or incomplete manifest. Raw files remain under `data/raw/uci_diabetes_130/` with the read-only file flag.

The audit command validates the released schema and preserves raw string values. It writes aggregate tables, figures and reports to `outputs/phase01/`. Use literal missing markers for missingness. Laboratory `None` is an unmeasured state, and administrative unknowns are reported distinctly. ICD grouping is descriptive and uses string shape and selected ranges from the original paper. No dated source analysis or clinical validation of individual records is implied.

The limited workbench preview contains 25 source rows from a fixed allowlist of non-ID, non-outcome fields. Dictionary row order follows the CSV header. Field frequencies omit patient and encounter identifier values. Source data and locally generated outputs are outside the Git index.

Phase 1 permits acquisition, read-only verification and non-modeling description. Formal cohort freezing, splitting, fitting, calibration, testing and patient risk output stay locked. Phase 0’s synthetic paths remain available under their original separation and schema restrictions.

[UCI dataset](https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008) · [Dataset paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC3996476/)
