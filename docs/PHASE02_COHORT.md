# Phase 2 cohort workflow

The approved decisions are recorded in `configs/cohort_decisions.yaml`. The source is the verified local UCI release and its mapping file. Run these commands from the project root with the locked Python environment.

```powershell
.\.venv\Scripts\python.exe scripts/build_cohort.py --freeze
.\.venv\Scripts\python.exe scripts/build_cohort.py --verify
.\.venv\Scripts\python.exe scripts/run_tests.py
```

The builder blocks formal publication for an otherwise-eligible encounter with unresolved discharge status. The recorded approval excludes codes 5, 9, 12, 27 and 28 in both the primary and S1 definitions. A formal version is published as an atomic directory containing read-only payloads, the manifest and the lock. Reissuing the same configuration verifies and reuses the directory. A changed decision requires a distinct version. The candidate command is available before a formal version is published. Patient-level files stay within the ignored local `data/` tree.

Generated tables, figures and reports are in `outputs/phase02`. The exported UI previews use only a short non-identifier/non-outcome whitelist. The workbench never reads or exposes individual membership or exclusion files. All analyses are overall descriptions; actual cohort splitting, preprocessing estimation and modeling remain outside the authorized workflow.

[Clinical protocol](RESEARCH_PROTOCOL_DRAFT.md)
