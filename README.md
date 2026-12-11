# Medical AI Lab

Independent Research Project 002

Interpretable and Calibrated Machine Learning for 30-Day Hospital Readmission Risk Prediction in Patients with Diabetes.

- Research Use Only.
- Internal Holdout Evaluation.
- Not Externally Validated.
- Phase 0–8 Completed.
- Clinical Research Prototype Under Development.

[English research portfolio](ZHENG_ZEGEN_Medical_AI_Research_Portfolio.pdf) · [Aggregate results and figures](results/)

The final cohort comprised 90,374 encounters from 64,641 patients. Models used 38 discharge-time predictors, patient-grouped cross-validation, and a locked patient-separated holdout. Test AP was 0.1104 for Dummy, 0.1915 for logistic regression, 0.1957 for random forest, and 0.1959 for XGBoost.

## Data and reproducibility

Obtain the historical dataset directly from [UCI](https://doi.org/10.24432/C5230J) under CC BY 4.0. The study used 1999–2008 US hospital data and a database-recorded readmission outcome. Generalization requires external and temporal validation. Observational associations and model explanations do not establish causal effects.

The src directory contains the research pipeline and Streamlit workbench. The configs, docs and scripts directories contain study configurations, protocols and entry points. The tests directory contains automated checks, including tests that require governed local artifacts.

Use Python 3.12, install requirements-lock.txt in a virtual environment, and run python scripts/serve.py for the local workbench. See the [analysis plan](docs/PHASE08_STATISTICAL_ANALYSIS_PLAN.md) and [reproducibility guide](docs/REPRODUCIBILITY.md).
