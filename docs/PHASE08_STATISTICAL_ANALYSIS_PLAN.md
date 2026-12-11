# Phase 8 statistical analysis plan

Baseline 001 · Internal Holdout Evaluation · Research Use Only · Not External Clinical Validation

## Setting and model roles

Use the existing patient-separated internal holdout from cohort_v1 and split_v1. Reuse the archived Phase 4 and Phase 5 full-Train estimators, exact Phase 3 dataset-specific preprocessing pipelines and 38 approved discharge-time fields. XGBoost is the primary candidate. Prespecified references are regularized logistic regression (LR), Random Forest (RF) and the uninformed Dummy prior. The four original probability outputs form the main analysis. The only secondary variant is the frozen Phase 6 LR isotonic map fitted on selected candidate Train OOF predictions. Its family and final LR SHA-256 must match. Development Validation informed calibration comparisons. Archived Train OOF model choice has selection dependence. There is no holdout-driven change to the registered models.

## Evaluation

AP is primary and uses non-interpolated, tie-aware step integration. AUROC uses half credit for ties. Report Brier, log loss, predicted risk and observed rate. Brier skill is one minus the model Brier divided by the score from the frozen Train-prior Dummy. Reliability uses the Phase 6 unique quantile-cut rule, up to ten bins, and includes bin-specific records and events. Calibration-in-the-large is the fitted offset intercept at slope one. Joint intercept and slope come from a separate logistic calibration regression, with an undefined joint fit for constant predicted log odds. These are diagnostics applied to fixed predictions.

Draw 5,000 bootstrap samples of patients with replacement using seed 42 and retain all encounter counts and labels in each drawn cluster. Use the identical draws and multiplicities for all models, subgroups, clinical summaries and threshold contrasts. Percentile 95% intervals condition on the frozen predictor. Report valid and invalid counts. A draw with an absent outcome class cannot estimate AP or AUROC. Brier and log loss require at least one encounter. Precision, sensitivity and other ratio metrics have their respective zero-denominator guards. The only primary contrast is pooled AP for raw XGBoost minus raw LR. AUROC and Brier are secondary for that same pair. RF minus LR, XGBoost minus RF, and mapped minus original LR are additional descriptive comparisons. All reported intervals are marginal. No multiplicity-adjusted declarations or equivalence claims are planned.

Decision curves use the Phase 6 threshold grid from 1% through 99%, with the 1–30% view and paired uncertainty at 5%, 10%, 15%, 20% and 30%. Compare each clinical prediction option with treat-all and treat-none using the same weighted groups. Technical reporting threshold is 50%. The other fixed operating points are exploratory. Prediction equals or exceeds a threshold when called positive. Report absolute net benefit, incremental benefit over each default, and decision counts and rates. Clinical deployment and operating-point selection are separate decisions.

## Subgroups and clinical replication

Use encounter-recorded age, sex and race only for performance summaries. The age bands are 20–49, 50–69, 70–89 and 90–99, with original age intervals retained separately. For each sensitive variable keep unrecorded, unknown/invalid and unexpected documented values distinguishable. The source category Other is retained as recorded. Race is excluded from all prediction inputs. Never delete groups from the subgroup table. Below 20 events or nonevents, 50 patients, or 15 event-bearing or nonevent-bearing patient clusters, report available local descriptive counts and mean predictions, with precision and discrimination marked insufficient. Preserve empty groups. For eligible groups, label AP or AUROC interval widths of at least 0.20 as wide. Each row includes prevalence, AP relative to prevalence, and eligible diagnostic and threshold intervals. Use no groupwise significance screening. Equal discrimination cannot establish fairness, and prevalence differences affect AP.

Descriptively replicate the Phase 7C prior-inpatient gradient using 0, 1, 2 and 3 or more prior encounters. Summarize HbA1c and serum glucose by unmeasured/unrecorded, measured-normal, measured-abnormal and unresolved. Report observed rates with patient-cluster intervals and mean model scores. Compare with archived Train counts. Follow the same source definitions without refitting any clinical association model.

## Interpretation

Compare results by development Validation, fixed Train outer OOF and one-time internal Test, preserving distinct denominators and workflow. The source covers US encounters from 1999–2008. It does not support reliable dates, site-level external splits or complete cross-institution outcome capture. It measures recorded early readmission, and predictor availability at discharge follows the approved data-dictionary assumption without patient-level timestamps. Clinical workflow utility and independent external or temporal transport require new evidence.

- [BMJ clinical prediction evaluation](https://www.bmj.com/content/384/bmj-2023-074820)
- [Decision curve analysis methodology](https://pmc.ncbi.nlm.nih.gov/articles/PMC6777022/)
