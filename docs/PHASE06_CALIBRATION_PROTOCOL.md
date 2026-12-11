# Baseline 001 · Phase 6 development calibration

This extension preserves the cohort, locked input schema, patient split and base models from [protocol v0.4](RESEARCH_PROTOCOL_DRAFT.md) and the [Phase 5 protocol](PHASE05_EXPERIMENT_PROTOCOL.md).

Predictor availability at discharge was assumed based on the original dataset documentation. As individual medication and coding timestamps were unavailable, the temporal availability of all predictors could not be independently verified.

## Calibration design

The ideal design is nested patient-grouped cross-fitting. Within every outer training subset, use fresh grouped inner folds for preprocessing and hyperparameter selection. Fit each outer base estimator on that outer training subset. Predict its held-out patients once. Fit the mapping on the resulting outer predictions.

Phase 6 authorizes calibration and excludes new ensemble fitting. A full five-outer × five-inner reconstruction of the existing seven Logistic, 24 RF and 24 XGBoost candidate searches would require 1,375 inner classifier fits and 15 outer refits, plus fresh subset-specific preprocessing. The observed Phase 5 training budget also makes this materially more costly than a probability-only analysis. The preregistered alternative consumes archived selected-model grouped Train OOF probabilities. Every scored patient was absent from the corresponding fold fit and its preprocessor. The five folds also informed candidate selection, so this calibration input remains selection-dependent. Its probabilities reflect smaller fold-trained models while the mappings are evaluated on probabilities from the full-Train models. The independent development Validation cohort supports a limited comparison of the frozen mappings. It has already been used for Phase 5 comparison and is not a final Test.

Fit two unweighted maps per active model. Sigmoid uses an unpenalized likelihood fit of logit(P) with input clipping at 1e-12 and an intercept. Isotonic uses nondecreasing least squares with endpoint clipping. Dummy is a constant reference. Freeze both mappings and verify their serialized hashes before loading the evaluation labels in the execution path. Neither mapping nor a winner is chosen using Validation. Keep applied probabilities in private local storage.

Measure AP, AUROC, Brier, Log Loss, mean risk, fixed-slope calibration intercept and jointly evaluated logistic diagnostic slope. Reliability and observed ECE use 10 empirical quantile bins per prediction variant, retaining equal scores together by deduplicating boundaries. ECE is the bin-count weighted mean absolute calibration gap. Report actual bins. Variation in bin boundaries makes ECE descriptive. Use 2,000 paired patient-cluster bootstrap samples, seed 42, for Brier and log-loss changes versus each model's raw probabilities. Resampling retains all encounters of a drawn patient. Intervals are pointwise and conditional on the fixed mappings and archived predictions. No hypothesis test or performance-based selection.

## Decision curves

Outcomes and probabilities refer to Validation encounters. With action if probability is at least pt, net benefit is TP/N − FP/N × pt/(1−pt). Plot original, sigmoid and isotonic variants for each active model alongside Treat-all and Treat-none over 0.01 to 0.99 in steps of 0.01. Show 0.01–0.30 as a readability zoom and tabulate exploratory points 0.05, 0.10, 0.15, 0.20 and 0.30. Threshold 0.50 is the technical classification reference. Neither these ranges nor any observed net benefit constitute a clinical threshold or an intervention effect. A clinical action, plausible threshold range, capacity and costs require separate approval and prospective evaluation.

## Optimization boundary

Use Train only for descriptive feature and missingness review. The optimization draft cannot launch a training job. All feature variants require a separate schema, renewed timing review and separately approved experiment. Phase 6 uses no Test feature or outcome decoding, base-model fits, threshold optimization, SHAP or new hyperparameter search.

[Calibration methodology](https://pubmed.ncbi.nlm.nih.gov/31842878/) · [Calibration curves and monotonic ties](https://scikit-learn.org/1.7/modules/calibration.html) · [Decision curve methodology](https://pmc.ncbi.nlm.nih.gov/articles/PMC6123195/)
