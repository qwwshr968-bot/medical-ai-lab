"""Prediction metrics and development-only calibration diagnostics."""
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, log_loss, precision_recall_curve,
                             precision_score, roc_auc_score, roc_curve)
import statsmodels.api as sm


def score(y, p):
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    if set(np.unique(y)) != {0, 1} or p.shape != y.shape:
        raise ValueError("Bivariate outcomes and aligned probabilities required")
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Probabilities must be finite and in [0,1]")
    return {"ap": float(average_precision_score(y, p)), "auroc": float(roc_auc_score(y, p)),
            "brier": float(brier_score_loss(y, p)), "log_loss": float(log_loss(y, p, labels=[0, 1])),
            "mean_risk": float(p.mean()), "event_rate": float(y.mean()),
            "risk_quantiles": np.quantile(p, [0, .25, .5, .75, 1]).tolist()}


def validation_diagnostics(y, p, *, bins=10, threshold=.5):
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    results = score(y, p)
    linear = logit(np.clip(p, 1e-12, 1-1e-12))
    intercept = brentq(lambda offset: np.mean(expit(linear + offset)) - y.mean(), -100, 100)
    constant = np.ptp(p) == 0
    slope = None if constant else float(sm.GLM(
        y, np.column_stack((np.ones(len(y)), linear)), family=sm.families.Binomial()).fit().params[1])
    if slope is not None and not np.isfinite(slope):
        raise ValueError("Diagnostic calibration slope is nonfinite")
    boundaries = np.unique(np.quantile(p, np.linspace(0, 1, bins+1)))
    ids = np.searchsorted(boundaries[1:-1], p, side="right")
    reliability = []
    for number in np.unique(ids):
        mask = ids == number
        reliability.append({"bin": len(reliability)+1, "n": int(mask.sum()),
                            "mean_predicted": float(p[mask].mean()), "observed": float(y[mask].mean()),
                            "minimum": float(p[mask].min()), "maximum": float(p[mask].max())})
    emitted = p >= threshold
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, emitted, labels=[0, 1]).ravel())
    fpr, tpr, _ = roc_curve(y, p)
    pr, recall, _ = precision_recall_curve(y, p)
    lower, upper = np.histogram(p, bins=np.linspace(0, 1, 41))
    return results | {
        "calibration_intercept": float(intercept), "calibration_slope": slope,
        "calibration_slope_reason": "Not applicable: constant predictions" if constant else None,
        "calibration_definition": "Intercept with slope fixed to 1; slope from joint intercept+slope GLM",
        "calibration_bins_requested": bins, "reliability": reliability, "calibrator_applied": False,
        "roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist()}, "pr": {"precision": pr.tolist(), "recall": recall.tolist()},
        "risk_histogram": {"counts": lower.tolist(), "edges": upper.tolist()},
        "reference": {"threshold": threshold, "clinical_threshold": False, "tn": tn, "fp": fp,
                      "fn": fn, "tp": tp, "sensitivity": tp/(tp+fn), "specificity": tn/(tn+fp),
                      "precision": float(precision_score(y, emitted, zero_division=0)) if tp+fp else None,
                      "f1": float(f1_score(y, emitted, zero_division=0)),
                      "accuracy": float(accuracy_score(y, emitted))},
    }


def select_c(rows, candidates, tolerance=1e-8):
    means = {}
    for c in candidates:
        selected = [row for row in rows if row["c"] == c]
        if (len(selected) == 5 and {row["fold"] for row in selected} == set(range(1, 6))
                and all(row["converged"] and np.isfinite(row["metrics"]["ap"]) for row in selected)):
            means[c] = float(np.mean([row["metrics"]["ap"] for row in selected]))
    if not means:
        raise ValueError("No complete converged C candidate")
    maximum = max(means.values())
    winner = min(c for c, value in means.items() if maximum - value <= tolerance)
    return {"selected_c": winner, "mean_cv_ap": means[winner], "highest_mean_cv_ap": maximum,
            "tolerance": tolerance, "used_validation": False, "selection_boundary": winner in (
                min(candidates), max(candidates)), "ineligible_candidates": [c for c in candidates if c not in means]}
