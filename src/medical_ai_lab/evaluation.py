"""Binary performance and clustered resampling for synthetic validation."""
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve


def binary_arrays(y, p):
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    if y.ndim != 1 or y.size == 0 or y.shape != p.shape or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected nonempty, aligned binary labels and scores")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Probabilities must lie in [0,1]")
    return y.astype(bool), p


def ratio(numerator, denominator) -> float | None:
    return float(numerator / denominator) if denominator else None


def metrics(y, p, threshold: float) -> dict:
    y, p = binary_arrays(y, p)
    if not 0 < threshold < 1:
        raise ValueError("Threshold must lie in (0,1)")
    positive = p >= threshold
    tp = int(np.sum(y & positive))
    tn = int(np.sum(~y & ~positive))
    fp = int(np.sum(~y & positive))
    fn = int(np.sum(y & ~positive))
    ranked = y.any() and not y.all()
    return {
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "sensitivity": ratio(tp, tp + fn), "specificity": ratio(tn, tn + fp),
        "precision": ratio(tp, tp + fp), "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "auroc": float(roc_auc_score(y, p)) if ranked else None,
        "average_precision": float(average_precision_score(y, p)) if ranked else None,
        "brier": float(np.mean((p - y) ** 2)),
    }


def curves(y, p) -> dict:
    y, p = binary_arrays(y, p)
    observed, predicted = calibration_curve(y, p, n_bins=6, strategy="quantile")
    result = {"calibration": {"predicted": predicted.tolist(), "observed": observed.tolist()}}
    if y.any() and not y.all():
        fpr, tpr, _ = roc_curve(y, p)
        precision, recall, _ = precision_recall_curve(y, p)
        result.update(roc={"fpr": fpr.tolist(), "tpr": tpr.tolist()},
                      pr={"recall": recall.tolist(), "precision": precision.tolist()})
    return result


def decision_curve(y, p, thresholds) -> list[dict]:
    y, p = binary_arrays(y, p)
    prevalence = float(y.mean())
    rows = []
    for threshold in thresholds:
        if not 0 < threshold < 1:
            raise ValueError("DCA threshold must lie in (0,1)")
        positive = p >= threshold
        odds = threshold / (1 - threshold)
        rows.append({"threshold": threshold,
                     "model": float(np.mean(y & positive) - np.mean(~y & positive) * odds),
                     "treat_all": prevalence - (1 - prevalence) * odds, "treat_none": 0.0})
    return rows


def cluster_draws(groups, *, seed: int, replicates: int):
    groups = np.asarray(groups)
    if groups.ndim != 1 or not groups.size or pd.isna(groups).any() or replicates < 1:
        raise ValueError("Bootstrap requires nonempty patient groups and positive replicates")
    _, inverse = np.unique(groups, return_inverse=True)
    clusters = [np.flatnonzero(inverse == i) for i in range(inverse.max() + 1)]
    rng = np.random.default_rng(seed)
    for sample in rng.integers(len(clusters), size=(replicates, len(clusters))):
        yield np.concatenate([clusters[i] for i in sample])


def bootstrap_auc(y, p, groups, *, seed: int, replicates: int) -> dict:
    y, p = binary_arrays(y, p)
    if len(groups) != len(y):
        raise ValueError("Patient groups must align with rows")
    values = [roc_auc_score(y[idx], p[idx])
              for idx in cluster_draws(groups, seed=seed, replicates=replicates)
              if y[idx].any() and not y[idx].all()]
    return {"requested": replicates, "valid": len(values),
            "percentile_ci95": np.percentile(values, [2.5, 97.5]).tolist() if values else None}
