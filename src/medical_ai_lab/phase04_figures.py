"""Publication figures from approved aggregate development results."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .phase04_data import DUMMY, LR
from .phase04_run import TECHNICAL_THRESHOLD

COLORS = {DUMMY: "#686d7a", LR: "#096d7a"}
ORANGE = "#b85c24"


def draw_all(folder, folds, search, results, coefficients, winner):
    folder.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "axes.titleweight": "bold",
                         "axes.spines.right": False, "axes.spines.top": False, "svg.fonttype": "none",
                         "axes.labelcolor": "#233345", "xtick.color": "#233345", "ytick.color": "#233345",
                         "figure.facecolor": "white", "axes.axisbelow": True}):
        _draw(folder, folds, search, results, coefficients, winner)


def _draw(folder, folds, search, results, coefficients, winner):
    def start(title, scope, *, size=(8.2, 4.9), left=.13):
        fig, ax = plt.subplots(figsize=size)
        fig.subplots_adjust(left=left, right=.965, top=.79, bottom=.15)
        fig.text(.05, .975, title, ha="left", va="top", color="#172b42", fontsize=15, weight="bold")
        fig.text(.05, .895, scope, ha="left", va="top", color="#50637a", fontsize=10)
        return fig, ax

    def save(fig, number, slug):
        for kind in ("png", "svg"):
            fig.savefig(Path(folder) / f"FIG{number:02d}_{slug}.{kind}", dpi=200, bbox_inches="tight", pad_inches=.2)
        plt.close(fig)

    def decorate(ax, xlabel, ylabel):
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.grid(axis="y", alpha=.24, color="#a6b1bc")

    cv_scope = "Train CV · split_v1 · M01_LR_L2"
    valid_scope = "Development Validation · split_v1 · 13,557 encounters"
    fig, ax = start("Patient-level Cross-validation Workflow", "split_v1 · baseline development", size=(10.2, 4.5))
    ax.set_axis_off()
    nodes = [
        (.14, .75, "Train\n63,303 encounters\n45,249 patients"),
        (.50, .75, "5 patient-grouped folds\nFold-fit rows → preprocessor and classifier\nHeld fold → out-of-fold probability"),
        (.85, .75, "Freeze C by mean fold AP\nRefit both models on Train"),
        (.85, .26, "Independent Validation\n13,557 encounters"),
        (.14, .26, "Sealed Test\nIntegrity checks only"),
    ]
    for x, y, label in nodes:
        ax.text(x, y, label, va="center", ha="center", transform=ax.transAxes, color="#233345",
                bbox={"boxstyle": "round,pad=.65", "facecolor": "#edf4f4", "edgecolor": "#85a4ab"})
    for left, right, y in [(.25, .34, .75), (.69, .73, .75)]:
        ax.annotate("", xy=(right, y), xytext=(left, y), xycoords="axes fraction",
                    arrowprops={"arrowstyle": "->", "color": COLORS[LR]})
    ax.annotate("", xy=(.85, .39), xytext=(.85, .62), xycoords="axes fraction",
                arrowprops={"arrowstyle": "->", "color": COLORS[LR]})
    save(fig, 1, "patient_cv_workflow")

    candidates = search.loc[search.c.notna()].sort_values("c")
    dummy = search.loc[search.c.isna()].iloc[0]
    lr_folds = folds.loc[folds.c.notna()]
    for number, metric, title, slug in [
        (2, "ap", "Mean Cross-validation AP across C Values", "cv_ap_across_c"),
        (3, "auroc", "Cross-validation AUROC across C Values", "cv_auroc_across_c"),
    ]:
        subtitle = f"{cv_scope} · Dummy mean {metric.upper()} {dummy[f'mean_cv_{metric}']:.4f}"
        fig, ax = start(title, subtitle)
        ax.errorbar(candidates.c, candidates[f"mean_cv_{metric}"], yerr=candidates[f"sd_cv_{metric}"],
                    color=COLORS[LR], fmt="o-", capsize=4, label="Fold mean ± 1 SD (descriptive)")
        ax.axvline(winner, color=ORANGE, lw=1.2, ls=":", label=f"Selected C = {winner:g}")
        ax.set_xscale("log")
        decorate(ax, "Inverse regularization strength C (log scale)", metric.upper())
        ax.legend(frameon=False, loc="best")
        save(fig, number, slug)

    fig, ax = start("Fold-level AP Distribution", "Train CV · split_v1 · paired folds across candidates")
    x = np.arange(8)
    labels = ["Dummy", *(f"{c:g}" for c in candidates.c)]
    for fold, rows in folds.groupby("fold"):
        rows = rows.sort_values("c", na_position="first")
        ax.plot(x, rows.metrics_ap, "o-", lw=1, label=f"Fold {fold}")
    ax.set_xticks(x, labels)
    decorate(ax, "M00_Dummy_Prior and M01_LR_L2 by C", "Average precision")
    ax.legend(frameon=False, ncol=5, loc="center right")
    save(fig, 4, "fold_ap_distribution")

    fig, ax = start("Regularization Strength and Coefficient Norm", cv_scope)
    for fold, rows in lr_folds.groupby("fold"):
        ax.plot(rows.c, rows.coefficient_l2_norm, "o-", lw=1.1, alpha=.48, color=COLORS[LR])
    means = lr_folds.groupby("c").coefficient_l2_norm.mean()
    ax.plot(means.index, means.values, "o-", color=COLORS[LR], label="Mean of five folds")
    ax.set_xscale("log")
    decorate(ax, "Inverse regularization strength C (log scale)", "L2 norm, excluding intercept")
    ax.legend(frameon=False)
    save(fig, 5, "regularization_coefficient_norm")

    for number, key, x, y, title, slug in [
        (6, "roc", "fpr", "tpr", "Validation ROC Curve", "validation_roc"),
        (7, "pr", "recall", "precision", "Validation Precision-Recall Curve", "validation_pr"),
    ]:
        fig, ax = start(title, valid_scope)
        for result in results:
            model = result["model_id"]
            values = result["validation"][key]
            metric = "auroc" if key == "roc" else "ap"
            ax.plot(values[x], values[y], color=COLORS[model], lw=1.8,
                    label=f"{model} · {metric.upper()} {result['validation'][metric]:.4f}")
        if key == "roc":
            ax.plot([0, 1], [0, 1], ls="--", color="#8291a3", label="No-information diagonal")
            decorate(ax, "False positive rate", "True positive rate")
        else:
            event_rate = results[0]["validation"]["event_rate"]
            ax.axhline(event_rate, ls="--", color="#8291a3", label=f"Event prevalence · {event_rate:.2%}")
            decorate(ax, "Recall", "Precision")
        ax.legend(frameon=False, loc="best")
        save(fig, number, slug)

    fig, ax = start("Validation Calibration Curve", valid_scope + " · raw probabilities")
    bins = [item for result in results for item in result["validation"]["reliability"]]
    ceiling = max(max(item["mean_predicted"], item["observed"]) for item in bins) * 1.13
    ax.plot([0, ceiling], [0, ceiling], ls="--", color="#8291a3", label="Perfect calibration")
    for result in results:
        model, values = result["model_id"], pd.DataFrame(result["validation"]["reliability"])
        ax.plot(values.mean_predicted, values.observed, "o-", color=COLORS[model],
                label=f"{model} · {len(values)} {'bin' if len(values) == 1 else 'bins'}")
    decorate(ax, "Mean predicted probability per bin", "Observed event proportion")
    ax.legend(frameon=False)
    save(fig, 8, "validation_reliability")

    fig, ax = start("Validation Predicted Risk Distribution", valid_scope + " · raw probabilities")
    for result in results:
        model, histogram = result["model_id"], result["validation"]["risk_histogram"]
        ax.stairs(np.asarray(histogram["counts"]) / 13557, histogram["edges"],
                  label=model, color=COLORS[model], lw=1.7)
    decorate(ax, "Predicted probability", "Share of Validation encounters per bin")
    ax.set_xlim(0, 1)
    ax.legend(frameon=False)
    save(fig, 9, "validation_risk_distribution")

    fig, ax = start("Validation Brier Score Comparison", valid_scope + " · lower is better")
    model_ids = [result["model_id"] for result in results]
    values = [result["validation"]["brier"] for result in results]
    bars = ax.bar(model_ids, values, color=[COLORS[model] for model in model_ids], width=.48)
    ax.bar_label(bars, fmt="%.5f", padding=4)
    ax.set_ylim(0, max(values)*1.20)
    decorate(ax, "", "Brier score")
    save(fig, 10, "validation_brier_comparison")

    fig, ax = start("Selected Logistic Regression Coefficients", f"Full Train · M01_LR_L2 · C = {winner:g}",
                    size=(10.6, 6.5), left=.32)
    shown = coefficients.loc[coefficients.coefficient.abs().nlargest(14).index].sort_values("coefficient")
    names = shown.encoded_feature.str.split("__", n=1).str[-1]
    ax.barh(names, shown.coefficient, color=np.where(shown.coefficient > 0, COLORS[LR], ORANGE))
    ax.axvline(0, color="#8291a3", lw=1)
    decorate(ax, "Penalized coefficient · encoded columns selected by absolute magnitude", "")
    save(fig, 11, "selected_lr_coefficients")

    fig, ax = start("Model Training Runtime", "Train · 42 classifier fits · elapsed estimator.fit time")
    rows = pd.concat([folds, pd.DataFrame(results)], ignore_index=True)
    by_model = rows.groupby("model_id").fit_seconds.sum().reindex(model_ids)
    bars = ax.bar(model_ids, by_model.values, color=[COLORS[model] for model in model_ids], width=.48)
    ax.bar_label(bars, fmt="%.3f s", padding=4)
    ax.set_ylim(0, by_model.max()*1.2)
    decorate(ax, "", "Total fit seconds")
    save(fig, 12, "model_training_runtime")

    fig, main = start("Validation Confusion Matrix at Reference Threshold 0.5",
                      valid_scope + " · " + TECHNICAL_THRESHOLD, size=(9.3, 5.4))
    main.remove()
    fig.subplots_adjust(left=.09, right=.98, top=.76, bottom=.15, wspace=.34)
    for i, result in enumerate(results, 1):
        ax = fig.add_subplot(1, 2, i)
        reference = result["validation"]["reference"]
        matrix = np.array([[reference["tn"], reference["fp"]], [reference["fn"], reference["tp"]]])
        ax.imshow(matrix, cmap="GnBu", vmin=0, vmax=matrix.sum())
        for row in range(2):
            for col in range(2):
                ax.text(col, row, f"{matrix[row, col]:,}", va="center", ha="center", fontsize=12,
                        color="white" if matrix[row, col] > matrix.sum()*.64 else "#172b42")
        ax.set(xticks=[0, 1], yticks=[0, 1], xlabel="Predicted class", ylabel="Observed class")
        ax.set_title(result["model_id"], fontsize=10)
    save(fig, 13, "validation_reference_threshold_confusion")
