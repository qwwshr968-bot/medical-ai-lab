"""Check and render Random Forest TreeSHAP in probability space."""
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import shap

from .core import LABEL
from .data import FEATURES


def explain_forest(model, train, validation, *, rows: int, seed: int, directory) -> dict:
    pre = model.named_steps["pre"]
    estimator = model.named_steps["estimator"]
    names = pre.get_feature_names_out().tolist()
    background = pre.transform(train[list(FEATURES)].sample(n=min(64, len(train)),
                                                             random_state=seed))
    values = pre.transform(validation[list(FEATURES)].head(rows))
    explainer = shap.TreeExplainer(estimator, data=background, model_output="probability",
                                   feature_perturbation="interventional")
    explanation = explainer(values)
    if explanation.values.shape != (len(values), len(names), 2):
        raise ValueError(f"Unexpected SHAP shape {explanation.values.shape}")
    positive = shap.Explanation(values=explanation.values[:, :, 1],
                                base_values=explanation.base_values[:, 1],
                                data=values, feature_names=names)
    expected = estimator.predict_proba(values)[:, 1]
    reconstructed = positive.base_values + positive.values.sum(axis=1)
    np.testing.assert_allclose(reconstructed, expected, rtol=0, atol=1e-6)
    for plot, args in (
        (shap.plots.bar, (positive,)), (shap.plots.beeswarm, (positive,)),
        (shap.plots.waterfall, (positive[0],)),
    ):
        try:
            plot(*args, max_display=min(8, len(names)), show=False)
            plt.gcf().text(0.5, 0.015, LABEL, ha="center", fontsize=8)
            plt.gcf().suptitle("Positive-class probability", fontsize=10, y=0.98)
            plt.gcf().savefig(directory / f"synthetic_shap_{plot.__name__}.png", dpi=130,
                              bbox_inches="tight")
        finally:
            plt.close("all")
    return {"space": "Probability", "shape": list(positive.shape), "features": names,
            "maximum_additivity_error": float(np.max(np.abs(expected - reconstructed))),
            "example_base": float(positive.base_values[0]), "example_prediction": float(expected[0]),
            "mean_abs_contribution": np.abs(positive.values).mean(axis=0).tolist()}
