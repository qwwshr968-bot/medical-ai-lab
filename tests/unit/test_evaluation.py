import numpy as np
import pytest

from medical_ai_lab.evaluation import bootstrap_auc, cluster_draws, curves, decision_curve, metrics


def test_known_classification_metrics():
    result = metrics([0, 0, 1, 1], [0.1, 0.8, 0.4, 0.9], 0.5)
    assert result == pytest.approx({
        "tn": 1, "fp": 1, "fn": 1, "tp": 1, "sensitivity": 0.5, "specificity": 0.5,
        "precision": 0.5, "f1": 0.5, "auroc": 0.75, "average_precision": 5 / 6, "brier": 0.255,
    })


def test_dca_with_treat_all_and_none():
    rows = decision_curve([0, 0, 1, 1], [0.1, 0.8, 0.4, 0.9], [0.2, 0.6])
    assert rows[0] == pytest.approx({"threshold": 0.2, "model": 0.4375,
                                     "treat_all": 0.375, "treat_none": 0})
    assert rows[1] == pytest.approx({"threshold": 0.6, "model": -0.125,
                                     "treat_all": -0.25, "treat_none": 0})
    with pytest.raises(ValueError):
        decision_curve([0, 1], [0.0, 1.0], [1.0])


def test_empty_class_and_zero_denominators():
    result = metrics([0, 0], [0.05, 0.07], 0.5)
    assert all(result[key] is None for key in ("sensitivity", "precision", "f1", "auroc",
                                               "average_precision"))
    assert result["specificity"] == 1
    assert "roc" not in curves([0, 0], [0.1, 0.0])
    assert metrics([1, 1], [0.5, 0.0], 0.5)["tp"] == 1
    for y, scores in (([], []), ([0, 1], [0.5]), ([0, 2], [0.1, 0.2]), ([0], [np.nan])):
        with pytest.raises(ValueError):
            metrics(y, scores, 0.5)


def test_patient_bootstrap_preserves_cluster_multiplicity():
    group = ["a", "a", "b", "b", "c"]
    draws = list(cluster_draws(group, seed=24, replicates=40))
    again = list(cluster_draws(group, seed=24, replicates=40))
    for draw, same in zip(draws, again, strict=True):
        np.testing.assert_array_equal(draw, same)
        count = np.bincount(draw, minlength=5)
        assert count[0] == count[1] and count[2] == count[3]
        assert count[0] + count[2] + count[4] == 3
    result = bootstrap_auc([0, 0, 1, 1, 1], [0.2, 0.2, 0.8, 0.9, 1.0], group,
                           seed=24, replicates=40)
    assert result["percentile_ci95"] == [1, 1]
    assert 0 < result["valid"] < result["requested"]
