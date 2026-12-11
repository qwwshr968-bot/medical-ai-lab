"""Reconcile recorded real artifacts without retraining or opening Test."""
import joblib
import numpy as np
import pandas as pd
import pytest

from medical_ai_lab.phase04_data import DUMMY, LR, Train, check_lock
from medical_ai_lab.phase04_metrics import score
from medical_ai_lab.phase04_run import completed, registered, trial_id
from medical_ai_lab.partition import GROUP, ID, read_json
from medical_ai_lab.resumable import FORMAL, inventory
from medical_ai_lab.uci_source import sha256


@pytest.fixture(scope="module")
def baseline():
    lock = check_lock()
    row = registered()
    assert row is not None
    return row["id"], lock


def test_published_fit_counts_convergence_and_identity(baseline):
    run, lock = baseline
    tasks, attempts = inventory(FORMAL, run)
    assert len(tasks) == len(attempts) == 45
    assert all(task["state"] == "Completed" for task in tasks)
    assert sum(task["kind"] == "fit" for task in tasks) == 42
    selection = completed(run, "selection")
    winner = read_json(selection / "LR_MODEL_SELECTION.json")
    assert not winner["used_validation"] and not winner["ineligible_candidates"]
    rows = read_json(selection / "folds.json")["folds"]
    assert sum(row["c"] is not None for row in rows) == 35
    assert all(row["converged"] and row["reload_max_abs_difference"] == 0 for row in rows)
    assert lock["created_utc"] <= min(row["fit_started_utc"] for row in rows)
    for row in rows:
        if row["c"] is not None:
            assert row["preprocessor_path"] == f"fold_{row['fold']}/logistic/preprocessor.joblib"
            assert row["preprocessor_sha256"] == lock["identity"]["preprocessing_files"][row["preprocessor_path"]]
            assert row["input_features"] == 38 and row["coefficient_count"] == row["encoded_features"]
            assert {k: row["model_parameters"][k] for k in lock["config"]["logistic"]} == lock["config"]["logistic"]
            assert 0 < row["n_iter"] < 2000
        else:
            assert row["prior"] == row["fit_counts"]["event_rate"] and row["metrics"]["auroc"] == .5
    val = read_json(completed(run, "validation") / "result.json")
    assert val["selection_sha256"] == sha256(selection / "LR_MODEL_SELECTION.json")
    assert all(row["selection_sha256"] == val["selection_sha256"] and row["fit_started_utc"] >=
               winner["frozen_utc"] for row in val["models"])
    assert val["models"][1]["c"] == winner["selected_c"] and not val["test_scored"]


def test_oof_id_label_fold_and_probability_alignment_for_all_trials(baseline):
    run, lock = baseline
    expected = Train(lock["identity"]).expected
    root = completed(run, "selection")
    stats = read_json(root / "search.json")
    for c in (None, *lock["config"]["search_C"]):
        trial = trial_id(c)
        predicted = pd.read_parquet(root / f"oof_{trial}.parquet")
        keys = [ID, GROUP, "fold", "label"]
        pd.testing.assert_frame_equal(predicted[keys], expected[keys], check_dtype=False)
        assert len(predicted) == 63303 and predicted[ID].is_unique and predicted[GROUP].nunique() == 45249
        assert predicted.groupby(GROUP).fold.nunique().max() == 1
        metrics = score(predicted.label, predicted.probability)
        assert next(row["pooled"] for row in stats["candidates"] if row["trial"] == trial) == metrics


def test_final_models_coefficients_and_validation_predictions(baseline):
    run, lock = baseline
    evaluation = completed(run, "validation")
    val = read_json(evaluation / "result.json")
    assert (val["counts"]["records"], val["counts"]["patients"], val["counts"]["positive"]) == (
        13557, 9696, 1524)
    assert val["test_transformed"] is False
    paths = [completed(run, trial, 0) for trial in ("dummy_final", "lr_final")]
    for path, model_id, result in zip(paths, (DUMMY, LR), val["models"], strict=True):
        file = path / "model.joblib"
        assert sha256(file) == result["model_sha256"]
        model = joblib.load(file)
        assert result["reload_max_abs_difference"] == 0 and result["model_parameters"] == model.get_params()
        predicted = pd.read_parquet(evaluation / f"{model_id}_validation.parquet")
        assert predicted.model_id.eq(model_id).all() and predicted.model_sha256.eq(sha256(file)).all()
        actual = score(predicted.label, predicted.probability)
        assert {key: result["validation"][key] for key in actual} == actual
        assert not result["validation"]["calibrator_applied"]
        if model_id == DUMMY:
            assert np.all(predicted.probability.to_numpy() == 7054/63303)
            assert result["validation"]["calibration_slope"] is None and actual["ap"] == actual["event_rate"]
        else:
            table = pd.read_csv(path / "LR_COEFFICIENTS.csv")
            assert len(table) == len(model.coef_[0]) == 173 and table.source_field.nunique() == 38
            assert np.allclose(table.coefficient, model.coef_[0]) and np.allclose(table.exp_coefficient,
                                                                                np.exp(model.coef_[0]))
