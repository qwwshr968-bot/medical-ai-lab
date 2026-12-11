"""Test the Phase 4 boundaries and statistics without fitting real classifiers."""
import numpy as np
import pandas as pd
import pytest

from medical_ai_lab import partition, phase04_data, phase04_run, resumable, synthetic_jobs
from medical_ai_lab.cohort import BINARY
from medical_ai_lab.core import authorize, digest, write_json
from medical_ai_lab.phase04_metrics import score, select_c, validation_diagnostics
from medical_ai_lab.publication import fingerprints


def test_authorized_configuration_and_formal_entry_points(monkeypatch, tmp_path):
    config = phase04_data.approved_config()
    assert config["search_C"] == [.001, .01, .1, 1, 10, 100, 1000]
    assert config["logistic"] == {"penalty": "l2", "solver": "lbfgs", "fit_intercept": True,
                                 "class_weight": None, "max_iter": 2000, "tol": 1e-4,
                                 "random_state": 42, "warm_start": False}
    plan = phase04_run.task_plan(config)
    assert len(plan) == 45 and sum(kind == "fit" for _, _, kind, _ in plan) == 42
    assert plan[40:44] == [("selection", None, "select", None), ("dummy_final", 0, "fit", None),
                           ("lr_final", 0, "fit", None), ("validation", None, "evaluate", None)]
    assert all("forest" not in trial and "xgboost" not in trial for trial, _, _, _ in plan)
    with pytest.raises(PermissionError):
        authorize(scope="phase04_baseline", operation="fit")
    with pytest.raises(PermissionError, match="Synthetic"):
        resumable.reserve(resumable.demo(), resumable.FORMAL)
    with pytest.raises(PermissionError, match="Synthetic"):
        synthetic_jobs.execute(resumable.FORMAL, "ignored")
    changed = tmp_path / "config.yaml"
    changed.write_bytes(phase04_data.CONFIG.read_bytes().replace(b"lbfgs", b"saga"))
    monkeypatch.setattr(phase04_data, "CONFIG", changed)
    with pytest.raises(PermissionError, match="approved bytes"):
        phase04_data.approved_config()


def test_no_test_or_path_bypass_before_decode(monkeypatch):
    def fail_if_reached(*args, **kwargs):
        pytest.fail("Unauthorized path reached the Parquet decoder")

    monkeypatch.setattr(partition.pd, "read_parquet", fail_if_reached)
    for part, operation in [("test", "transform"), ("test", "fit"), ("validation", "fit"),
                            ("validation", "describe"), ("../raw/diabetic_data.csv", "fit")]:
        with pytest.raises(PermissionError):
            partition.read_development(part, operation)
    for path in [partition.PATHS["test"], "../cohort_v1/primary_cohort.parquet",
                 "../raw/diabetic_data.csv", "validation/../test_sealed/encounters.parquet"]:
        with pytest.raises(PermissionError):
            partition._read_verified(path)


def test_selection_uses_ap_and_tie_rule_on_complete_converged_trials():
    rows = [{"c": c, "fold": fold, "converged": True, "metrics": {"ap": ap, "auroc": auc}}
            for c, ap, auc, n in [(.001, .2, .6, 5), (.01, .200000004, .9, 5),
                                  (.1, .8, .99, 4), (1, .9, .8, 5)]
            for fold in range(1, n+1)]
    rows[-1]["converged"] = False
    result = select_c(rows, [.001, .01, .1, 1])
    assert result["selected_c"] == .001
    assert result["ineligible_candidates"] == [.1, 1]
    assert not result["used_validation"]
    rows[-1]["converged"] = True
    assert select_c(rows, [.001, .01, .1, 1])["selected_c"] == 1


def test_oof_rejects_incorrect_labels_and_patient_overlap():
    expected = pd.DataFrame({partition.ID: ["1", "2", "3", "4"], partition.GROUP: ["a", "a", "b", "b"],
                             "fold": [1, 1, 2, 2], "label": [0, 1, 0, 1]})
    prediction = expected.assign(probability=[.1, .4, .2, .8])
    actual = phase04_run.reconcile_oof(expected, [prediction.iloc[2:], prediction.iloc[:2]])
    pd.testing.assert_frame_equal(actual, prediction)
    bad_label = prediction.copy()
    bad_label.loc[1, "label"] = 0
    with pytest.raises(ValueError, match="labels"):
        phase04_run.reconcile_oof(expected, [bad_label])
    bad_group = prediction.copy()
    bad_group.loc[1, "fold"] = 2
    with pytest.raises(ValueError, match="isolation"):
        phase04_run.reconcile_oof(expected, [bad_group])
    with pytest.raises(ValueError, match="coverage"):
        phase04_run.reconcile_oof(expected, [prediction.iloc[:3]])


def test_constant_prior_metrics_and_technical_threshold():
    y = [0, 1, 0, 0, 1]
    p = [.2]*len(y)
    evaluated = validation_diagnostics(y, p, bins=10, threshold=.5)
    assert evaluated["ap"] == .4 and evaluated["auroc"] == .5
    assert evaluated["brier"] == pytest.approx(.28)
    assert evaluated["log_loss"] == pytest.approx(-(.4*np.log(.2) + .6*np.log(.8)))
    assert evaluated["calibration_intercept"] == pytest.approx(np.log((.4/.6)/(.2/.8)))
    assert evaluated["calibration_slope"] is None and len(evaluated["reliability"]) == 1
    assert not evaluated["reference"]["clinical_threshold"]
    assert evaluated["reference"]["precision"] is None
    assert evaluated["reference"]["threshold"] == .5 and evaluated["reference"]["fn"] == 2
    assert not evaluated["calibrator_applied"]
    with pytest.raises(ValueError, match="finite"):
        score(y, [0, 1, 1.01, 0, 0])


def test_formal_dependency_and_completed_checkpoint_survive_recovery(monkeypatch, tmp_path):
    monkeypatch.setattr(resumable, "FORMAL", tmp_path)
    with resumable.transaction(tmp_path) as db:
        db.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?)",
                   ("run", "", "", None, "{}", "frozen", "{}", "now", "active"))
        for sequence in range(3):
            db.execute("INSERT INTO tasks VALUES (?,?,?,?,?,?,?,'Pending',NULL,NULL)",
                       (f"task{sequence}", "run", "trial", sequence, "fit", None, sequence))
    task, attempt = resumable.claim(tmp_path, "run")
    artifact = tmp_path / resumable.relative_artifact(task, attempt)
    artifact.mkdir(parents=True)
    (artifact / "result.json").write_text("{}", encoding="utf-8")
    write_json(artifact / "COMPLETE.json",
               {"run": "run", "task": task["id"], "attempt": attempt, "config_sha256": "frozen",
                "identity_sha256": digest(b"{}"), "files": fingerprints(artifact)})
    resumable.finish(tmp_path, task, attempt)
    second, second_attempt = resumable.claim(tmp_path, "run")
    monkeypatch.setattr(resumable, "process_alive", lambda row: False)
    resumable.reconcile(tmp_path, "run")
    assert resumable.claim(tmp_path, "run") is None
    monkeypatch.setattr(resumable, "verify_run", lambda root, run: None)
    resumable.control(tmp_path, "run", "resume")
    retried, retry_attempt = resumable.claim(tmp_path, "run")
    assert (retried["id"], retried["id"] == second["id"]) == ("task1", True)
    assert retry_attempt != second_attempt
    first = resumable.inventory(tmp_path, "run")[0][0]
    assert first["current_attempt"] == attempt and first["state"] == "Completed"
    assert resumable.checkpoint(tmp_path, task, attempt)
    (artifact / "result.json").write_text("changed", encoding="utf-8")
    resumable.reconcile(tmp_path, "run")
    assert resumable.inventory(tmp_path, "run")[0][0]["state"] == "Invalidated"
