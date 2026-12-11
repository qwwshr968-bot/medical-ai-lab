"""Audit the completed tree models without refitting and without decoding Test."""
import numpy as np
import pandas as pd
import pytest

from medical_ai_lab.partition import GROUP,ID,read_json
from medical_ai_lab.phase04_data import DUMMY,LR
from medical_ai_lab.phase04_metrics import score
from medical_ai_lab.phase04_run import completed as phase04_complete
from medical_ai_lab.phase05_data import MODELS,OUT,EnsembleTrain,checked_lock
from medical_ai_lab.phase05_run import completed,status,validate_registered
from medical_ai_lab.phase05_tasks import check_equivalent,open_model
from medical_ai_lab.resumable import ENSEMBLE,inventory
from medical_ai_lab.uci_source import sha256


@pytest.fixture(scope="module")
def ensemble():
    lock = checked_lock()
    run,_,_ = status()
    assert run is not None
    return run,lock


def test_finalized_plan_binding_and_device_drift(ensemble):
    run, lock = ensemble
    tasks,attempts = inventory(ENSEMBLE,run["id"])
    assert len(tasks) == len(attempts) == 246 and all(t["state"]=="Completed" for t in tasks)
    assert sum(t["kind"]=="fit" for t in tasks) == 242
    assert validate_registered(run)["device"] == lock["config"]["device"]
    bad = run | {"config":run["config"].replace('"device":"cuda"','"device":"cpu"') if
                 lock["config"]["device"]=="cuda" else run["config"].replace('"device":"cpu"','"device":"cuda"')}
    with pytest.raises(PermissionError):
        validate_registered(bad)


def test_tree_oof_and_fold_preprocessor_identity(ensemble):
    run, lock = ensemble
    train = EnsembleTrain(lock["identity"]["data"])
    for family, name in MODELS.items():
        path = completed(run["id"],f"{family}_selection")
        result = read_json(path/"aggregates.json")
        assert len(result["folds"]) == 120 and len(result["search"]) == 24
        assert not result["selected"]["ineligible"] and not result["selected"]["used_validation"]
        assert all(r["oof_rows"]==63303 and r["oof_patients"]==45249 for r in result["search"])
        selected = pd.read_parquet(path / f"{family.upper()}_SELECTED_OOF.parquet")
        check_equivalent(train.expected,selected,"Train")
        assert selected.fold.equals(train.expected.fold)
        assert selected.groupby(GROUP).fold.nunique().max() == 1
        for r in result["folds"]:
            assert r["preprocessor_path"].startswith(f"fold_{r['fold']}/")
            assert r["preprocessor_sha256"] == train.identity["preprocessing_files"][r["preprocessor_path"]]
            assert r["reload_max_abs_difference"] <= lock["config"]["reload_absolute_tolerance"][family]


def test_saved_models_and_aligned_validation(ensemble):
    run, lock = ensemble
    root = completed(run["id"],"validation")
    historical = phase04_complete(lock["identity"]["previous"]["run"],"validation")
    base = pd.read_parquet(historical / f"{DUMMY}_validation.parquet")
    check_equivalent(base,pd.read_parquet(historical/f"{LR}_validation.parquet"),"Validation")
    evaluation = read_json(root/"result.json")
    assert len(evaluation["models"])==4 and evaluation["counts"]["records"]==13557
    assert not evaluation["test_decoded"] and not evaluation["test_scored"]
    for family, name in MODELS.items():
        val = pd.read_parquet(root / f"{name}_validation.parquet")
        check_equivalent(base,val,"Validation")
        diagnostic = next(m["validation"] for m in evaluation["models"] if m["model_id"]==name)
        assert score(val.label,val.probability)["ap"] == diagnostic["ap"]
        assert not diagnostic["calibrator_applied"]
        path = completed(run["id"],f"{family}_final",0)
        result = read_json(path/"result.json")
        file = path / result["model_file"]
        assert sha256(file)==result["model_sha256"] and val.model_sha256.eq(sha256(file)).all()
        model = open_model(file,family,result["device"],result["threads"])
        assert (model.n_features_in_ if family=="rf" else model.num_features())==173
        if family=="xgb":
            assert model.num_boosted_rounds()==result["parameters"]["n_estimators"]
