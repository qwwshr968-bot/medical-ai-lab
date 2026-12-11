"""Reconcile completed clinical outcomes with the frozen plans without fitting."""
import json

import numpy as np
import pandas as pd
import pytest

from medical_ai_lab.core import ROOT
from medical_ai_lab.partition import ID,GROUP,read_json
from medical_ai_lab.phase07b_data import NestedData,OUT,checked_lock,membership_sha
from medical_ai_lab.phase07b_metrics import align_outer
from medical_ai_lab.phase07b_publish import verify_history
from medical_ai_lab.phase07b_run import completed,status,validate_registered
from medical_ai_lab.uci_source import sha256


def test_effective_nested_checkpoint_and_historical_scope():
    lock=checked_lock()
    run,tasks,attempts=status()
    assert len(tasks)==len(attempts)==366 and all(row["state"]=="Completed" for row in tasks)
    assert sum(t["kind"]=="inner_fit" for t in tasks)==300
    assert sum(t["kind"]=="outer_fit" for t in tasks)==40
    assert validate_registered(run)["device"]==lock["config"]["device"]
    invalid=json.loads(run["config"])
    invalid["device"]="cuda" if invalid["device"]=="cpu" else "cpu"
    with pytest.raises(PermissionError):
        validate_registered(run|{"config":json.dumps(invalid)})
    assert verify_history()["phase04_phase06_files_unchanged"]


def test_completed_predictions_and_transform_fit_identities():
    lock=checked_lock()
    data=NestedData(lock)
    evidence=read_json(OUT/"MODEL_ARTIFACT_MANIFEST.json")
    path=ROOT/evidence["oof_artifact"]
    assert sha256(path)==evidence["oof_sha256"]
    pred=pd.read_parquet(path)
    assert len(pred)==8*63303 and pred.arm.nunique()==8
    for arm,rows in pred.groupby("arm"):
        aligned=align_outer(data.outer,rows,arm)
        assert aligned[GROUP].nunique()==45249 and aligned[ID].is_unique and aligned.label.sum()==7054
    for arm in ("A_XGB","B_LR","C_XGB","REF_RF"):
        for outer in range(1,6):
            artifact=completed(evidence["run"],arm,outer,0)
            result=read_json(artifact/"result.json")
            fit,held=data.masks(outer,0)
            assert result["preprocessor"]["fit_sha256"]==membership_sha(data.frame.loc[fit])
            assert result["preprocessor"]["held_sha256"]==membership_sha(data.frame.loc[held])
            key=result["preprocessor"]["path"]
            assert sha256(ROOT/key/"preprocessor.joblib")==result["preprocessor"]["preprocessor_sha256"]
            assert not set(data.frame.loc[fit,GROUP])&set(data.frame.loc[held,GROUP])
    for outer in range(1,6):
        for inner in range(1,4):
            artifact=completed(evidence["run"],"A_XGB_A0",outer,inner)
            result=read_json(artifact/"result.json")
            fit,held=data.masks(outer,inner)
            assert result["preprocessor"]["fit_sha256"]==membership_sha(data.frame.loc[fit])
            assert result["preprocessor"]["held_sha256"]==membership_sha(data.frame.loc[held])


def test_all_paired_draws_and_selected_arms_are_published():
    evidence=read_json(OUT/"MODEL_ARTIFACT_MANIFEST.json")
    path=ROOT/evidence["bootstrap_draw_artifact"]
    assert sha256(path)==evidence["bootstrap_draw_sha256"]
    with np.load(path,allow_pickle=False) as loaded:
        assert loaded["draws"].shape==(2000,8,2) and np.isfinite(loaded["draws"]).all()
    study=read_json(OUT/"NESTED_RESULTS.json")
    assert len(study["choices"])==25 and all(s["selection_source"]=="inner_only" for s in study["choices"])
    for v in study["intervals"]:
        assert v["valid_replicates"]+v["invalid_replicates"]==2000
