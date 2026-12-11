"""Recheck real task artifacts and preserve the upstream research history."""
import numpy as np
import pandas as pd
import pytest

from medical_ai_lab.core import ROOT
from medical_ai_lab.partition import GROUP,ID,read_json
from medical_ai_lab.phase07c_data import OUT,PRIVATE,checked_lock,load_study,prior_files
from medical_ai_lab.phase07c_engine import CHECKPOINTS,read_checkpoint,scoped_engine,status
from medical_ai_lab.uci_source import sha256


def test_historical_fingerprints_and_patient_disjoint_shap_evidence():
    lock=checked_lock()
    data=load_study(lock)
    prior=read_json(OUT/"PHASE07C_INTEGRITY_AUDIT.json")
    assert prior_files()==prior["historical"]
    assert len(prior["reference"])==15 and max(x["replay_max_abs"] for x in prior["reference"])<=1e-12
    run,tasks,attempts=status()
    assert len(tasks)==167 and len(attempts)>=167 and all(t["state"]=="Completed" for t in tasks)
    for fold in range(1,6):
        held=data.held(fold)
        assert data.frame.iloc[held][GROUP].nunique()==1000
        assert not set(data.frame.iloc[held][GROUP])&set(data.frame.loc[data.background(fold),GROUP])
    path,note=read_checkpoint(scoped_engine(),run["id"],"shap","xgb",1,1)
    assert note["errors"]["original_max"]<=5e-5 and note["errors"]["probability_max"]<=1e-5
    with np.load(path/"CONTRIBUTIONS.npz",allow_pickle=False) as array:
        np.testing.assert_array_equal(array["indices"],data.held(1,1))
        np.testing.assert_allclose(array["encoded"].sum(axis=1),array["original"].sum(axis=1),atol=1e-12)
    with pytest.raises(PermissionError):
        scoped_engine().verify_run(ROOT,run["id"])


def test_ablation_oof_alignment_and_paired_patient_draws():
    public=read_json(OUT/"MODEL_ARTIFACT_MANIFEST.json")
    p=ROOT/public["private_ablation_predictions"]
    assert sha256(p)==public["private_ablation_sha256"]
    oof=pd.read_parquet(p)
    assert oof.arm.nunique()==20 and oof.groupby("arm").size().eq(63303).all()
    identity=oof.loc[oof.arm.eq("lr_ADD_E"),[ID,GROUP,"label","fold"]].reset_index(drop=True)
    for _,rows in oof.groupby("arm"):
        pd.testing.assert_frame_equal(rows[[ID,GROUP,"label","fold"]].reset_index(drop=True),identity)
    with np.load(p.parent/"PAIRED_DRAWS.npz",allow_pickle=False) as draws:
        assert draws["draws"].shape==(2000,20,2) and np.isfinite(draws["draws"]).all()
    boot=pd.read_csv(OUT/"PAIRED_BOOTSTRAP_RESULTS.csv")
    assert len(boot)==36 and boot.valid_replicates.eq(2000).all()
    private=pd.read_parquet(PRIVATE/"INDIVIDUAL_CASE_IDENTITIES.parquet")
    public_cases=read_json(OUT/"INDIVIDUAL_EXPLANATIONS.json")["cases"]
    assert len(private)==len(public_cases)==24
    assert all(ID not in c and GROUP not in c for c in public_cases)
