"""Holdout guard rails and independently calculated statistical invariants."""
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, roc_auc_score

from medical_ai_lab import phase08_access as access
from medical_ai_lab.partition import read_development
from medical_ai_lab.phase08_metrics import (calibration, ci, classify, decision, patient_draws, resampled,
                                            subgroup_counts, subgroup_labels, weighted_offset, weighted_ranks)


def test_pre_unseal_denies_operations_and_no_protocol(tmp_path,monkeypatch):
    monkeypatch.setattr(access,"LOCK",tmp_path/"NO_LOCK.json")
    monkeypatch.setattr(access.pd,"read_parquet",lambda *a,**k:pytest.fail("Pre-unseal attempt reached a decoder"))
    for operation in ("fit","fit_transform","search","calibration_fit","describe","transform"):
        with pytest.raises(PermissionError):
            access.holdout(operation,"invalid")
    with pytest.raises(PermissionError):
        read_development("test","transform")


def test_weighted_patient_ranks_match_tied_sklearn_estimators():
    code=np.array([0,0,1,1,2,3])
    y=np.array([0,1,1,0,0,1])
    p=np.array([.2,.6,.6,.2,.4,.9])
    patients=np.array([[2,3,1,2],[0,1,2,3]])
    result=np.column_stack(weighted_ranks(y,p,patients[:,code]))
    expected=[[average_precision_score(y,p,sample_weight=w[code]),roc_auc_score(y,p,sample_weight=w[code])]
              for w in patients]
    np.testing.assert_allclose(result,expected,rtol=0,atol=1e-13)
    _,same=patient_draws(["a","a","b","c"],17,42)
    assert same.shape==(17,3) and np.all(same.sum(axis=1)==3)
    np.testing.assert_array_equal(same,patient_draws(["a","a","b","c"],17,42)[1])


def test_ap_and_auc_draws_invalid_when_one_class_and_interval_only_uses_finite():
    ap,auc=weighted_ranks(np.array([0,1]),np.array([.1,.8]),np.array([[0,3],[3,0],[0,0],[1,1]]))
    assert np.isnan(ap[:3]).all() and np.isnan(auc[:3]).all()
    assert ci(1,ap,4,2.5,97.5)=={"value":1.,"lower_95":1.,"upper_95":1.,"valid_replicates":1,"invalid_replicates":3}


def test_calibration_offset_is_distinct_from_joint_and_constant_is_undefined():
    y=np.array([0,0,1,0,1,0,1,1,1,0])
    p=np.array([.03,.08,.12,.22,.23,.25,.32,.44,.6,.69])
    summary,bins=calibration(y,p)
    assert abs(expit(logit(p)+summary["calibration_in_the_large"]).mean()-y.mean())<1e-12
    assert summary["joint_calibration_intercept"]!=pytest.approx(summary["calibration_in_the_large"])
    assert sum(b["events"] for b in bins)==y.sum()
    summary,_=calibration(y,np.full(len(y),.2))
    assert np.isnan(summary["calibration_slope"]) and summary["effective_bins"]==1


def test_batched_offset_and_fixed_metrics_equal_independent_repeated_rows():
    cfg=access.plan()
    cfg["bootstrap"]["chunk"]=2
    y=np.array([0,1,0,1,1])
    p=np.array([.03,.5,.12,.51,.71])
    codes=np.array([0,0,1,2,3])
    draws=np.array([[2,1,1,1],[1,1,2,2]],dtype=np.uint16)
    actual=resampled(y,p,codes,draws,cfg,fair=True)
    for draw,i in zip(draws,range(len(draws))):
        indices=np.repeat(np.arange(len(y)),draw[codes])
        expected,bins=calibration(y[indices],p[indices])
        assert actual["calibration_in_the_large"][i]==pytest.approx(expected["calibration_in_the_large"],abs=1e-9)
        assert actual["precision_0.50"][i]==classify(y[indices],p[indices],[.5])[0]["precision"]


def test_decision_curve_uses_probability_odds_and_paired_default_difference():
    cfg=access.plan()
    cfg["bootstrap"]["replicates"]=6
    cfg["dca"]["interval_percent"]=[20]
    p=np.array([.20,.30,.40,.12])
    y=np.array([1,0,1,0])
    p_frame=pd.DataFrame({m:p for m in ("LR","RF","XGBoost","LR_Isotonic")})
    code,draws=patient_draws(["a","a","b","c"],6,42)
    rows,ci_rows,receipt=decision(y,p_frame,code,draws,cfg)
    row=next(r for r in rows if r["model"]=="LR" and r["threshold"]==.20)
    assert row["net_benefit"]==.4375 and row["delta_all"]==.0625
    np.testing.assert_allclose(receipt["LR|20|treat_none"]-receipt["Treat all|20|treat_none"],
                               receipt["LR|20|treat_all"])
    assert any(r["model"]=="LR" and r["contrast"]=="treat_all" and r["valid_replicates"]==6 for r in ci_rows)


def test_unknown_unrecorded_and_documented_other_are_distinct_and_rare_rules_apply():
    cfg=access.plan()
    frame=pd.DataFrame({"age":["[40-50)","[50-60)","[90-100)","?"],
                        "race":["Other","?","Unknown/Invalid","Caucasian"],
                        "gender":["Male","Unknown/Invalid","Female",None]})
    labels=subgroup_labels(frame,cfg)
    np.testing.assert_array_equal(labels["race"]["Other"],[1,0,0,0])
    np.testing.assert_array_equal(labels["race"]["Unrecorded"],[0,1,0,0])
    assert labels["race"]["Unknown/Invalid"].sum()==1 and labels["race"]["Asian"].sum()==0
    assert labels["age"]["20–49"].sum()==1 and labels["age"]["90–99"].sum()==1
    r=cfg["subgroups"]
    assert subgroup_counts(np.array([0,1]),np.array([0,1]),r)["status"]=="insufficient for estimation"
    assert subgroup_counts(np.array([],int),np.array([],int),r)["status"]=="empty"


def test_model_and_probability_columns_never_include_governance_or_race():
    from medical_ai_lab.clinical_features import schema
    pred=schema()["numeric"]+schema()["categorical"]
    assert len(pred)==38
    assert not any(k in pred for k in ("patient_nbr","encounter_id","race","readmission_early_binary","readmitted"))


def test_only_frozen_transform_is_called_for_tree_inference(tmp_path,monkeypatch):
    from scipy.sparse import csr_matrix
    from types import SimpleNamespace
    p=tmp_path/"processor.joblib"
    p.write_bytes(b"technical placeholder")
    mapping=tmp_path/"feature_names.csv"
    content=pd.DataFrame({"encoded_feature":[f"x{i}" for i in range(173)],"source_field":["x"]*173})
    content.to_csv(mapping,index=False)
    def denied(*_):
        pytest.fail("Holdout reached a fitting method")
    pipeline=SimpleNamespace(transform=lambda frame:csr_matrix((len(frame),173),dtype=np.float32),
                             fit=denied,fit_transform=denied)
    monkeypatch.setattr(access.joblib,"load",lambda _:pipeline)
    monkeypatch.setattr(access,"feature_names",lambda *a:content)
    monkeypatch.setattr(access,"bound",lambda row:row["path"])
    item={"alias":"XGBoost","preprocessor":{"path":p},"feature_mapping":{"path":mapping}}
    encoded=access.transform_only(item,pd.DataFrame({"x":[0,1,2]}))
    assert encoded.shape==(3,173) and encoded.dtype==np.float32 and not encoded.any()


def test_checkpoint_survives_restart_and_rejects_tampered_probabilities(tmp_path,monkeypatch):
    from medical_ai_lab.core import write_json
    from medical_ai_lab.publication import fingerprints
    from medical_ai_lab.uci_source import sha256
    predictions=tmp_path/"predictions"
    predictions.mkdir()
    path=predictions/access.CHECKPOINT_FILE
    path.write_bytes(b"immutable testing payload")
    lock=tmp_path/"lock.json"
    write_json(lock,{"scope":"test fixture"})
    state={"lock_sha256":sha256(lock),"attempt":"test-attempt","files":fingerprints(predictions)}
    write_json(predictions/"COMPLETE.json",state)
    monkeypatch.setattr(access,"PREDICTIONS",predictions)
    monkeypatch.setattr(access,"LOCK",lock)
    monkeypatch.setattr(access,"status_log",lambda:[{"event":"decoded","attempt":"test-attempt",
                                                    "config_lock_sha256":sha256(lock)}])
    assert access.checkpoint()==state
    path.write_bytes(b"modified")
    with pytest.raises(ValueError,match="provenance"):
        access.checkpoint()


def test_synthetic_complete_evaluation_preserves_small_groups_and_primary_plan(tmp_path):
    from medical_ai_lab.phase08_evaluate import compute
    rng=np.random.default_rng(181)
    n=240
    frame=pd.DataFrame({"encounter_id":np.arange(n),"patient_nbr":np.arange(n)//2,
                        "label":np.r_[np.zeros(180,dtype=int),np.ones(60,dtype=int)],
                        "age":"[60-70)","gender":"Female","race":"Other","number_inpatient":rng.integers(0,4,n),
                        "A1Cresult":"None","max_glu_serum":"Norm"})
    for model in access.MODES:
        frame[model]=.12 if model=="Dummy" else rng.uniform(.01,.6,n)
    cfg=access.plan()
    cfg["bootstrap"]["replicates"]=12
    receipt=compute(frame,cfg,tmp_path)
    assert receipt["bootstrap_replicates"]==12 and receipt["subgroups_eligible"]==3
    metrics=pd.read_csv(tmp_path/"TEST_MODEL_PERFORMANCE.csv").set_index("model")
    assert metrics.loc["Dummy","ap"]==.25 and metrics.loc["Dummy","brier_skill_vs_dummy"]==0
    pairs=pd.read_csv(tmp_path/"PAIRED_BOOTSTRAP_RESULTS.csv")
    assert pairs.loc[pairs.inference.eq("primary"),["left","right","metric"]].iloc[0].tolist()==["XGBoost","LR","ap"]
    groups=pd.read_csv(tmp_path/"TEST_SUBGROUP_COUNTS.csv")
    assert (groups.loc[groups.status.eq("empty"),"n"]==0).all()


def test_recovery_preserves_frozen_estimands_and_ties():
    from medical_ai_lab.phase08_recovery import equivalence
    evidence=equivalence(access.plan())
    assert evidence["ap"]==evidence["auroc"]==0
    assert max(evidence.values())<1e-8
