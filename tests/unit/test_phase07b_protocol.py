"""Independent checks of partition isolation, selections and paired metrics."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score,roc_auc_score

from medical_ai_lab import partition,resumable
from medical_ai_lab.core import digest,write_json
from medical_ai_lab.phase07b_data import (ARMS,candidate_design,checked_count,effective_design,feature_design,
                                          inner_labels,project)
from medical_ai_lab.phase07b_metrics import align_outer,paired_rank_bootstrap,rank_inputs,select_candidate,weighted_rank
from medical_ai_lab.phase07b_run import plan
from medical_ai_lab.phase07b_tasks import parameters
from medical_ai_lab.publication import fingerprints


def test_nested_inner_assignments_disjoint_and_reproducible():
    groups=np.repeat(np.arange(60),2)
    frame=pd.DataFrame({"encounter_id":np.arange(120),"patient_nbr":groups,"fold":(groups%5)+1,
                        "label":np.tile([0,1],60)})
    saved,evidence=inner_labels(frame,42)
    pd.testing.assert_frame_equal(saved,inner_labels(frame,42)[0])
    assert len(evidence)==15
    for outer,sample in saved.groupby("outer"):
        held=frame.loc[frame.fold.eq(outer)]
        assert not set(held.patient_nbr)&set(sample.patient_nbr)
        assert sample.patient_nbr.groupby(sample.patient_nbr).size().eq(2).all()
        assert sample.groupby("patient_nbr").inner.nunique().max()==1
        assert set(sample.inner)=={1,2,3}


def test_variants_preserve_age_categories_and_skip_redundant_indicators():
    parent,design=feature_design()
    assert len(parent["numeric"]+parent["categorical"])==38
    data=pd.DataFrame({"number_emergency":[0.,1.,None],"number_inpatient":[2.,0.,1.],
                       "age":["[40-50)","[60-70)","[70-80)"],"diabetesMed":["Yes","No","Yes"]})
    pd.testing.assert_frame_equal(project(data,design,"F0"),data)
    f1,f2=(project(data,design,key) for key in ("F1","F2"))
    assert f1["prior_inpatient_log1p"].iloc[0]==pytest.approx(np.log1p(2))
    assert np.isnan(f1["prior_emergency_log1p"].iloc[-1])
    assert f2.age.tolist()==data.age.tolist() and f2.age_prior_inpatient.str.startswith("[").all()
    assert f2.prior_ed_by_prior_inpatient.str.contains("Unknown").sum()==1
    assert all("missingness" not in name for name in (*f1,*f2))


@pytest.mark.parametrize("series",[[0,-1],[0,0.5],[0,np.inf]])
def test_log_count_rejects_noncount_or_invalid_values(series):
    with pytest.raises(ValueError,match="nonnegative"):
        checked_count(pd.Series(series))


def test_selection_uses_inner_folds_and_prespecified_tolerances():
    cfg=effective_design()
    options=[{"id":"a"},{"id":"b"}]
    subset=[{"candidate":"a","inner":i,"source":"inner_held","metrics":{"ap":.2}} for i in (1,2,3)]
    subset += [{"candidate":"b","inner":i,"source":"inner_held","metrics":{"ap":.2005}} for i in (1,2,3)]
    assert select_candidate("C_LR",options,subset,cfg)["choice"]["id"]=="a"
    assert select_candidate("B_LR",options,subset,cfg)["choice"]["id"]=="b"
    assert select_candidate("A_XGB",options,subset,cfg)["choice"]["id"]=="b"
    with pytest.raises(ValueError,match="three complete"):
        select_candidate("A_XGB",options,subset[:-1],cfg)
    with pytest.raises(ValueError,match="three complete"):
        select_candidate("A_XGB",options,subset[:-1]+[subset[-1]|{"source":"outer_held"}],cfg)


def test_candidates_are_unique_and_only_weights_change_in_b():
    cfg=effective_design()
    baseline={"xgb":{"n_estimators":800,"learning_rate":.01,"max_depth":4,"min_child_weight":1,
                     "subsample":.7,"colsample_bytree":.6,"gamma":.1,"reg_alpha":0,"reg_lambda":5},
              "lr":{"C":.01},"rf":{}}
    grid=candidate_design(cfg,baseline)
    assert grid==candidate_design(cfg,baseline) and len(grid["A_XGB"])==6
    assert len({tuple(x["overrides"].values()) for x in grid["A_XGB"]})==6
    manifest={"reference_parameters":baseline,"candidates":grid}
    plan_rows=plan(manifest)
    assert len(plan_rows)==366 and len({(row[0],row[1],row[3]) for row in plan_rows})==366
    assert sum(row[2]=="inner_fit" for row in plan_rows)==300
    assert parameters("lr","B_LR",grid["B_LR"][2],manifest)=={"C":.01,"class_weight":{0:1,1:2}}
    assert parameters("xgb","B_XGB",grid["B_XGB"][2],manifest)==baseline["xgb"]|{"scale_pos_weight":2}
    assert not cfg["early_stopping"] and cfg["sampling"]=="natural"


def test_outer_oof_cannot_hide_wrong_labels_or_patients():
    truth=pd.DataFrame({"encounter_id":[1,2,3],"patient_nbr":[4,4,5],"label":[1,0,1],"fold":[1,1,2]})
    data=truth.iloc[::-1].assign(arm="reference",probability=[.2,.1,.8])
    assert align_outer(truth,data,"reference").probability.tolist()==[.8,.1,.2]
    with pytest.raises(ValueError,match="aligned"):
        align_outer(truth,data.assign(label=1-data.label),"reference")


def test_paired_bootstrap_rank_with_ties_matches_sklearn_and_group_repetition():
    y,g,p=np.array([0,1,0,1,0,1]),np.array([0,0,1,1,2,2]),np.array([.2,.2,.4,.7,.2,.9])
    patient_w = np.array([2,0,3])
    actual=weighted_rank(rank_inputs(y,p,g),patient_w)
    np.testing.assert_allclose(actual,[average_precision_score(y,p,sample_weight=patient_w[g]),
                                       roc_auc_score(y,p,sample_weight=patient_w[g])],atol=1e-14)
    arms,result=paired_rank_bootstrap(y,g,{"one":p,"two":p},30,42)
    assert arms==["one","two"]
    np.testing.assert_array_equal(result[:,0],result[:,1])


def test_test_and_validation_fit_denied(monkeypatch):
    monkeypatch.setattr(partition.pd,"read_parquet",lambda *a,**k:pytest.fail("Reached a forbidden decoder"))
    for name,operation in (("validation","fit"),("test","fit"),("test","transform")):
        with pytest.raises(PermissionError):
            partition.read_development(name,operation)
    with pytest.raises(PermissionError):
        resumable.reserve(resumable.demo(),resumable.NESTED)


def test_nested_resume_preserves_completed_checkpoint(monkeypatch,tmp_path):
    monkeypatch.setattr(resumable,"NESTED",tmp_path)
    with resumable.transaction(tmp_path) as db:
        db.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?)",("demo","p","e",None,"{}","h","{}","now","active"))
        db.executemany("INSERT INTO tasks VALUES (?,?,?,?,?,?,?,'Pending',NULL,NULL)",
                       [(str(i),"demo","trial",i,"inner_fit",1,i) for i in (0,1,2)])
    task,attempt=resumable.claim(tmp_path,"demo")
    path=tmp_path/resumable.relative_artifact(task,attempt)
    path.mkdir(parents=True)
    write_json(path/"result.json",{"synthetic":True})
    write_json(path/"COMPLETE.json",{"run":"demo","task":task["id"],"attempt":attempt,"config_sha256":"h",
                                   "identity_sha256":digest(b"{}"),"files":fingerprints(path)})
    resumable.finish(tmp_path,task,attempt)
    lost,old=resumable.claim(tmp_path,"demo")
    monkeypatch.setattr(resumable,"process_alive",lambda row:False)
    resumable.reconcile(tmp_path,"demo")
    assert resumable.claim(tmp_path,"demo") is None
    monkeypatch.setattr(resumable,"verify_run",lambda root,run:None)
    resumable.control(tmp_path,"demo","resume")
    retry,new=resumable.claim(tmp_path,"demo")
    assert retry["id"]==lost["id"] and old!=new
    assert resumable.checkpoint(tmp_path,task,attempt)[0].endswith(attempt)
