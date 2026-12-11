"""Validate clustered inference, additive explanations and immutable task plans."""
import numpy as np
import pandas as pd
import pytest
from types import SimpleNamespace
from scipy import sparse
from scipy.special import expit
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import statsmodels.api as sm
from xgboost import XGBClassifier

from medical_ai_lab.phase07c_association import adjust_fdr, associations, checked_glm, design_term
from medical_ai_lab.phase07c_data import plans
from medical_ai_lab.phase07c_engine import plan, scoped_engine
from medical_ai_lab.phase07c_models import aggregate_signed, explain_values, perturb
from medical_ai_lab.phase07c_models import explain_batch


def test_cluster_robust_odds_ratio_matches_multivariate_glm():
    rng=np.random.default_rng(91)
    n=240
    x=np.tile([0.,1.],n//2)
    patients=pd.Series(np.repeat(np.arange(n//4),4))
    subject=np.repeat(rng.normal(0,.7,n//4),4)
    y=pd.Series(rng.binomial(1,expit(-1+1.2*x+subject)))
    data=pd.DataFrame({"intercept":1.,"exposure":x})
    expected=sm.GLM(y,data,family=sm.families.Binomial()).fit(
        cov_type="cluster",cov_kwds={"groups":patients,"use_correction":True})
    fit,diag=checked_glm(data,y,patients,{},5)
    np.testing.assert_allclose(fit.cov_params(),expected.cov_params(),rtol=1e-10)
    assert diag["clusters"]==60 and diag["rank"]==2 and np.exp(fit.params.exposure)>1
    cfg,_=plans()
    result,_=associations(pd.DataFrame({"age":np.where(x,"[70-80)","[60-70)")}),y,patients,
                          ["age"],cfg,"A","unadjusted")
    contrast=next(r for r in result if r["test"]=="contrast")
    assert contrast["reference"]=="[60-70)" and contrast["level"]=="[70-80)"
    assert contrast["odds_ratio"]==pytest.approx(np.exp(fit.params.exposure))
    assert contrast["lower_95"] < contrast["odds_ratio"] < contrast["upper_95"]


def test_fdr_separate_families_and_all_nonestimable_rows():
    a=pd.DataFrame({"fdr_family":["f","f","g"],"test":["omnibus"]*3,"p_value":[.03,.04,.03]})
    np.testing.assert_allclose(adjust_fdr(a).fdr_p,[.04,.04,.03])
    missing=adjust_fdr(pd.DataFrame([{"fdr_family":"f","test":"omnibus","status":"not estimable"}]))
    assert missing.p_value.isna().all() and missing.fdr_p.isna().all()


def test_prefit_rare_level_and_separation_status():
    cfg,_=plans()
    size=[500,220,8]
    labels=pd.Series(np.repeat(["InternalMedicine","Oncology","Sparse"],size))
    _,terms,v=design_term(labels,"medical_specialty",cfg,adjusted=True)
    assert len(terms)==1 and set(v)=={"InternalMedicine","Other sparse levels"}
    _,terms,_=design_term(labels,"medical_specialty",cfg)
    assert "Oncology" in {r["level"] for r in terms}
    n=200
    y=pd.Series([0]*100+[1]*100)
    sample=pd.DataFrame({"age":np.where(y,"[70-80)","[60-70)")})
    out,note=associations(sample,y,pd.Series(np.arange(n)//2),["age"],cfg,"test","unadjusted")
    assert note["status"]=="not estimable" and "Too few events" in out[0]["limitation"]


@pytest.mark.parametrize("family,tol",[("lr",1e-12),("rf",1e-6),("xgb",5e-6)])
def test_shap_positive_class_space_and_additivity(family,tol):
    rng=np.random.default_rng(52)
    x=rng.normal(size=(180,4)).astype(np.float32)
    y=(x[:,0]+.35*x[:,1]+rng.normal(size=len(x))>0).astype(int)
    estimators={"lr":LogisticRegression(),"rf":RandomForestClassifier(n_estimators=10,max_depth=4,random_state=2),
                "xgb":XGBClassifier(n_estimators=8,max_depth=3,n_jobs=1,random_state=2)}
    m=estimators[family].fit(x[:140],y[:140])
    result=m if family!="xgb" else m.get_booster()
    values,base,actual=explain_values(result,family,x[140:],x[:16] if family!="xgb" else None)
    np.testing.assert_allclose(base+values.sum(axis=1),actual,atol=tol,rtol=0)
    np.testing.assert_allclose(actual if family=="rf" else expit(actual),m.predict_proba(x[140:])[:,1],atol=tol)
    mapping=pd.DataFrame({"source_field":["A","B","B","C"]})
    group=aggregate_signed(values,mapping,["B","A","C"])
    np.testing.assert_allclose(group.sum(axis=1),values.sum(axis=1),atol=1e-12)
    with pytest.raises(ValueError,match="axes"):
        aggregate_signed(values,mapping,["A","B","X"])


def test_grouped_permutation_preserves_valid_categories_and_joint_rows():
    source=np.array([[1,0,0,10],[0,1,0,20],[0,0,1,30]])
    perm=perturb(source,[0,1,2,3],[[2,0,1],[1,0,2]])
    for block in np.split(perm,2):
        np.testing.assert_array_equal(block[:,:3].sum(axis=1),np.ones(3))
        np.testing.assert_array_equal(block[:,:3].argmax(axis=1)*10+10,block[:,-1])


def test_engine_storage_isolation_and_frozen_fit_budget():
    a,b=plans()
    items=plan({"association":a,"explanation":b})
    assert len(items)==len(set(items))==167
    assert sum(i[2]=="ablation" for i in items)==90
    assert sum(i[2]=="shap" for i in items)==60
    assert all(p[0]!="lr_ADD_E" and p[0]!="xgb_ADD_E" for p in items)
    from medical_ai_lab import resumable
    assert scoped_engine().HOME!=resumable.HOME


def test_batch_rejects_probability_identity_error_and_writes_additive_payload(tmp_path):
    from medical_ai_lab.cohort import BINARY
    from medical_ai_lab.partition import GROUP,ID
    _,policy=plans()
    rng=np.random.default_rng(21)
    x=rng.normal(size=(80,2)).astype(np.float32)
    features=["first","second"]
    y=(x[:,0]+rng.normal(size=len(x))>0).astype(int)
    model=LogisticRegression().fit(x[:64],y[:64])
    probabilities=model.predict_proba(x)[:,1]
    rows=pd.DataFrame({ID:np.arange(80),GROUP:np.arange(80),BINARY:y})
    table=pd.DataFrame(x,columns=features)
    transform=SimpleNamespace(transform=lambda values:sparse.csr_matrix(values))
    mapping=pd.DataFrame({"encoded_feature":features,"source_field":features})
    record={"model_sha256":"mock-model","preprocessor_sha256":"mock-transform"}
    data=SimpleNamespace(plan=policy,model=lambda f,o:(model,transform,mapping,record),
                         held=lambda o,b:np.arange(64,80),background=lambda o:np.arange(80)<16,
                         base=table,frame=rows,features=features,y=y,folds=np.where(np.arange(80)<64,2,1),
                         oof={"lr":pd.DataFrame({"probability":probabilities})})
    receipt=explain_batch(data,"lr",1,1,tmp_path)
    assert receipt["n"]==16 and receipt["positive_class"]==1 and receipt["errors"]["probability_max"]<1e-12
    np.testing.assert_array_equal(pd.read_parquet(tmp_path/"identities.parquet")[ID],np.arange(64,80))
    data.oof["lr"].probability+=.1
    with pytest.raises(ValueError,match="reconstruction"):
        explain_batch(data,"lr",1,1,tmp_path)


def test_completed_shap_batch_survives_a_new_attempt(tmp_path,monkeypatch):
    from medical_ai_lab.core import digest,write_json
    from medical_ai_lab.publication import fingerprints

    engine=scoped_engine()
    engine.HOME=tmp_path
    with engine.transaction(tmp_path) as db:
        db.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?)",("run","p","e",None,"{}","h","{}","now","active"))
        db.executemany("INSERT INTO tasks VALUES (?,?,?,?,?,?,?,'Pending',NULL,NULL)",
                       [(str(j),"run","lr",1,"shap",j,j) for j in (1,2)])
    task,attempt=engine.claim(tmp_path,"run")
    target=tmp_path/engine.relative_artifact(task,attempt)
    target.mkdir(parents=True)
    write_json(target/"result.json",{"synthetic":True})
    write_json(target/"COMPLETE.json",{"run":"run","task":task["id"],"attempt":attempt,"config_sha256":"h",
                                      "identity_sha256":digest(b"{}"),"files":fingerprints(target)})
    engine.finish(tmp_path,task,attempt)
    next_task,interrupted=engine.claim(tmp_path,"run")
    monkeypatch.setattr(engine,"process_alive",lambda row:False)
    engine.reconcile(tmp_path,"run")
    monkeypatch.setattr(engine,"verify_run",lambda root,run:None)
    engine.control(tmp_path,"run","resume")
    resumed,second=engine.claim(tmp_path,"run")
    assert resumed["id"]==next_task["id"] and second!=interrupted
    assert engine.checkpoint(tmp_path,task,attempt)[0].endswith(attempt)
