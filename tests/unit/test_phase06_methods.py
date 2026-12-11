"""Independent hand checks and scope controls for calibration and decision curves."""
import numpy as np
import pandas as pd
import pytest

from medical_ai_lab import partition,phase06_run
from medical_ai_lab.phase06_data import design,frame_check
from medical_ai_lab.phase06_metrics import diagnostics,fit_mapping,mapped,paired_losses,threshold_statistics
from medical_ai_lab.phase06_optimization import frozen_draft,proposed_grid


def test_validation_access_requires_frozen_train_mappings(monkeypatch):
    monkeypatch.setattr(phase06_run,"frozen_mappings",lambda review: (_ for _ in ()).throw(
        FileNotFoundError("Unpublished calibrators")))
    monkeypatch.setattr(phase06_run,"read_development",lambda *args: pytest.fail("Validation decoded too early"))
    with pytest.raises(FileNotFoundError,match="Unpublished"):
        phase06_run.read_validation({})


def test_source_rejects_test_and_validation_fit_before_decode(monkeypatch):
    monkeypatch.setattr(partition.pd,"read_parquet",lambda *args,**kwargs: pytest.fail("Prohibited decode"))
    for partition_name,operation in (("validation","fit"),("test","fit"),("test","transform"),("test","describe")):
        with pytest.raises(PermissionError):
            partition.read_development(partition_name,operation)


def test_oof_patient_group_and_label_defense():
    frame = pd.DataFrame({"encounter_id":list("abcdef"),"patient_nbr":["x","x","y","z","w","u"],
                          "label":[0,1,0,1,0,1],"fold":[1,1,2,3,4,5],"probability":[.1,.4,.2,.6,.2,.8]})
    frame_check(frame,frame,folds=True)
    mixed = frame.assign(fold=[1,2,2,3,4,5])
    with pytest.raises(ValueError,match="crosses"):
        frame_check(mixed,mixed,folds=True)
    with pytest.raises(AssertionError):
        frame_check(frame.iloc[::-1],frame,folds=True)
    with pytest.raises(AssertionError):
        frame_check(frame.assign(label=1-frame.label),frame,folds=True)
    with pytest.raises(ValueError,match="range"):
        changed = frame.copy()
        changed.loc[0,"probability"] = np.inf
        frame_check(changed,frame,folds=True)


def test_mappings_are_nondecreasing_and_probabilities_are_finite():
    p = np.repeat(np.array([.02,.30,.60,.93]),5)
    y = [0,0,0,1,0, 0,1,0,0,1, 0,1,1,0,1, 1,1,0,1,1]
    for method in ("sigmoid","isotonic"):
        result,_ = fit_mapping(method,p,y,design())
        prob = mapped(result,[0,.01,.4,.8,.99,1])
        assert np.isfinite(prob).all() and np.all(np.diff(prob)>=0)
        assert prob.min()>=0 and prob.max()<=1
    with pytest.raises(ValueError):
        fit_mapping("sigmoid",[.1]*len(y),y,design())


def test_dummy_ece_and_separated_diagnostic_are_handled():
    result = diagnostics([0,0,1,1],[.25]*4,10)
    assert result["slope"] is None and result["effective_bins"]==1
    assert result["intercept"]==pytest.approx(np.log(3)) and result["ece"]==pytest.approx(.25)
    edge = diagnostics([0,0,1,1],[0,0,1,1],10)
    assert edge["slope"] is None and np.isfinite(edge["intercept"])
    assert edge["ece"]==0 and sum(r["n"] for r in edge["reliability"])==4


def test_dca_matches_independent_hand_calculation_and_defaults():
    y,p = [1,0,0,1],[.95,.75,.49,.20]
    row = threshold_statistics(y,p,[.5])[0]
    assert (row["tp"],row["fp"],row["tn"],row["fn"])==(1,1,1,1)
    assert row["net_benefit"]==0 and row["treat_none"]==0 and row["treat_all"]==0
    row = threshold_statistics(y,p,[.25])[0]
    assert row["net_benefit"]==pytest.approx(1/4-2/4*(.25/.75))
    assert row["treat_all"]==pytest.approx(.5-.5*(.25/.75))
    assert row["sensitivity"]==.5 and row["specificity"]==0 and row["precision"]==pytest.approx(1/3)


def test_dca_threshold_boundaries_and_ties():
    lowest,equal,none = threshold_statistics([1,0,1,0],[0,.5,.5,.1],[0,.5,.99])
    assert lowest["tp"]==2 and lowest["fp"]==2 and lowest["net_benefit"]==lowest["treat_all"]
    assert equal["tp"]==1 and equal["fp"]==1
    assert none["precision"] is None and none["net_benefit"]==0
    for cutoff in (-.01,1,np.inf):
        with pytest.raises(ValueError,match="thresholds"):
            threshold_statistics([1,0],[.1,.5],[cutoff])


def test_patient_bootstrap_matches_direct_cluster_resampling():
    p = np.array([.3,.1,.2,.6,.7])
    q = p+.05
    y,groups = np.array([1,0,0,1,1]),["a","a","a","b","c"]
    got = paired_losses(y,np.asarray(groups),{"model":{"original":p,"sigmoid":q,"isotonic":q}},200,42)[0]
    draws = np.random.default_rng(42).integers(3,size=(200,3))
    parts = [[0,1,2],[3],[4]]
    direct = [np.concatenate([parts[i] for i in pick]) for pick in draws]
    delta = (q-y)**2-(p-y)**2
    a,b = np.quantile([delta[idx].mean() for idx in direct],[.025,.975])
    assert (got["difference"],got["lower_95"],got["upper_95"])==pytest.approx((delta.mean(),a,b))
    assert got["patients"]==3


def test_proposals_remain_non_executable_and_use_independent_schema():
    plan = frozen_draft()
    assert not plan["training_authorized"] and plan["state"]=="proposal_only"
    assert plan["feature_variant_requires_new_schema"] and not plan["frozen_schema_replacement_authorized"]
    ref = {"x":1,"y":2,"other":99}
    assert proposed_grid({"x":[1,2],"y":[2,3]},ref,4,42)==proposed_grid({"x":[1,2],"y":[2,3]},ref,4,42)
    assert all(row["parameters"]["other"]==99 for row in proposed_grid({"x":[1,2],"y":[2,3]},ref,4,42))
