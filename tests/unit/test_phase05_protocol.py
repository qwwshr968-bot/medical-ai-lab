"""Exercise authorization, representation and recovery without clinical fits."""
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from medical_ai_lab import partition, resumable
from medical_ai_lab.core import authorize, digest, write_json
from medical_ai_lab.phase05_data import candidates, design, representation
from medical_ai_lab.phase05_probe import zero_semantics
from medical_ai_lab.phase05_run import plan
from medical_ai_lab.phase05_tasks import check_equivalent, winner
from medical_ai_lab.publication import fingerprints


def test_seeded_search_and_scope():
    cfg = design()
    for family in ("rf","xgb"):
        rows = candidates(cfg,family)
        assert len(rows) == 24 and rows[0]["reference"]
        assert rows == candidates(cfg,family)
        assert len({tuple(r["parameters"].values()) for r in rows}) == 24
        assert all(all(value in cfg[family]["space"][key] for key,value in r["parameters"].items()) for r in rows)
        assert rows != candidates(cfg | {"seed":43},family)
    items = plan(cfg)
    assert len(items) == 246 and sum(row[2]=="fit" for row in items) == 242
    assert items[-2] == ("validation",None,"evaluate",None)
    assert cfg["rf"]["fixed"]["class_weight"] is None and not cfg["rf"]["fixed"]["warm_start"]
    assert cfg["xgb"]["fixed"]["scale_pos_weight"] == 1
    assert cfg["early_stopping"] is False and "eval_set" not in cfg["xgb"]["fixed"]
    with pytest.raises(PermissionError):
        resumable.reserve(resumable.demo(),resumable.ENSEMBLE)
    for action in ("fit","calibrate","shap"):
        with pytest.raises(PermissionError):
            authorize(scope=cfg["scope"],operation=action)


def test_test_and_validation_boundaries_precede_decoder(monkeypatch):
    def never_decode(*args,**kwargs):
        pytest.fail("Unauthorized request reached decoder")
    monkeypatch.setattr(partition.pd,"read_parquet",never_decode)
    for group,action in [("test","fit"),("test","transform"),("validation","fit"),("../raw","fit")]:
        with pytest.raises(PermissionError):
            partition.read_development(group,action)
    with pytest.raises(PermissionError):
        partition._read_verified(partition.PATHS["test"])


def test_xgb_explicit_zero_and_true_missing():
    result = zero_semantics()
    assert result["dense_explicit_max_probability_difference"] == 0
    assert result["dense_implicit_max_probability_difference"] > 0
    matrix = sparse.csr_matrix(np.array([[0.,np.nan],[1.,0.]]))
    x = representation(matrix,"xgb")
    assert x.dtype == np.float32 and x.flags.c_contiguous and x[0,0] == 0 and np.isnan(x[0,1])
    np.testing.assert_array_equal(representation(matrix,"rf"),x)


def test_candidate_selector_excludes_incomplete_and_applies_ties():
    params = [(None,20,200),(8,1,400),(8,20,600),(8,20,200)]
    manifesto = [{"trial":f"rf_{i:02d}","parameters":{"max_depth":d,"min_samples_leaf":leaf,"n_estimators":n}}
                 for i,(d,leaf,n) in enumerate(params)]
    rows = [{"trial":option["trial"],"fold":fold,"metrics":{"ap": .9 if i==3 else 2e-9*i+.2}}
            for i,option in enumerate(manifesto) for fold in range(1,5 if i==3 else 6)]
    assert winner(rows,manifesto,"rf",1e-8)["trial"] == "rf_02"
    assert winner(rows,manifesto,"rf",1e-8)["ineligible"] == ["rf_03"]
    assert winner(rows,manifesto,"xgb",1e-8)["trial"] == "rf_01"
    assert not winner(rows,manifesto,"rf",1e-8)["used_validation"]


def test_comparison_requires_identical_rows_and_labels():
    frame = pd.DataFrame({"encounter_id":["1","2"],"patient_nbr":["5","6"],"label":[0,1]})
    check_equivalent(frame,frame.copy(),"synthetic")
    for x in (frame.iloc[::-1], frame.assign(label=[1,0]), frame.assign(encounter_id="1")):
        with pytest.raises((ValueError, AssertionError)):
            check_equivalent(frame,x,"synthetic")


def test_phase05_recovery_never_reclaims_a_complete_fold(monkeypatch,tmp_path):
    monkeypatch.setattr(resumable,"ENSEMBLE",tmp_path)
    with resumable.transaction(tmp_path) as db:
        db.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?)",("run","a","b",None,"{}","hash","{}","now","active"))
        db.executemany("INSERT INTO tasks VALUES (?,?,?,?,?,?,?,'Pending',NULL,NULL)",
                       [(f"task{i}","run","rf_00",i,"fit",None,i) for i in range(3)])
    task, attempt = resumable.claim(tmp_path,"run")
    path = tmp_path / resumable.relative_artifact(task,attempt)
    path.mkdir(parents=True)
    write_json(path/"result.json",{"fixture":True})
    write_json(path/"COMPLETE.json",{"run":"run","task":task["id"],"attempt":attempt,"config_sha256":"hash",
                                   "identity_sha256":digest(b"{}"),"files":fingerprints(path)})
    resumable.finish(tmp_path,task,attempt)
    lost, bad_id = resumable.claim(tmp_path,"run")
    monkeypatch.setattr(resumable,"process_alive",lambda item:False)
    resumable.reconcile(tmp_path,"run")
    assert resumable.claim(tmp_path,"run") is None
    monkeypatch.setattr(resumable,"verify_run",lambda root,run:None)
    resumable.control(tmp_path,"run","resume")
    recovered, good_id = resumable.claim(tmp_path,"run")
    assert recovered["id"] == lost["id"] and good_id != bad_id
    assert resumable.checkpoint(tmp_path,task,attempt)[0].endswith(attempt)
