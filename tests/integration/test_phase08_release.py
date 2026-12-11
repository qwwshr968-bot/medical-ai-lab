"""Independently reconcile authorized holdout evidence, without decoding Test again."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score,brier_score_loss,roc_auc_score

from medical_ai_lab import phase08_access as access
from medical_ai_lab.core import ROOT
from medical_ai_lab.partition import GROUP,ID,read_json
from medical_ai_lab.phase08_evaluate import RESULTS,verified_results
from medical_ai_lab.phase08_metrics import BASE_METRICS
from medical_ai_lab.uci_source import sha256


def test_final_holdout_access_is_after_lock_and_checkpoint_reuses_predictions(monkeypatch):
    lock=access.checked_lock()
    source=access.checkpoint()
    events=access.status_log()
    assert len([r for r in events if r["event"]=="decoded"])==1
    assert all(r["utc"]>lock["created_utc"] for r in events)
    assert all(r["config_lock_sha256"]==sha256(access.LOCK) for r in events)
    with pytest.raises(PermissionError):
        access.holdout("transform","test-no-decode")
    with pytest.raises(PermissionError):
        access.holdout("fit","test-no-fit")
    monkeypatch.setattr(access.pd,"read_parquet",lambda *a,**k:pytest.fail("A reload reopened Test"))
    assert access.inference()==source
    assert verified_results()["prediction_sha256"]==source["files"][access.CHECKPOINT_FILE]


def test_inference_output_exactly_aligns_with_frozen_test_membership_and_metrics():
    q=pd.read_parquet(access.PREDICTIONS/access.CHECKPOINT_FILE)
    frozen=access.split_membership().query("partition=='test'")[[ID,GROUP]].reset_index(drop=True)
    pd.testing.assert_frame_equal(q[[ID,GROUP]],frozen,check_dtype=False)
    assert q[ID].is_unique and q[GROUP].nunique()==9696 and q.label.sum()==1492
    scores=pd.read_csv(RESULTS/"TEST_MODEL_PERFORMANCE.csv").set_index("model")
    for arm in access.MODES:
        np.testing.assert_allclose([average_precision_score(q.label,q[arm]),roc_auc_score(q.label,q[arm]),
                                   brier_score_loss(q.label,q[arm])],scores.loc[arm,["ap","auroc","brier"]].to_numpy(float),
                                   atol=1e-13,rtol=0)
        assert scores.loc[arm,"brier_skill_vs_dummy"]==pytest.approx(1-scores.loc[arm,"brier"]/scores.loc["Dummy","brier"])
    assert np.isnan(scores.loc["Dummy","calibration_slope"])
    assert q.Dummy.nunique()==1
    assert np.all(np.diff(q.LR_Isotonic.to_numpy()[np.argsort(q.LR.to_numpy())])>=0)


def test_subgroup_coverage_paired_draws_and_config_drift(monkeypatch):
    lock=access.checked_lock()
    c=pd.read_csv(RESULTS/"TEST_SUBGROUP_COUNTS.csv")
    assert c.groupby("factor").n.sum().eq(13514).all()
    assert c.groupby("factor").events.sum().eq(1492).all()
    pairs=pd.read_csv(RESULTS/"PAIRED_BOOTSTRAP_RESULTS.csv")
    with np.load(RESULTS/"BOOTSTRAP_DRAWS.npz",allow_pickle=False) as archived:
        for r in pairs.itertuples():
            a=archived[f"overall|{r.left}|{r.metric}"]
            b=archived[f"overall|{r.right}|{r.metric}"]
            assert len(a)==5000
            np.testing.assert_array_equal(a-b,archived[f"paired|{r.left}|{r.right}|{r.metric}"])
            np.testing.assert_allclose(np.percentile(a-b,[2.5,97.5]),[r.lower_95,r.upper_95],atol=1e-12)
    monkeypatch.setattr(access,"implementation",lambda:lock["code_and_plan"]|{"drift":"test"})
    with pytest.raises(PermissionError):
        access.checked_lock()
