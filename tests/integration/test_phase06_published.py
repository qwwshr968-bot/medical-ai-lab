"""Check real signed patient-level predictions and frozen history without refitting."""
import joblib
import numpy as np
import pandas as pd

from medical_ai_lab.partition import read_json
from medical_ai_lab.phase06_data import AUDIT,MODELS,OUT,check_source,checked_lock,frame_check,train_identity,verify_history
from medical_ai_lab.phase06_metrics import mapped
from medical_ai_lab.phase06_run import EVAL,MAPS,checked_evaluation,frozen_mappings
from medical_ai_lab.uci_source import sha256


def test_calibration_precedes_validation_and_reloads_identically():
    lock = checked_lock()
    audit = read_json(AUDIT)
    calibrators = frozen_mappings(audit)
    data = checked_evaluation()
    assert lock["created_utc"]<=calibrators["frozen_utc"]<=data["evaluated_utc"]
    assert len(audit["all_oof"])==56 and not audit["selection_nested"]
    _,expected = train_identity()
    for mid in MODELS:
        val = pd.read_parquet(EVAL/f"{mid}_VALIDATION_PROBABILITIES.parquet")
        source = pd.read_parquet(check_source(audit["validation"][mid]))
        frame_check(source,val)
        assert len(val)==13557
        np.testing.assert_array_equal(val.original,source.probability)
        for method,row in calibrators["models"].get(mid,{}).items():
            train = pd.read_parquet(check_source(row["train_oof"]))
            frame_check(train,expected,folds=True)
            assert row["train_records"]==63303 and not set(train.patient_nbr)&set(val.patient_nbr)
            assert sha256(MAPS/row["filename"])==row["artifact_sha256"]
            np.testing.assert_array_equal(val[method],mapped(joblib.load(MAPS/row["filename"]),val.original))


def test_historical_scope_and_real_dca_export():
    verify_history()
    data = checked_evaluation()
    assert len(data["results"])==10 and len(data["dca"])==891
    assert not data["test_decoded"] and not data["test_scored"] and not data["threshold_selected"]
    assert data["validation_counts"]["patients"]==9696
    refs = pd.read_csv(OUT/"tables/DCA_REFERENCES.csv")
    assert len(refs)==99 and refs.threshold.min()==.01 and refs.threshold.max()==.99
    assert refs.treat_none.eq(0).all()
    event_rate = 1524/13557
    np.testing.assert_allclose(refs.treat_all,event_rate-(1-event_rate)*refs.threshold/(1-refs.threshold))
