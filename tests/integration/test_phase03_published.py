from pathlib import Path

import pandas as pd
from scipy import sparse

from medical_ai_lab import partition
from medical_ai_lab.clinical_features import PREP
from medical_ai_lab.uci_source import sha256


def test_published_split_manifests_and_sealed_path():
    lock = partition.verify_split(parent=partition.verify_lineage())
    paths = partition.SPLIT
    assignments = pd.read_parquet(paths / "manifests/PATIENT_SPLIT_MANIFEST.parquet")
    encounters = pd.read_parquet(paths / "manifests/ENCOUNTER_SPLIT_MANIFEST.parquet")
    assert (len(assignments), len(encounters)) == (64641, 90374)
    assert assignments.patient_nbr.is_unique and encounters.encounter_id.is_unique
    expected = assignments.set_index("patient_nbr").partition
    assert encounters.patient_nbr.map(expected).equals(encounters.partition)
    cv = partition.read_cv()
    assert set(cv.encounter_id) == set(encounters.loc[encounters.partition.eq("train"), "encounter_id"])
    assert cv.groupby("patient_nbr").fold.nunique().eq(1).all()
    assert partition.build_split() == lock
    assert all(sha256(paths / Path(key)) == value for key, value in lock["files"].items())


def test_stored_pipeline_independence_and_transform_only_outputs():
    run = partition.read_json(PREP / "PREPROCESSING_LOCK.json")
    assert len(run["pipelines"]) == 18 and not run["test_transform"]
    assert all(sha256(PREP / name) == value for name, value in run["files"].items())
    for model in ("logistic", "random_forest", "xgboost"):
        assert sparse.load_npz(PREP / "full_train" / model / "validation.npz").shape == (13557, 173)
        assert len({run["files"][f"fold_{i}/{model}/preprocessor.joblib"] for i in range(1, 6)}) == 5
    assert not any("test" in artifact for artifact in run["files"])
