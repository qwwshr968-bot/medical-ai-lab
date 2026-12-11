from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from medical_ai_lab import partition, resumable
from medical_ai_lab.clinical_features import (ICD_FILE, derive_icd, feature_names, icd_group,
                                              make_preprocessor, prepare, retain_numeric_zeros, schema)
from medical_ai_lab.cohort import BINARY
from medical_ai_lab.publication import retry_io, stage_directory


def test_patient_split_and_cv_deterministic_without_patient_leakage():
    data = pd.DataFrame([{"patient_nbr": f"P{i}", "encounter_id": f"E{i}_{j}", BINARY: int((i+j) % 7 == 0)}
                         for i in range(200) for j in range(i % 6 + 1)])
    split = partition.make_assignments(data)
    assert split.equals(partition.make_assignments(data.sample(frac=1, random_state=10)))
    assert split.value_counts().to_dict() == {"train": 140, "validation": 30, "test": 30}
    train = data.loc[data.patient_nbr.map(split).eq("train")]
    folds, stats = partition.cv_assignments(train)
    assert len(folds) == len(train) and folds.encounter_id.is_unique
    assert folds.groupby("patient_nbr").fold.nunique().eq(1).all()
    assert all(not row["patient_overlap"] and not row["encounter_overlap"] for row in stats)
    assert set(train.patient_nbr).isdisjoint(split[split.ne("train")].index)


@pytest.mark.parametrize(("part", "mode"), [("test", "transform"), ("test", "describe"),
                                            ("test", "fit"), ("validation", "fit"),
                                            ("validation", "describe"), ("../test_sealed", "fit")])
def test_test_unreadable_even_if_partition_path_is_forged(monkeypatch, part, mode):
    def forbidden(*args, **kwargs):
        pytest.fail("Unauthorized access reached the Parquet reader")
    monkeypatch.setattr(pd, "read_parquet", forbidden)
    with pytest.raises(PermissionError):
        partition.read_development(part, mode)
    with pytest.raises(PermissionError):
        partition._read_verified("test_sealed/encounters.parquet")


def test_feature_scope_unknown_labs_and_scaler_independence():
    rules = schema()
    selected = rules["numeric"] + rules["categorical"]
    raw = pd.DataFrame({name: ["0", "4", "8"] for name in selected})
    raw["A1Cresult"] = ["None", "Norm", "?"]
    raw["max_glu_serum"] = ["None", "Norm", ">300"]
    raw["medical_specialty"] = ["?", "A", "B"]
    raw["age"] = ["[20-30)", "[30-40)", "[40-50)"]
    raw["diag_1"], raw["diag_2"], raw["diag_3"] = ["38", "250.03", "?"], ["428"]*3, ["E123.1"]*3
    raw["race"], raw["payer_code"], raw["weight"] = "excluded", "excluded", "excluded"
    raw["patient_nbr"], raw["readmitted"], raw[BINARY], raw["discharge_disposition_id"] = "p", "<30", 1, "1"
    maps = {name: {"0": "Zero", "4": "Four", "8": "Eight"}
            for name in ("admission_type_id", "admission_source_id")}
    engineered = prepare(raw, rules, maps)
    assert list(engineered) == selected and not (set(engineered) & set(raw.columns[-7:]))
    assert engineered.A1Cresult.tolist() == ["None", "Norm", "__MISSING__"]
    assert engineered.medical_specialty.tolist() == ["__MISSING__", "A", "B"]
    first = make_preprocessor("logistic", rules).fit(engineered.iloc[:2])
    other = make_preprocessor("logistic", rules).fit(engineered.iloc[1:])
    def scaler(pipeline):
        return pipeline.named_steps["columns"].named_transformers_["numeric"]["scaler"]

    assert scaler(first).mean_[0] == 2 and scaler(other).mean_[0] == 6
    transformed = first.transform(engineered.iloc[2:])
    assert sparse.issparse(transformed)
    assert scaler(first).mean_[0] == 2
    names = feature_names(first, rules)
    assert len(names) == transformed.shape[1] and "medical_specialty_B" not in " ".join(names.encoded_feature)
    assert derive_icd(raw).diag_1_group.tolist() == ["Unresolved diagnosis code", "Diabetes", "Missing diagnosis"]


def test_numeric_sparse_zeros_remain_explicit_for_xgboost():
    matrix = sparse.csr_matrix([[0, 0, 1], [0, 1, 0]], dtype=np.float32)
    transformed = retain_numeric_zeros(matrix, width=2)
    np.testing.assert_array_equal(transformed.toarray(), matrix.toarray())
    assert transformed.nnz == 5 and int((transformed.data == 0).sum()) == 3


@pytest.mark.parametrize(("raw","group"), [("38","Unresolved diagnosis code"), ("?","Missing diagnosis"),
    ("25000","Unresolved diagnosis code"), ("428.0","Circulatory diseases"),
    ("038.1","Other reliably grouped diagnoses"), ("V45.1","Unresolved diagnosis code")])
def test_icd_rule_uses_literal_form(raw, group):
    import yaml

    assert icd_group(raw, yaml.safe_load(ICD_FILE.read_bytes())) == group


def test_atomic_publication_and_bounded_retry(tmp_path):
    path = tmp_path / "version"
    with pytest.raises(RuntimeError), stage_directory(path) as stage:
        (stage / "value").write_bytes(b"partial")
        raise RuntimeError("injected")
    assert not path.exists()
    with stage_directory(path) as stage:
        (stage / "value").write_bytes(b"valid")
    with pytest.raises(FileExistsError), stage_directory(path):
        pytest.fail("Publication overwrote prior value")
    assert (path / "value").read_bytes() == b"valid"
    calls = []

    def blocked():
        calls.append(1)
        raise PermissionError("locked")
    with pytest.raises(PermissionError):
        retry_io(blocked, attempts=3, delay=0)
    assert len(calls) == 3


def test_engine_duplicate_lease_and_official_scope_refusal(tmp_path, monkeypatch):
    monkeypatch.setattr(resumable, "HOME", tmp_path)
    monkeypatch.setattr(resumable, "identity", lambda config: {"fixture": "test"} if resumable.checked_config(config) else {})
    with pytest.raises(PermissionError):
        resumable.reserve(resumable.demo() | {"scope": "official"}, tmp_path)
    run = resumable.reserve(resumable.demo(["dummy"], batches=False), tmp_path)
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda _: resumable.claim(tmp_path, run), range(2)))
    assert sum(item is not None for item in results) == 1
    resumable.control(tmp_path, run, "cancel")
    tasks, attempts = resumable.inventory(tmp_path, run)
    assert [task["state"] for task in tasks] == ["Running", "Cancelled", "Cancelled"]
    assert len(attempts) == 1
