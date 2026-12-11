import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from medical_ai_lab.core import DATA, LABEL, ROOT, RUNS, SYNTHETIC, SmokeConfig, authorize, yaml_config
from medical_ai_lab.data import (
    ENCOUNTER, FEATURES, GROUP, MARKER, TARGET, generate, grouped_cv, invalid_examples, split, validate,
)
from medical_ai_lab.models import fit, preprocessor


def test_path_boundaries_and_project_locks(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert ROOT.is_absolute()
    assert SYNTHETIC == DATA / "synthetic"
    assert RUNS.relative_to(ROOT).as_posix() == "outputs/phase00/synthetic_smoke"
    assert all(yaml_config("project")[f"formal_{key}"] == "locked"
               for key in ("data", "training", "test"))
    with pytest.raises(ValueError):
        yaml_config("../formal_credentials")


@pytest.mark.parametrize("override", [
    {"scope": "formal"}, {"records": 1}, {"cpu_threads": 999}, {"outer_jobs": 2},
    {"raw_path": "data/raw/diabetic_data.csv"}, {"validation_fraction": 0.5},
    {"device": "cuda", "models": ["forest"]}, {"dca_thresholds": [0.2, 0.1]},
])
def test_config_rejects_invalid_overrides(config, override):
    with pytest.raises(ValidationError):
        SmokeConfig.model_validate(config.model_dump() | override)


@pytest.mark.parametrize("scope,operation", [
    ("formal", "fit"), ("formal", "validate"), ("synthetic", "test"),
])
def test_gate_rejects_unapproved_operations(scope, operation):
    with pytest.raises(PermissionError):
        authorize(scope=scope, operation=operation)


def test_generated_seed_and_schema(config, frame):
    pd.testing.assert_frame_equal(frame, generate(config))
    changed = config.model_copy(update={"seed": config.seed + 1})
    assert not frame.equals(generate(changed))
    assert 0 < frame[TARGET].mean() < 0.20
    assert frame[MARKER].eq(LABEL).all()
    assert frame[GROUP].duplicated().any() and frame[ENCOUNTER].is_unique
    assert frame[["age_years", "ward", "lab_value"]].isna().any().all()


def test_invalid_examples_and_formal_inputs(config, frame):
    invalid = invalid_examples(frame)
    for row, pattern in enumerate(["numeric values", "category", "binary target"]):
        with pytest.raises(ValueError, match=pattern):
            validate(invalid.iloc[[row]])
    with pytest.raises(ValueError, match="provenance"):
        fit("dummy", config, frame.assign(data_scope="formal"))
    with pytest.raises(ValueError, match="identifier"):
        validate(frame.assign(patient_nbr="1234"))


def test_grouped_partitions_and_cross_validation(config, frame):
    train, valid = split(frame, config)
    repeated_train, repeated_valid = split(frame, config)
    assert train.index.equals(repeated_train.index)
    assert valid.index.equals(repeated_valid.index)
    assert set(train[GROUP]).isdisjoint(valid[GROUP])
    assert len(train) + len(valid) == len(frame)
    for left, right in grouped_cv(train):
        assert set(train.iloc[left][GROUP]).isdisjoint(train.iloc[right][GROUP])
    assert {GROUP, ENCOUNTER, TARGET, MARKER}.isdisjoint(FEATURES)


def test_preprocessor_fits_on_training_and_imputes_categories(config, frame):
    train, valid = split(frame, config)
    fitted = preprocessor().fit(train[list(FEATURES)])
    num = fitted.named_transformers_["num"].named_steps["fill"]
    cat = fitted.named_transformers_["cat"].named_steps["fill"]
    np.testing.assert_allclose(num.statistics_[0], train["age_years"].median())
    assert cat.statistics_[0] == train["ward"].mode()[0]
    assert all("nan" not in name and "None" not in name for name in fitted.get_feature_names_out())
    original = num.statistics_.copy()
    shifted = valid[list(FEATURES)].assign(age_years=100, ward="unseen")
    assert np.isfinite(fitted.transform(shifted)).all()
    np.testing.assert_array_equal(num.statistics_, original)
