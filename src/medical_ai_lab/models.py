"""CPU-first sklearn pipelines and explicit XGBoost device checks."""
import json
import warnings

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import DMatrix, XGBClassifier

from .core import ModelName, SmokeConfig, authorize
from .data import CATEGORICAL, FEATURES, NUMERIC, TARGET, validate


def preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", Pipeline([
            ("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
        ]), list(NUMERIC)),
        ("cat", Pipeline([
            ("fill", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), list(CATEGORICAL)),
    ])


def make_model(name: ModelName, config: SmokeConfig) -> Pipeline:
    estimators = {
        "dummy": DummyClassifier(strategy="prior"),
        "logistic": LogisticRegression(random_state=config.seed, max_iter=250),
        "forest": RandomForestClassifier(
            random_state=config.seed, n_estimators=config.forest_trees, max_depth=5,
            n_jobs=config.cpu_threads,
        ),
        "xgboost": XGBClassifier(
            random_state=config.seed, n_estimators=config.xgb_trees, max_depth=3,
            tree_method="hist", device=config.device, n_jobs=config.cpu_threads,
            eval_metric="logloss",
        ),
    }
    return Pipeline([("pre", preprocessor()), ("estimator", estimators[name])])


def actual_device(model: Pipeline, name: ModelName) -> str:
    if name != "xgboost":
        return "cpu"
    booster = model.named_steps["estimator"].get_booster()
    return json.loads(booster.save_config())["learner"]["generic_param"]["device"]


def fit(name: ModelName, config: SmokeConfig, train) -> Pipeline:
    authorize(scope=config.scope, operation="fit")
    validate(train)
    model = make_model(name, config)
    with threadpool_limits(limits=config.cpu_threads), warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        model.fit(train[list(FEATURES)], train[TARGET])
    device = actual_device(model, name)
    if name == "xgboost" and config.device == "cuda" and not device.startswith("cuda"):
        detail = " | ".join(str(item.message) for item in seen)
        raise RuntimeError(f"CUDA unavailable; XGBoost used {device}. {detail}")
    for item in seen:
        warnings.warn(str(item.message), item.category, stacklevel=2)
    return model


def probabilities(model: Pipeline, frame) -> np.ndarray:
    estimator = model.named_steps["estimator"]
    if isinstance(estimator, XGBClassifier) and actual_device(model, "xgboost").startswith("cuda"):
        matrix = DMatrix(model.named_steps["pre"].transform(frame[list(FEATURES)]),
                         nthread=estimator.n_jobs)
        return estimator.get_booster().predict(matrix)
    return model.predict_proba(frame[list(FEATURES)])[:, 1]
