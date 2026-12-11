"""End-to-end verification executed exclusively against generated encounters."""
import logging
from importlib import metadata
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .core import LABEL, RUNS, digest, write_json
from .data import CATEGORICAL, GROUP, TARGET, generate, grouped_cv, save_dataset, split, validate
from .evaluation import bootstrap_auc, curves, decision_curve, metrics
from .experiments import claim, finish
from .explainability import explain_forest
from .models import actual_device, fit, probabilities

LOGGER = logging.getLogger(__name__)


def execute(run_id: str, root: Path = RUNS) -> dict:
    try:
        directory, config, row = claim(run_id, root)
        LOGGER.info("%s · %s · %s", LABEL, run_id, row["config_sha256"])
        with threadpool_limits(limits=config.cpu_threads):
            result = verify(directory, config)
        result.update(label=LABEL, experiment_id="phase00-synthetic-smoke", run_id=run_id,
                      git_commit=row["git_commit"], config_sha256=row["config_sha256"],
                      software={name: metadata.version(name) for name in (
                          "numpy", "scikit-learn", "xgboost", "shap", "pandas", "pyarrow")})
        write_json(directory / "result.json", result)
        files = {path.relative_to(directory).as_posix(): digest(path.read_bytes())
                 for path in directory.rglob("*") if path.is_file() and path.name != "worker.log"}
        write_json(directory / "hashes.json", {"label": LABEL, "sha256": files})
    except Exception as error:
        finish(run_id, error=f"{type(error).__name__}: {error}", root=root)
        raise
    finish(run_id, root=root)
    return result


def verify(directory, config) -> dict:
    started = perf_counter()
    frame = generate(config)
    save_dataset(frame, directory / "dataset")
    for extension, load in (("csv", pd.read_csv), ("parquet", pd.read_parquet)):
        loaded = load(directory / "dataset" / f"synthetic_encounters.{extension}")
        validate(loaded)
        normalized = loaded.copy()
        for category in CATEGORICAL:
            normalized[category] = normalized[category].where(normalized[category].notna(), np.nan)
        pd.testing.assert_frame_equal(normalized, frame)
    bad_path = directory / "dataset" / "synthetic_invalid_examples.csv"
    for _, example in pd.read_csv(bad_path).iterrows():
        try:
            validate(example.to_frame().T.infer_objects())
        except ValueError:
            continue
        raise AssertionError("Invalid synthetic input accepted")

    train, validation = split(frame, config)
    if set(train[GROUP]) & set(validation[GROUP]):
        raise AssertionError("Patient group crosses validation boundary")
    for left, right in grouped_cv(train):
        if set(train.iloc[left][GROUP]) & set(train.iloc[right][GROUP]):
            raise AssertionError("Patient group crosses CV boundary")
    partitions = directory / "partitions"
    for name, subset in (("train", train), ("validation", validation)):
        target = partitions / name
        target.mkdir(parents=True)
        subset.to_parquet(target / "synthetic_encounters.parquet", index=False)

    results = {}
    for name in config.models:
        start_model = perf_counter()
        model = fit(name, config, train)
        fit_seconds = perf_counter() - start_model
        device = actual_device(model, name)
        LOGGER.info("%s device=%s threads=%s fit=%.4fs", name, device, config.cpu_threads,
                    fit_seconds)
        prediction = probabilities(model, validation)
        artifact = directory / f"synthetic_{name}.joblib"
        joblib.dump(model, artifact)
        reloaded = joblib.load(artifact)
        np.testing.assert_allclose(probabilities(reloaded, validation), prediction,
                                   atol=1e-12, rtol=0)
        y = validation[TARGET]
        item = {"device": device, "threads": config.cpu_threads, "fit_seconds": fit_seconds,
                "reloaded_device": actual_device(reloaded, name),
                "metrics": metrics(y, prediction, config.threshold),
                "curves": curves(y, prediction),
                "dca": decision_curve(y, prediction, config.dca_thresholds),
                "bootstrap_auc": bootstrap_auc(y, prediction, validation[GROUP],
                                               seed=config.seed,
                                               replicates=config.bootstrap_replicates)}
        if name == "forest":
            item["shap"] = explain_forest(model, train, validation, rows=config.shap_rows,
                                          seed=config.seed, directory=directory)
        results[name] = item
    return {"records": len(frame), "patients": frame[GROUP].nunique(),
            "events": int(frame[TARGET].sum()), "train_records": len(train),
            "train_patients": train[GROUP].nunique(), "validation_records": len(validation),
            "validation_patients": validation[GROUP].nunique(), "models": results,
            "elapsed_seconds": perf_counter() - started}
