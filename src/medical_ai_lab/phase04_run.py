"""Authorized clinical baseline tasks using the existing durable lease engine."""
import json
import warnings
from threading import Event, Thread
from time import perf_counter
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
import psutil
import yaml
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_info, threadpool_limits

from .cohort import BINARY
from .core import ROOT, canonical, digest, write_json
from .experiments import now
from .partition import GROUP, ID, describe, read_json
from .phase04_data import DUMMY, LOCK, LR, Train, check_lock
from .phase04_metrics import score, select_c, validation_diagnostics
from .publication import fingerprints, stage_directory
from .resumable import (FORMAL, claim, checkpoint, finish, launch, pulse, reconcile, relative_artifact,
                        transaction, verify_run)
from .uci_source import sha256

TECHNICAL_THRESHOLD = "0.5 technical reference only"
VALIDATION_LABEL = "Development Validation Results — Not Independent Test Results"
METRICS = ("ap", "auroc", "brier", "log_loss")


def trial_id(c=None):
    return "dummy_prior" if c is None else f"lr_c_{c:g}"


def task_plan(config):
    return ([(trial_id(c), fold, "fit", None) for c in (None, *config["search_C"])
             for fold in range(1, config["folds"]+1)]
            + [("selection", None, "select", None), ("dummy_final", 0, "fit", None),
               ("lr_final", 0, "fit", None), ("validation", None, "evaluate", None),
               ("phase04_aggregates", None, "export", None)])


def run_binding():
    lock = check_lock()
    return lock, lock["identity"] | {"phase04_lock_sha256": sha256(LOCK)}


def validate_registered_run(row):
    lock, binding = run_binding()
    if json.loads(row["config"]) != lock["config"]:
        raise PermissionError("Run was not registered under the exact Phase 4 configuration")
    if (row["config_hash"] != lock["effective_config_sha256"] or json.loads(row["context"]) != binding
            or row["project"] != lock["config"]["project"] or row["experiment"] != lock["config"]["experiment"]
            or row["parent"] is not None):
        raise PermissionError("Run binding does not match the locked baseline")
    return lock["config"]


def reserve_formal():
    lock, binding = run_binding()
    config = lock["config"]
    run = uuid4().hex
    with transaction(FORMAL) as db:
        if db.execute("SELECT 1 FROM runs").fetchone():
            raise PermissionError("Phase 4 allows a single registered run. Use its checkpoints to resume.")
        db.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?)",
                   (run, config["project"], config["experiment"], None, canonical(config).decode(),
                    lock["effective_config_sha256"], canonical(binding).decode(), now(), "active"))
        db.executemany("INSERT INTO tasks VALUES (?,?,?,?,?,?,?, 'Pending',NULL,NULL)",
                       [(uuid4().hex, run, *item, seq) for seq, item in enumerate(task_plan(config))])
    return run


def start():
    run = reserve_formal()
    return run, launch(run, FORMAL).pid


def registered():
    if not (FORMAL / "engine.sqlite3").exists():
        return None
    with transaction(FORMAL) as db:
        row = db.execute("SELECT * FROM runs").fetchone()
    return dict(row) if row else None


def completed(run, trial, fold=None):
    with transaction(FORMAL) as db:
        row = db.execute("""SELECT t.*, r.config_hash, r.context, a.manifest_sha256
            FROM tasks t JOIN runs r ON t.run=r.id JOIN attempts a ON a.id=t.current_attempt
            WHERE t.run=? AND t.trial=? AND t.fold IS ? AND t.state='Completed'""",
                         (run, trial, fold)).fetchone()
    if row is None or not row["manifest_sha256"]:
        raise PermissionError(f"Required checkpoint missing: {trial}, fold {fold}")
    relative, _ = checkpoint(FORMAL, dict(row), row["current_attempt"], row["manifest_sha256"])
    return FORMAL / relative


def fit_task(train, task, attempt, config, stage):
    fold, trial = task["fold"], task["trial"]
    selection = completed(task["run"], "selection") / "LR_MODEL_SELECTION.json" if fold == 0 else None
    c = (read_json(selection)["selected_c"] if trial == "lr_final"
         else next((c for c in config["search_C"] if trial_id(c) == trial), None))
    if trial not in {"dummy_prior", "dummy_final"} and c not in config["search_C"]:
        raise PermissionError("Trial not on the locked baseline plan")
    fitted, held = train.masks(fold)
    y = train.frame.loc[fitted, BINARY].to_numpy()
    reference = train.frame.loc[held if fold else fitted]
    fit_counts = describe(train.frame.loc[fitted])
    counts = describe(reference)
    if fold and any(set(train.frame.loc[fitted, key]) & set(reference[key]) for key in (ID, GROUP)):
        raise ValueError("Fit and held-out records overlap")
    if c is None:
        model = DummyClassifier(**config["dummy"])
        x = np.zeros((len(y), 1))
        target = np.zeros((len(reference), 1))
        width, relative, pre_sha = 0, None, None
    else:
        model = LogisticRegression(C=c, **config["logistic"])
        x, v, columns, relative, pre_sha = train.encode(fold)
        target = v if fold else x
        width = len(columns)
    fit_started = now()
    started = perf_counter()
    with warnings.catch_warnings(record=True) as observed:
        warnings.simplefilter("always")
        model.fit(x, y)
    run_seconds = perf_counter()-started
    iterations = None if c is None else int(model.n_iter_[0])
    converged = not any(issubclass(item.category, ConvergenceWarning) for item in observed)
    converged = converged and (iterations is None or iterations < config["logistic"]["max_iter"])
    if list(model.classes_) != [0, 1]:
        raise ValueError("Unexpected probability column order")
    started = perf_counter()
    probability = model.predict_proba(target)[:, 1]
    prediction_seconds = perf_counter()-started
    if c is None and not (probability == y.mean()).all():
        raise ValueError("Dummy prior differs from the actual fit prevalence")
    fit_metrics = score(reference[BINARY], probability) if fold else None
    model_path = stage / "model.joblib"
    joblib.dump(model, model_path)
    reloaded = joblib.load(model_path)
    max_difference = float(np.abs(reloaded.predict_proba(target)[:, 1] - probability).max())
    if max_difference != 0 or reloaded.get_params() != model.get_params():
        raise ValueError("Reloaded model did not reproduce exact predictions and parameters")
    model_sha = sha256(model_path)
    model_id = DUMMY if c is None else LR
    if fold:
        write_predictions(stage / "predictions.parquet", reference, probability, model_id, trial,
                          fold, model_sha, pre_sha)
    if c is not None and (not np.isfinite(model.coef_).all() or model.coef_.shape != (1, width)):
        raise ValueError("Invalid coefficient vector or encoded width")
    if trial == "lr_final":
        if not converged:
            raise ValueError("Full Train Logistic Regression did not converge with frozen parameters")
        mapping = columns.copy()
        mapping["feature_type"] = np.where(mapping.source_field.isin(train.definition["numeric"]),
                                          "numeric", "categorical")
        mapping["standardization"] = np.where(mapping.feature_type.eq("numeric"), "Train SD", "None")
        mapping["dropped_category"] = "None (full one-hot encoding)"
        mapping.loc[mapping.feature_type.eq("numeric"), "dropped_category"] = "Not applicable"
        mapping["encoded_index"] = np.arange(width)
        mapping.to_csv(stage / "LR_FEATURE_MAPPING.csv", index=False)
        coefficient = model.coef_[0]
        mapping.assign(coefficient=coefficient, exp_coefficient=np.exp(coefficient),
                       direction=np.select([coefficient > 0, coefficient < 0], ["positive", "negative"], "zero"),
                       interpretation_limit=np.where(mapping.feature_type.eq("numeric"),
                            "Conditional predictive log odds per one full-Train SD; L2 penalized",
                            "Conditional full one-hot parameter; no omitted reference; L2 penalized")
                       ).to_csv(stage / "LR_COEFFICIENTS.csv", index=False)
    return {"model_id": model_id, "trial": trial, "fold": fold, "c": c, "fit_counts": fit_counts,
            "held_counts": counts if fold else None, "cohort_sha256": train.identity["lineage"]["cohort_sha256"],
            "split_sha256": train.identity["split_sha256"], "cv_manifest_sha256": train.identity["cv_manifest_sha256"],
            "config_sha256": task["config_hash"], "fit_started_utc": fit_started,
            "selection_sha256": sha256(selection) if selection else None,
            "preprocessor_path": relative, "preprocessor_sha256": pre_sha,
            "model_sha256": model_sha, "model_parameters": model.get_params(), "actual_random_state": 42,
            "input_features": 38 if width else 0, "encoded_features": width, "fit_seconds": run_seconds,
            "prediction_seconds": prediction_seconds, "reload_max_abs_difference": max_difference,
            "converged": converged, "n_iter": iterations, "warnings": [
                {"category": item.category.__name__, "message": str(item.message)} for item in observed],
            "coefficient_count": width, "coefficient_l2_norm": None if c is None else float(np.linalg.norm(
                model.coef_)), "intercept": None if c is None else float(model.intercept_[0]),
            "prior": None if c is not None else float(y.mean()), "metrics": fit_metrics}


def write_predictions(path, frame, probability, model_id, trial, fold, model_sha, pre_sha):
    payload = frame[[ID, GROUP]].assign(fold=fold, model_id=model_id, trial_id=trial,
                                       label=frame[BINARY].to_numpy(), probability=probability,
                                       model_sha256=model_sha, preprocessor_sha256=pre_sha)
    payload.to_parquet(path, index=False)
    pd.testing.assert_frame_equal(pd.read_parquet(path), payload.reset_index(drop=True), check_dtype=False)


def reconcile_oof(expected, frames):
    predictions = pd.concat(frames, ignore_index=True)
    keys = [ID, GROUP, "fold", "label"]
    if (len(predictions) != len(expected) or not predictions[ID].is_unique
            or predictions.groupby(GROUP).fold.nunique().max() != 1):
        raise ValueError("OOF coverage or patient isolation failure")
    actual = expected[keys].merge(predictions, on=keys, how="left", validate="one_to_one", sort=False)
    if actual.probability.isna().any():
        raise ValueError("OOF IDs, labels or fold assignments do not align")
    score(actual.label, actual.probability)
    return actual


def selection_task(train, run, config, stage):
    all_folds, search, coverage = [], [], []
    for c in (None, *config["search_C"]):
        trial = trial_id(c)
        paths = [completed(run, trial, fold) for fold in range(1, 6)]
        results = [read_json(path / "result.json") for path in paths]
        frames = [pd.read_parquet(path / "predictions.parquet") for path in paths]
        for expected_fold, (predictions, result) in enumerate(zip(frames, results, strict=True), 1):
            for key, value in (("model_id", result["model_id"]), ("trial_id", trial),
                               ("model_sha256", result["model_sha256"]), ("fold", expected_fold)):
                if not predictions[key].eq(value).all():
                    raise ValueError(f"OOF checkpoint binding mismatch: {key}")
            pre_sha = result["preprocessor_sha256"]
            if not (predictions.preprocessor_sha256.isna().all() if pre_sha is None
                    else predictions.preprocessor_sha256.eq(pre_sha).all()):
                raise ValueError("OOF preprocessor binding mismatch")
        pooled = reconcile_oof(train.expected, frames)
        pooled.to_parquet(stage / f"oof_{trial}.parquet", index=False)
        summary = {"model_id": results[0]["model_id"], "trial": trial, "c": c,
                   "complete_folds": len(results), "all_converged": all(r["converged"] for r in results),
                   "pooled": score(pooled.label, pooled.probability)}
        for metric in METRICS:
            values = [row["metrics"][metric] for row in results]
            summary.update({f"mean_cv_{metric}": float(np.mean(values)),
                            f"sd_cv_{metric}": float(np.std(values, ddof=1)),
                            f"min_cv_{metric}": min(values), f"max_cv_{metric}": max(values)})
        search.append(summary)
        all_folds.extend(results)
        coverage.append({"trial": trial, "c": c, "encounters": len(pooled),
                         "patients": int(pooled[GROUP].nunique()), "positive": int(pooled.label.sum()),
                         "duplicate_encounters": 0, "patients_in_multiple_folds": 0, "labels_aligned": True})
    selected = select_c(all_folds, config["search_C"], config["tie_absolute_tolerance"])
    selected |= {"selection_rule": config["selection"], "tie_break": config["tie_break"],
                 "candidate_c": config["search_C"], "registered_run": run, "frozen_utc": now()}
    write_json(stage / "LR_MODEL_SELECTION.json", selected)
    (stage / "LR_SELECTED_CONFIGURATION.yaml").write_text(yaml.safe_dump({
        "model": LR, "parameters": config["logistic"] | {"C": selected["selected_c"]},
        "effective_config_sha256": digest(canonical(config)), "selection_file_sha256": sha256(
            stage / "LR_MODEL_SELECTION.json")}), encoding="utf-8")
    write_json(stage / "search.json", {"candidates": search, "coverage": coverage})
    write_json(stage / "folds.json", {"folds": all_folds})
    return selected


def evaluation_task(train, run, config, stage):
    selected_path = completed(run, "selection")
    finals = [completed(run, trial, 0) for trial in ("dummy_final", "lr_final")]
    results = [read_json(path / "result.json") for path in finals]
    selected = read_json(selected_path / "LR_MODEL_SELECTION.json")
    selected_sha = sha256(selected_path / "LR_MODEL_SELECTION.json")
    if (results[1]["c"] != selected["selected_c"] or not all(
            result["converged"] and result["selection_sha256"] == selected_sha for result in results)):
        raise ValueError("Both final models and frozen winner are required before Validation")
    frame, x = train.validation()
    for path, result, features in zip(finals, results, (np.zeros((len(frame), 1)), x), strict=True):
        model_path = path / "model.joblib"
        if result["model_sha256"] != sha256(model_path):
            raise ValueError("Final classifier hash mismatch")
        model = joblib.load(model_path)
        model_id = result["model_id"]
        started = perf_counter()
        p = model.predict_proba(features)[:, 1]
        duration = perf_counter() - started
        write_predictions(stage / f"{model_id}_validation.parquet", frame, p, model_id, result["trial"], 0,
                          result["model_sha256"], result["preprocessor_sha256"])
        result["validation"] = validation_diagnostics(frame[BINARY], p, bins=config["calibration_bins"],
                                                     threshold=config["threshold_reference"])
        result["validation"]["prediction_seconds"] = duration
    return {"scope": VALIDATION_LABEL, "counts": describe(frame), "models": results,
            "selection_sha256": sha256(selected_path / "LR_MODEL_SELECTION.json"),
            "test_transformed": False, "test_scored": False}


def write_csv(path, rows):
    pd.json_normalize(rows, sep="_").to_csv(path, index=False)


def export_task(run, stage):
    selected_path = completed(run, "selection")
    evaluation_path = completed(run, "validation")
    evaluated = read_json(evaluation_path / "result.json")
    search = read_json(selected_path / "search.json")
    folds = read_json(selected_path / "folds.json")["folds"]
    selected = read_json(selected_path / "LR_MODEL_SELECTION.json")
    winner = selected["selected_c"]
    lr_path = completed(run, "lr_final", 0)
    for name in ("LR_MODEL_SELECTION.json", "LR_SELECTED_CONFIGURATION.yaml"):
        (stage / name).write_bytes((selected_path / name).read_bytes())
    for name in ("LR_COEFFICIENTS.csv", "LR_FEATURE_MAPPING.csv"):
        (stage / name).write_bytes((lr_path / name).read_bytes())
    write_csv(stage / "LR_HYPERPARAMETER_SEARCH.csv", [row for row in search["candidates"] if row["c"] is not None])
    write_csv(stage / "LR_FOLD_METRICS.csv", [row for row in folds if row["c"] is not None])
    write_csv(stage / "DUMMY_FOLD_METRICS.csv", [row for row in folds if row["c"] is None])
    write_csv(stage / "OOF_COVERAGE.csv", search["coverage"])
    comparison = []
    for final in evaluated["models"]:
        c = final["c"]
        summary = next(row for row in search["candidates"] if row["c"] == c)
        diagnostic = final["validation"]
        comparison.append({**summary, "validation": {key: diagnostic[key] for key in (
            *METRICS, "event_rate", "mean_risk", "calibration_intercept", "calibration_slope",
            "calibration_slope_reason")}, "final_train_fit_seconds": final["fit_seconds"],
            "all_cv_fit_seconds": sum(row["fit_seconds"] for row in folds if row["model_id"] == final["model_id"]),
            "final_converged": final["converged"], "selected_c": winner if c is not None else None,
            "selected_parameters": json.dumps(final["model_parameters"], sort_keys=True)})
    write_csv(stage / "VALIDATION_MODEL_COMPARISON.csv", comparison)
    write_json(stage / "VALIDATION_AGGREGATES.json", evaluated)
    write_json(stage / "SEARCH_AGGREGATES.json", search)
    write_json(stage / "FOLD_AGGREGATES.json", {"folds": folds})
    return {"aggregates": len(fingerprints(stage)), "validation_scope": VALIDATION_LABEL, "selected_c": winner}


def check_registered_plan(run, config):
    with transaction(FORMAL) as db:
        rows = db.execute("SELECT * FROM tasks WHERE run=? ORDER BY sequence", (run,)).fetchall()
    if [(row["trial"], row["fold"], row["kind"], row["batch"]) for row in rows] != task_plan(config):
        raise PermissionError("Registered task plan differs from the approved design")
    if any(row["state"] == "Invalidated" for row in rows):
        first = next(row["sequence"] for row in rows if row["state"] == "Invalidated")
        if any(row["sequence"] > first and row["kind"] != "fit" and row["state"] == "Completed" for row in rows):
            raise PermissionError("A completed downstream checkpoint depends on a damaged artifact")


def execute(run):
    row, config = verify_run(FORMAL, run)
    reconcile(FORMAL, run)
    check_registered_plan(run, config)
    train = None
    process = psutil.Process()
    with threadpool_limits(limits=config["threads"]):
        pools = [{key: pool[key] for key in ("user_api", "internal_api", "prefix", "num_threads")}
                 for pool in threadpool_info()]
        if not pools or any(pool["num_threads"] > config["threads"] for pool in pools):
            raise RuntimeError("Numerical thread pool exceeds the frozen CPU budget")
        while leased := claim(FORMAL, run):
            task, attempt = leased
            kind = task["kind"]
            started, cpu = perf_counter(), process.cpu_times()
            maximum_rss = [process.memory_info().rss]
            stopped = Event()

            def monitor():
                last = perf_counter()
                while not stopped.wait(.1):
                    maximum_rss[0] = max(maximum_rss[0], process.memory_info().rss)
                    if perf_counter() - last >= 1:
                        pulse(FORMAL, attempt)
                        last = perf_counter()

            thread = Thread(target=monitor, daemon=True)
            thread.start()
            print(f"{now()} started {task['trial']} fold={task['fold']} attempt={attempt}", flush=True)
            try:
                with stage_directory(FORMAL / relative_artifact(task, attempt)) as stage:
                    if train is None and kind in {"fit", "select", "evaluate"}:
                        train = Train(json.loads(row["context"]))
                    if kind == "fit":
                        result = fit_task(train, task, attempt, config, stage)
                    elif kind == "select":
                        result = selection_task(train, run, config, stage)
                    elif kind == "evaluate":
                        result = evaluation_task(train, run, config, stage)
                    elif kind == "export":
                        result = export_task(run, stage)
                    else:
                        raise PermissionError("Unknown formal task")
                    elapsed = perf_counter() - started
                    final_cpu = process.cpu_times()
                    cpu_seconds = final_cpu.user + final_cpu.system - cpu.user - cpu.system
                    result |= {"run": run, "task": task["id"], "attempt": attempt, "kind": kind,
                               "experiment": config["experiment"], "device": "CPU", "outer_workers": 1,
                               "elapsed_seconds": elapsed, "process_cpu_seconds": cpu_seconds,
                               "process_cpu_percent_single_core": 100*cpu_seconds/elapsed,
                               "peak_rss_sampled_bytes": max(maximum_rss[0], process.memory_info().rss),
                               "threadpools": pools, "completed_utc": now()}
                    write_json(stage / "result.json", result)
                    read_json(stage / "result.json")
                    write_json(stage / "COMPLETE.json", {"run": run, "task": task["id"], "attempt": attempt,
                               "config_sha256": task["config_hash"], "identity_sha256": digest(
                               task["context"].encode()), "files": fingerprints(stage)})
                finish(FORMAL, task, attempt)
                print(f"{now()} published {task['trial']} fold={task['fold']} seconds={elapsed:.3f}", flush=True)
            except Exception as error:
                finish(FORMAL, task, attempt, f"{type(error).__name__}: {error}")
                raise
            finally:
                stopped.set()
                thread.join()


def change_run(run, action):
    from .resumable import control
    if action == "resume":
        _, config = verify_run(FORMAL, run)
        reconcile(FORMAL, run)
        check_registered_plan(run, config)
    control(FORMAL, run, action)
    if action == "resume":
        launch(run, FORMAL)
