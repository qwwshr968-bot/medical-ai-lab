"""Tree model fits, selection, aligned predictions and four-model evaluation."""
from time import perf_counter
import warnings

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier

from .cohort import BINARY
from .core import write_json
from .partition import GROUP, ID, describe, read_json
from .phase04_data import DUMMY, LR
from .phase04_metrics import score, validation_diagnostics
from .phase04_run import METRICS, VALIDATION_LABEL, completed as baseline_checkpoint
from .phase04_run import reconcile_oof, write_csv, write_predictions
from .phase05_data import BASE, MODELS, RF, XGB, candidates
from .phase05_probe import actual_device
from .uci_source import sha256


def winner(rows, manifest, family, tolerance):
    eligible = {}
    for option in manifest:
        trial = option["trial"]
        subset = [row for row in rows if row["trial"] == trial]
        if len(subset) == 5 and {row["fold"] for row in subset} == {1,2,3,4,5}:
            ap = [row["metrics"]["ap"] for row in subset]
            if np.isfinite(ap).all():
                eligible[trial] = float(np.mean(ap))
    if not eligible:
        raise ValueError("No complete five-fold candidate")
    maximum = max(eligible.values())

    def complexity(option):
        hp = option["parameters"]
        depth = hp["max_depth"] if hp["max_depth"] is not None else float("inf")
        return ((depth, -hp["min_samples_leaf"], hp["n_estimators"], option["trial"]) if family == "rf"
                else (depth, hp["n_estimators"], option["trial"]))

    chosen = min((option for option in manifest if option["trial"] in eligible and
                  maximum-eligible[option["trial"]] <= tolerance), key=complexity)
    return chosen | {"mean_cv_ap": eligible[chosen["trial"]], "maximum_mean_cv_ap": maximum,
                     "ineligible": [option["trial"] for option in manifest if option["trial"] not in eligible],
                     "used_validation": False, "tolerance": tolerance}


def check_equivalent(a, b, scope):
    keys = [ID, GROUP, "label"]
    if len(a) != len(b) or not a[ID].is_unique or not b[ID].is_unique:
        raise ValueError(f"{scope} membership contains a duplicate or missing row")
    pd.testing.assert_frame_equal(a[keys].reset_index(drop=True), b[keys].reset_index(drop=True), check_dtype=False)


def open_model(path, family, device, threads):
    if family == "rf":
        return joblib.load(path)
    model = xgb.Booster()
    model.load_model(path)
    model.set_param({"device": device, "nthread": threads})
    if not actual_device(model).startswith(device):
        raise RuntimeError("Model reload attempted a different XGBoost device")
    return model


def make_prediction(model, matrix, family, nthread):
    if family == "rf":
        if list(model.classes_) != [0,1]:
            raise ValueError("Random Forest class map differs")
        return model.predict_proba(matrix)[:,1]
    return model.predict(xgb.DMatrix(matrix, missing=np.nan, nthread=nthread))


def fit_task(train, task, cfg, stage, lookup):
    trial, fold = task["trial"], task["fold"]
    family = trial.split("_")[0]
    selection = lookup(task["run"], f"{family}_selection") / "selection.json" if fold == 0 else None
    option = read_json(selection) if selection else next(c for c in candidates(cfg, family) if c["trial"] == trial)
    params = cfg[family]["fixed"] | option["parameters"]
    device = "cpu" if family == "rf" else cfg["device"]
    fitted, held = train.masks(fold)
    fit_data = train.frame.loc[fitted]
    reference = train.frame.loc[held] if fold else fit_data
    if fold and any(set(fit_data[k]) & set(reference[k]) for k in (ID, GROUP)):
        raise ValueError("Patient or encounter group crossed the fitting boundary")
    x, v, features, pre_path, pre_sha = train.matrix(family, fold)
    target = v if fold else x
    y = fit_data[BINARY].to_numpy()
    if len(y) != x.shape[0] or target.shape[0] != len(reference):
        raise ValueError("Matrix rows and outcomes do not align")
    model = RandomForestClassifier(**params) if family == "rf" else xgb.XGBClassifier(
        **params, device=device, missing=np.nan)
    start = perf_counter()
    with warnings.catch_warnings(record=True) as observed:
        warnings.simplefilter("always")
        model.fit(x, y)
    fit_time = perf_counter()-start
    if list(model.classes_) != [0,1]:
        raise ValueError("Unexpected class orientation")
    estimator = model if family == "rf" else model.get_booster()
    actual = "cpu" if family == "rf" else actual_device(estimator)
    if not actual.startswith(device) or (family == "xgb" and estimator.num_boosted_rounds() != params["n_estimators"]):
        raise RuntimeError("Training did not use the frozen device or fixed number of rounds")
    start = perf_counter()
    probability = make_prediction(estimator, target, family, cfg["threads"])
    inference_time = perf_counter()-start
    metrics = score(reference[BINARY], probability)
    name = "model.joblib" if family == "rf" else "model.ubj"
    path = stage / name
    if family == "rf":
        joblib.dump(estimator, path, compress=("zlib", 1))
    else:
        estimator.save_model(path)
    restored = open_model(path, family, device, cfg["threads"])
    maximum = float(np.abs(make_prediction(restored, target, family, cfg["threads"])-probability).max())
    tolerance = cfg["reload_absolute_tolerance"][family]
    if maximum > tolerance:
        raise ValueError(f"Model reload maximum absolute difference {maximum:.17g} exceeds {tolerance:.17g}")
    model_hash = sha256(path)
    if fold:
        write_predictions(stage / "predictions.parquet", reference, probability, MODELS[family], trial,
                          fold, model_hash, pre_sha)
    else:
        importance = model.feature_importances_ if family == "rf" else estimator.get_score(importance_type="gain")
        if family == "xgb":
            importance = [importance.get(f"f{i}", 0.) for i in range(len(features))]
        features.assign(importance=importance, definition="MDI" if family == "rf" else "gain").to_csv(
            stage / "INTERNAL_IMPORTANCE.csv", index=False)
    return {"model_id": MODELS[family], "family": family, "trial": trial, "selected_trial": option["trial"],
            "fold": fold, "parameters": params, "device": actual, "preprocessor_path": pre_path,
            "preprocessor_sha256": pre_sha, "feature_schema_sha256": train.identity["feature_rules_sha256"],
            "encoded_features": len(features), "input": cfg["input"][family],
            "fit_matrix_bytes": (x.nbytes if isinstance(x,np.ndarray) else x.data.nbytes + x.indices.nbytes + x.indptr.nbytes),
            "fit_counts": describe(fit_data), "held_counts": describe(reference) if fold else None,
            "fit_seconds": fit_time, "prediction_seconds": inference_time, "metrics": metrics if fold else None,
            "model_file": name, "model_sha256": model_hash, "model_bytes": path.stat().st_size,
            "reload_max_abs_difference": maximum, "reload_absolute_tolerance": tolerance, "warnings": [str(w.message) for w in observed],
            "selection_sha256": sha256(selection) if selection else None,
            "seed": cfg["seed"], "threads": cfg["threads"], "config_sha256": task["config_hash"],
            "split_sha256": train.identity["split_sha256"], "cv_manifest_sha256": train.identity["cv_manifest_sha256"]}


def selection_task(train, run, cfg, stage, family, lookup, phase04_run):
    folds, summary = [], []
    manifest = candidates(cfg, family)
    base = baseline_checkpoint(phase04_run, "selection")
    dummy = pd.read_parquet(base / "oof_dummy_prior.parquet")
    phase4_choice = read_json(base / "LR_MODEL_SELECTION.json")["selected_c"]
    logistic = pd.read_parquet(base / f"oof_lr_c_{phase4_choice:g}.parquet")
    for trial in manifest:
        trial_name = trial["trial"]
        results, frames = [], []
        for fold in range(1,6):
            path = lookup(run, trial_name, fold)
            result = read_json(path / "result.json")
            frame = pd.read_parquet(path / "predictions.parquet")
            if (not frame.fold.eq(fold).all() or not frame.model_id.eq(MODELS[family]).all()
                    or not frame.trial_id.eq(trial_name).all() or not frame.model_sha256.eq(result["model_sha256"]).all()
                    or not frame.preprocessor_sha256.eq(result["preprocessor_sha256"]).all()):
                raise ValueError("OOF predictions differ from registered model or preprocessor")
            frames.append(frame)
            results.append(result)
        pooled = reconcile_oof(train.expected, frames)
        for prior in (dummy, logistic):
            check_equivalent(pooled, prior, "Train OOF")
            if not pooled.fold.equals(prior.fold):
                raise ValueError("Phase 4 and Phase 5 OOF folds differ")
        pooled.to_parquet(stage / f"{trial_name}_OOF.parquet", index=False)
        row = trial | {"model_id": MODELS[family], "complete_folds": 5,
                       "pooled": score(pooled.label, pooled.probability), "oof_rows": len(pooled),
                       "oof_patients": int(pooled[GROUP].nunique()), "oof_positive": int(pooled.label.sum()),
                       "fit_seconds": sum(r["fit_seconds"] for r in results)}
        for metric in METRICS:
            values = [r["metrics"][metric] for r in results]
            row |= {f"mean_cv_{metric}": float(np.mean(values)), f"sd_cv_{metric}": float(np.std(values, ddof=1)),
                    f"min_cv_{metric}": min(values), f"max_cv_{metric}": max(values)}
        summary.append(row)
        folds.extend(results)
    selected = winner(folds, manifest, family, cfg["tie_tolerance"])
    selected |= {"boundary": {key: value for key, value in selected["parameters"].items()
                              if value in (cfg[family]["space"][key][0], cfg[family]["space"][key][-1])},
                 "cv_fold_count": 5}
    shutil_copy = stage / f"{family.upper()}_SELECTED_OOF.parquet"
    shutil_copy.hardlink_to(stage / f"{selected['trial']}_OOF.parquet")
    write_json(stage / "selection.json", selected)
    write_json(stage / "aggregates.json", {"folds": folds, "search": summary, "selected": selected})
    return selected


def evaluate_task(train, run, cfg, stage, lookup, prior_run):
    finals = {family: lookup(run, f"{family}_final", 0) for family in MODELS}
    selections = {family: lookup(run, f"{family}_selection") / "selection.json" for family in MODELS}
    results = {family: read_json(path / "result.json") for family, path in finals.items()}
    if any(row["selection_sha256"] != sha256(selections[family]) for family,row in results.items()):
        raise ValueError("Selected parameters and final artifacts differ")
    frame, matrices = train.validation_matrices()
    base = baseline_checkpoint(prior_run, "validation")
    prior = read_json(base / "result.json")
    keys = frame[[ID, GROUP]].assign(label=frame[BINARY].to_numpy())
    for result in prior["models"]:
        stored = pd.read_parquet(base / f"{result['model_id']}_validation.parquet")
        check_equivalent(keys, stored, "Validation")
        actual = score(stored.label, stored.probability)
        if any(actual[key] != result["validation"][key] for key in METRICS):
            raise ValueError("Phase 4 Validation metrics differ from archived predictions")
        result["model_bytes"] = baseline_checkpoint(prior_run, result["trial"], 0).joinpath("model.joblib").stat().st_size
    for family, result in results.items():
        path = finals[family] / result["model_file"]
        if sha256(path) != result["model_sha256"]:
            raise ValueError("Final model file fingerprint differs")
        model = open_model(path, family, result["device"], cfg["threads"])
        start = perf_counter()
        probability = make_prediction(model, matrices[family], family, cfg["threads"])
        elapsed = perf_counter()-start
        output = stage / f"{MODELS[family]}_validation.parquet"
        write_predictions(output, frame, probability, MODELS[family], result["selected_trial"], 0,
                          result["model_sha256"], result["preprocessor_sha256"])
        check_equivalent(keys, pd.read_parquet(output), "Validation")
        result["validation"] = validation_diagnostics(frame[BINARY], probability)
        result["validation"]["prediction_seconds"] = elapsed
    return {"scope": VALIDATION_LABEL, "counts": describe(frame), "models": prior["models"] + list(results.values()),
            "test_decoded": False, "test_transformed": False, "test_scored": False}


def export_task(run, stage, lookup):
    evaluation = read_json(lookup(run, "validation") / "result.json")
    write_json(stage / "VALIDATION_AGGREGATES.json", evaluation)
    prior = read_json(BASE / "acceptance.json")
    cv = {name: rows for name, rows in prior["model_comparison"].items()}
    for family, model_id in MODELS.items():
        data = read_json(lookup(run, f"{family}_selection") / "aggregates.json")
        selected = data["selected"]
        cv[model_id] = next(row for row in data["search"] if row["trial"] == selected["trial"])
        prefix = family.upper()
        write_json(stage / f"{prefix}_MODEL_SELECTION.json", selected)
        write_csv(stage / f"{prefix}_HYPERPARAMETER_SEARCH.csv", data["search"])
        write_csv(stage / f"{prefix}_FOLD_METRICS.csv", data["folds"])
        write_json(stage / f"{prefix}_AGGREGATES.json", data)
        (stage / f"{prefix}_INTERNAL_IMPORTANCE.csv").write_bytes(
            (lookup(run, f"{family}_final", 0) / "INTERNAL_IMPORTANCE.csv").read_bytes())
    rows = []
    for model in evaluation["models"]:
        mid = model["model_id"]
        diagnostic = model["validation"]
        rows.append({"model_id": mid, "model_bytes": model["model_bytes"], "full_train_fit_seconds": model["fit_seconds"],
                     "validation_prediction_seconds": diagnostic["prediction_seconds"],
                     **{key: cv[mid][key] for key in ("mean_cv_ap","sd_cv_ap","mean_cv_auroc","sd_cv_auroc")},
                     "pooled_oof_ap": cv[mid]["pooled"]["ap"], "pooled_oof_auroc": cv[mid]["pooled"]["auroc"],
                     **{f"validation_{key}": diagnostic[key] for key in (*METRICS, "mean_risk", "event_rate",
                         "calibration_intercept", "calibration_slope")}})
    comparison = pd.DataFrame(rows)
    logistic = comparison.set_index("model_id").loc[LR]
    dummy = comparison.set_index("model_id").loc[DUMMY]
    for metric in ("ap", "auroc", "brier"):
        column = f"validation_{metric}"
        comparison[f"{column}_delta_vs_lr"] = comparison[column]-logistic[column]
    comparison["validation_ap_lift_vs_dummy"] = comparison.validation_ap/dummy.validation_ap
    comparison.to_csv(stage / "FOUR_MODEL_COMPARISON.csv", index=False)
    return {"scope": VALIDATION_LABEL, "model_count": len(rows)}
