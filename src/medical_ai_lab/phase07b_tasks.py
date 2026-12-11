"""Nested fits, selection based only on inner held-out predictions, and export."""
from time import perf_counter
import warnings

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from .cohort import BINARY
from .core import write_json
from .partition import GROUP,ID,describe,read_json
from .phase04_metrics import score
from .phase04_run import METRICS,write_csv
from .phase05_probe import actual_device
from .phase05_tasks import make_prediction,open_model
from .phase06_metrics import diagnostics,threshold_statistics
from .phase07b_data import ARMS,MODEL_ID
from .phase07b_metrics import align_outer,intervals,paired_rank_bootstrap,select_candidate
from .uci_source import sha256

BASELINE = {"id":"FROZEN_REFERENCE","feature":"F0","weight":1.,"overrides":{}}


def parameters(family,arm,candidate,manifest):
    params = manifest["reference_parameters"][family] | candidate["overrides"]
    if family=="xgb":
        params["scale_pos_weight"] = candidate["weight"]
    if arm=="B_LR":
        params["class_weight"] = {0:1,1:candidate["weight"]}
    return params


def fit_task(data,task,arm,candidate,manifest,stage):
    config = data.lock["config"]
    outer,inner = task["batch"],task["fold"]
    family = ARMS[arm]
    feat = candidate["feature"]
    params = parameters(family,arm,candidate,manifest)
    fitted,held = data.masks(outer,inner)
    fit = data.frame.loc[fitted]
    reference = data.frame.loc[held]
    x,v,binding = data.encode(outer,inner,family,feat)
    y = fit[BINARY].to_numpy()
    if len(y)!=x.shape[0] or len(reference)!=v.shape[0]:
        raise ValueError("Predictors and labels do not align")
    device = config["device"] if family=="xgb" else "cpu"
    if family=="lr":
        model = LogisticRegression(**params)
    elif family=="rf":
        model = RandomForestClassifier(**params)
    else:
        model = xgb.XGBClassifier(**params,device=device,missing=np.nan)
    started = perf_counter()
    with warnings.catch_warnings(record=True) as observed:
        warnings.simplefilter("always")
        model.fit(x,y)
    duration = perf_counter()-started
    if list(model.classes_)!=[0,1]:
        raise ValueError("Unexpected estimator positive class orientation")
    if family=="lr" and (any(issubclass(w.category,ConvergenceWarning) for w in observed)
                         or model.n_iter_[0]>=params["max_iter"] or not np.isfinite(model.coef_).all()):
        raise RuntimeError("Logistic Regression did not reach its frozen convergence condition")
    estimator = model
    effective_device = device
    if family=="xgb":
        estimator = model.get_booster()
        effective_device = actual_device(estimator)
        if not effective_device.startswith(device) or estimator.num_boosted_rounds()!=params["n_estimators"]:
            raise RuntimeError("Locked device or fixed boosting rounds differ")

    def predict(loaded):
        return loaded.predict_proba(v)[:,1] if family=="lr" else make_prediction(
            loaded,v,family,config["threads"])

    start = perf_counter()
    probability = predict(estimator)
    prediction_seconds = perf_counter()-start
    metrics = score(reference[BINARY],probability)
    filename = "model.ubj" if family=="xgb" else "model.joblib"
    path = stage/filename
    if family=="xgb":
        estimator.save_model(path)
    else:
        joblib.dump(estimator,path,compress=("zlib",1))
    loaded = joblib.load(path) if family=="lr" else open_model(path,family,device,config["threads"])
    reload = float(np.abs(predict(loaded)-probability).max())
    if not np.isfinite(reload) or reload>(1e-12 if family=="rf" else 0):
        raise ValueError("Model reload exceeds prespecified prediction tolerance")
    model_hash = sha256(path)
    payload = reference[[ID,GROUP]].assign(label=reference[BINARY].to_numpy(),fold=outer,inner=inner,
                probability=probability,arm=arm,model_id=MODEL_ID[family],candidate=candidate["id"],feature_set=feat,
                weight=candidate["weight"],model_sha256=model_hash,preprocessor_sha256=binding["preprocessor_sha256"])
    payload.to_parquet(stage/"predictions.parquet",index=False)
    pd.testing.assert_frame_equal(pd.read_parquet(stage/"predictions.parquet"),payload.reset_index(drop=True),
                                  check_dtype=False)
    thresholds = [{k:v for k,v in row.items() if k not in ("net_benefit","treat_none","treat_all")}
                  for row in threshold_statistics(reference[BINARY],probability,config["thresholds"])]
    return {"arm":arm,"family":family,"model_id":MODEL_ID[family],"candidate":candidate["id"],"outer":outer,
            "inner":inner,"source":"inner_held" if inner else "outer_held","feature_set":feat,
            "weight":candidate["weight"],"parameters":params,"device":effective_device,
            "metrics":metrics,"thresholds":thresholds,"fit_seconds":duration,
            "prediction_seconds":prediction_seconds,"fit_counts":describe(fit),"held_counts":describe(reference),
            "model_file":filename,"model_sha256":model_hash,"model_bytes":path.stat().st_size,
            "preprocessor":binding,"reload_max_abs_difference":reload,
            "iterations":int(model.n_iter_[0]) if family=="lr" else None,
            "warnings":[str(record.message) for record in observed]}


def selection_task(arm,outer,options,lookup,config):
    observed = [read_json(lookup(f"{arm}_{candidate['id']}",outer,inner)/"result.json")
                for candidate in options for inner in range(1,4)]
    return select_candidate(arm,options,observed,config)


def aggregation(data,lookup,stage,cfg):
    folds,inner,choices,combined,pooled = [],[],[],[],{}
    variants = {}
    for arm in ARMS:
        frames = []
        for outer in range(1,6):
            path = lookup(arm,outer,0)
            result = read_json(path/"result.json")
            fold_predictions = pd.read_parquet(path/"predictions.parquet")
            if (result["outer"]!=outer or not fold_predictions.fold.eq(outer).all()
                    or not fold_predictions.model_sha256.eq(result["model_sha256"]).all()
                    or not fold_predictions.preprocessor_sha256.eq(result["preprocessor"]["preprocessor_sha256"]).all()):
                raise ValueError("Outer Fold probability binding differs")
            frames.append(fold_predictions)
            folds.append(result)
            if not arm.startswith("REF"):
                choice = read_json(lookup(arm,outer,-1)/"result.json")
                for candidate in choice["means"]:
                    inner += [read_json(lookup(f"{arm}_{candidate}",outer,k)/"result.json") for k in range(1,4)]
                choices.append(choice)
        aligned = align_outer(data.outer,pd.concat(frames,ignore_index=True),arm)
        combined.append(aligned)
        y = aligned.label.to_numpy()
        p = aligned.probability.to_numpy()
        variants[arm] = p
        diag = diagnostics(y,p,10)
        summary = {"arm":arm,"oof_rows":len(aligned),"oof_patients":int(aligned[GROUP].nunique()),
                   "pooled":{k:v for k,v in diag.items() if k!="reliability"},
                   "thresholds":threshold_statistics(y,p,cfg["thresholds"])}
        subset = [r for r in folds if r["arm"]==arm]
        for metric in METRICS:
            values = [row["metrics"][metric] for row in subset]
            summary[f"mean_{metric}"] = float(np.mean(values))
            summary[f"sd_{metric}"] = float(np.std(values,ddof=1))
        pooled[arm] = summary
    destination = stage/"OUTER_OOF_PREDICTIONS.parquet"
    pd.concat(combined,ignore_index=True).to_parquet(destination,index=False)
    if len(pd.read_parquet(destination,columns=["arm"]))!=len(ARMS)*len(data.frame):
        raise ValueError("Outer OOF could not be read back")
    y,patients = data.outer.label.to_numpy(),data.outer[GROUP]
    arms,draws = paired_rank_bootstrap(y,patients,variants,cfg["bootstrap_replicates"],cfg["seed"])
    interval = intervals(arms,draws,{a:r["pooled"] for a,r in pooled.items()})
    np.savez_compressed(stage/"PAIRED_BOOTSTRAP_DRAWS.npz",draws=draws,arms=np.asarray(arms))
    write_csv(stage/"OUTER_FOLD_METRICS.csv",folds)
    for prefix,name in (("A_","XGB_LOCAL_SEARCH_RESULTS.csv"),("B_","CLASS_WEIGHT_RESULTS.csv"),
                        ("C_","FEATURE_ENGINEERING_RESULTS.csv")):
        write_csv(stage/name,[row for row in inner if row["arm"].startswith(prefix)])
    write_csv(stage/"PAIRED_BOOTSTRAP_RESULTS.csv",interval)
    write_json(stage/"NESTED_RESULTS.json",{"folds":folds,"choices":choices,"pooled":pooled,"intervals":interval,
                                           "bootstrap_replicates":cfg["bootstrap_replicates"],
                                           "inner_fits":len(inner),"outer_fits":len(folds)})
    return {"outer_fits":len(folds),"inner_fits":len(inner),"oof_rows_each":len(data.outer),
            "test_decoded":False,"validation_decoded":False}
