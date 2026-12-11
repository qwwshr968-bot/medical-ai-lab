"""Reference-model explanation, perturbation, and fixed-design clinical ablation."""
from time import perf_counter
import warnings

import joblib
import numpy as np
import pandas as pd
import shap
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
import xgboost as xgb

from .clinical_features import feature_names, make_preprocessor
from .partition import GROUP, ID
from .phase04_metrics import score
from .phase05_tasks import open_model
from .phase07b_metrics import align_outer, paired_rank_bootstrap
from .phase07c_data import FAMILIES, FOLDS, dense, membership_sha, predict, seed_for
from .uci_source import sha256


def aggregate_signed(values, mapping, features):
    if values.ndim!=2 or values.shape[1]!=len(mapping) or set(features)!=set(mapping.source_field):
        raise ValueError("Encoded and original contribution axes differ")
    return np.column_stack([values[:,mapping.source_field.eq(field).to_numpy()].sum(axis=1) for field in features])


def explain_values(model, family, x, background):
    if family=="lr":
        co = model.coef_[0]
        mean = background.astype(float).mean(axis=0)
        contributions = (x.astype(float)-mean)*co
        base = np.full(len(x),model.intercept_[0]+mean@co)
        actual = model.decision_function(x)
    elif family=="rf":
        explanation = shap.TreeExplainer(model,background,model_output="probability",
                                         feature_perturbation="interventional")(x,check_additivity=False)
        if explanation.values.shape!=(*x.shape,2) or explanation.base_values.shape!=(len(x),2):
            raise ValueError("RF SHAP positive-class axis or base shape differs")
        contributions,base = explanation.values[:,:,1],explanation.base_values[:,1]
        actual = model.predict_proba(x)[:,1]
    else:
        mode = xgb.DMatrix(x,missing=np.nan,nthread=6)
        v = model.predict(mode,pred_contribs=True,approx_contribs=False,strict_shape=True)
        if v.shape!=(len(x),1,x.shape[1]+1):
            raise ValueError("Native XGBoost SHAP output shape differs")
        contributions,base = v[:,0,:-1].astype(float),v[:,0,-1].astype(float)
        actual = model.predict(mode,output_margin=True)
    if not np.isfinite(contributions).all() or not np.isfinite(base).all():
        raise ValueError("Nonfinite contributions or baselines")
    return contributions,base,actual


def explain_batch(data, family, fold, batch, stage):
    estimator,transform,mapping,record = data.model(family,fold)
    idx = data.held(fold,batch)
    bg = data.background(fold)
    x = dense(transform.transform(data.base.iloc[idx]))
    background = None if family=="xgb" else dense(transform.transform(data.base.loc[bg]))
    v,base,actual = explain_values(estimator,family,x,background)
    group = aggregate_signed(v,mapping,data.features)
    raw = base+v.sum(axis=1)
    predicted = data.oof[family].probability.to_numpy()[idx]
    errors = {"encoded_max":float(np.max(np.abs(actual-raw))),
              "original_max":float(np.max(np.abs(actual-base-group.sum(axis=1)))),
              "probability_max":float(np.max(np.abs(predicted-(expit(raw) if family!="rf" else raw))))}
    tol = data.plan["tolerance"]
    if max(errors["encoded_max"],errors["original_max"])>tol["native_margin_additivity"] or errors["probability_max"]>tol["probability_additivity"]:
        raise ValueError(f"SHAP reconstruction outside the frozen tolerance: {errors}")
    samples = data.frame.iloc[idx][[ID,GROUP]].assign(fold=fold,batch=batch,probability=predicted,
                       label=data.y[idx],expected_value=base,explained_output=actual)
    samples.reset_index(drop=True).to_parquet(stage/"identities.parquet",index=False)
    np.savez_compressed(stage/"CONTRIBUTIONS.npz",encoded=v,original=group,indices=idx)
    mapping.to_csv(stage/"MAPPING.csv",index=False)
    return {"family":family,"fold":fold,"batch":batch,"n":len(idx),"positive":int(data.y[idx].sum()),
            "patients":int(samples[GROUP].nunique()),"feature_columns":x.shape[1],"expected_value":float(base[0]),
            "expected_value_range":[float(base.min()),float(base.max())],"positive_class":1,
            "background_sha256":record["model_sha256"] if family=="xgb" else membership_sha(data.frame.loc[bg]),
            "background_n":int((data.folds!=fold).sum()) if family=="xgb" else int(bg.sum()),
            "background_unit":"outer training encounters feeding stored tree cover" if family=="xgb" else "outer training encounter sample",
            "case_membership_sha256":membership_sha(data.frame.iloc[idx]),"model_sha256":record["model_sha256"],
            "preprocessor_sha256":record["preprocessor_sha256"],"definition":data.plan["explainers"][family],
            "shap_version":shap.__version__,"xgboost_version":xgb.__version__,"errors":errors}


def perturb(matrix, columns, permutations):
    values = np.tile(matrix,(len(permutations),1))
    for target,order in zip(np.split(values,len(permutations)),permutations,strict=True):
        target[:,columns] = matrix[order][:,columns]
    return values


def permutation_task(data, plan, family, fold, stage):
    estimator,transform,mapping,record = data.model(family,fold)
    idx = data.held(fold)
    raw = data.base.iloc[idx].copy()
    matrix = dense(transform.transform(raw))
    target = data.y[idx]
    reference = score(target,data.oof[family].probability.to_numpy()[idx])
    labels, groups = data.features,plan["groups"]
    sets = {(field,"variable"):[field] for field in labels} | {(f"Group {key}","group"):members for key,members in groups.items()}
    rows = []
    for number,((name,kind),fields) in enumerate(sets.items()):
        selected = np.flatnonzero(mapping.source_field.isin(fields))
        rng = seed_for(data.plan["seed"],fold,3,number)
        orders = [rng.permutation(len(raw)) for _ in range(data.plan["permutation"]["repeat"])]
        shifted = perturb(matrix,selected,orders)
        # ColumnTransformer has independent branches and fixed per-column transforms. Verify the full matrix.
        raw_copy = raw.copy()
        raw_copy[fields] = raw.iloc[orders[0]][fields].set_axis(raw.index)
        np.testing.assert_array_equal(shifted[:len(raw)],dense(transform.transform(raw_copy)))
        pred = predict(estimator,shifted,family).reshape(len(orders),len(raw))
        for repetition,p in enumerate(pred,1):
            observed = score(target,p)
            rows.append({"family":family,"fold":fold,"kind":kind,"name":name,"repeat":repetition,"n":len(raw),
                         "ap":reference["ap"]-observed["ap"],"auroc":reference["auroc"]-observed["auroc"],
                         "brier":observed["brier"]-reference["brier"],"reference_ap":reference["ap"]})
    pd.DataFrame(rows).to_csv(stage/"PERMUTATION.csv",index=False)
    return {"family":family,"fold":fold,"perturbations":len(rows),"background":"archived predictor",
            "model_sha256":record["model_sha256"],"preprocessor_sha256":record["preprocessor_sha256"],
            "raw_transform_equivalence_checks":len(sets),"design":"encounter row permutation, repeat patients retained",
            "shared_held_sha256":membership_sha(data.frame.iloc[idx])}


def ablation_design(plan):
    groups = plan["groups"]
    all_steps = list(groups)
    return ({f"ADD_{letter}":all_steps[:i+1] for i,letter in enumerate(all_steps)} |
            {f"DROP_{letter}":[g for g in all_steps if g!=letter] for letter in all_steps})


def ablation_fit(data, plan, family, fold, design, stage):
    spec = ablation_design(plan)[design]
    selected = {f for label in spec for f in plan["groups"][label]}
    if len(selected)==38:
        raise ValueError("The existing full model is reused")
    definition = data.schema | {k:[f for f in data.schema[k] if f in selected] for k in ("numeric","categorical")}
    fit = data.folds!=fold
    reference = data.reference[family,fold]
    begin = perf_counter()
    pipeline = make_preprocessor(FAMILIES[family],definition)
    x = pipeline.fit_transform(data.base.loc[fit])
    h = pipeline.transform(data.base.loc[~fit])
    prep_time = perf_counter()-begin
    feature_names(pipeline,definition).to_csv(stage/"MAPPING.csv",index=False)
    params = reference["parameters"]
    estimator = LogisticRegression(**params) if family=="lr" else xgb.XGBClassifier(**params,device="cpu",missing=np.nan)
    start = perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        estimator.fit(x if family=="lr" else dense(x), data.y[fit])
    fit_time = perf_counter()-start
    if list(estimator.classes_)!=[0,1] or any(issubclass(w.category,ConvergenceWarning) for w in caught):
        raise ValueError("Ablation convergence or positive label differs")
    model_file = stage/("estimator.ubj" if family=="xgb" else "estimator.joblib")
    if family=="lr":
        joblib.dump(estimator,model_file,compress=1)
        reloaded = joblib.load(model_file)
    else:
        estimator = estimator.get_booster()
        if estimator.num_boosted_rounds()!=params["n_estimators"]:
            raise ValueError("Ablation boosting rounds differ")
        estimator.save_model(model_file)
        reloaded = open_model(model_file,family,"cpu",6)
    pre = stage/"preprocessor.joblib"
    joblib.dump(pipeline,pre,compress=1)
    start = perf_counter()
    prediction = predict(estimator,h,family)
    predict_time = perf_counter()-start
    copied = joblib.load(pre).transform(data.base.loc[~fit])
    error = float(np.max(np.abs(prediction-predict(reloaded,copied,family))))
    if error>1e-12:
        raise ValueError("Ablation reload identity differs")
    oof = data.outer.loc[~fit].assign(arm=f"{family}_{design}",probability=prediction)
    oof.to_parquet(stage/"PREDICTIONS.parquet",index=False)
    pd.testing.assert_frame_equal(pd.read_parquet(stage/"PREDICTIONS.parquet"),oof.reset_index(drop=True))
    return {"family":family,"fold":fold,"design":design,"groups":spec,"features":len(selected),"metrics":score(data.y[~fit],prediction),
            "fit_sha256":membership_sha(data.frame.loc[fit]),"held_sha256":membership_sha(data.frame.loc[~fit]),
            "fit_n":int(fit.sum()),"held_n":int((~fit).sum()),"historical_reference_sha256":reference["model_sha256"],
            "parameters":params,"prep_seconds":prep_time,"fit_seconds":fit_time,"prediction_seconds":predict_time,
            "model_sha256":sha256(model_file),"preprocessor_sha256":sha256(pre),"reload_max_abs":error,
            "warnings":[str(w.message) for w in caught]}


def ablation_aggregate(data,plan,lookup,stage):
    predictions,folds,pooled = {},[],[]
    baseline_records = []
    for family in plan["ablation"]["families"]:
        full = f"{family}_ADD_E"
        predictions[full] = data.oof[family].probability.to_numpy()
        baseline_records.append(data.oof[family][[ID,GROUP,"fold","label","probability"]].assign(arm=full))
        for fold in FOLDS:
            hold = data.folds==fold
            folds.append({"family":family,"design":"ADD_E","fold":fold,"historical":True,
                         **score(data.y[hold],predictions[full][hold])})
        for design in ablation_design(plan):
            if design=="ADD_E":
                continue
            a = f"{family}_{design}"
            rows = []
            for fold in FOLDS:
                path,record = lookup("ablation",a,fold)
                rows.append(pd.read_parquet(path/"PREDICTIONS.parquet"))
                if record["design"]!=design or record["fold"]!=fold:
                    raise ValueError("Ablation fold checkpoint binding differs")
                folds.append({"family":family,"design":design,"fold":fold,"historical":False,
                              "fit_seconds":record["fit_seconds"],"prep_seconds":record["prep_seconds"],
                              "prediction_seconds":record["prediction_seconds"],**record["metrics"]})
            result = align_outer(data.outer,pd.concat(rows,ignore_index=True),a)
            baseline_records.append(result)
            predictions[a] = result.probability.to_numpy()
        for design in ablation_design(plan):
            p = predictions[f"{family}_{design}"]
            pooled.append({"family":family,"design":design,"historical":design=="ADD_E",
                           **score(data.y,p)})
    pd.concat(baseline_records,ignore_index=True).to_parquet(stage/"ABLATION_OUTER_OOF.parquet",index=False)
    fold_frame = pd.DataFrame(folds)
    fold_frame.to_csv(stage/"ABLATION_FOLD_METRICS.csv",index=False)
    output = pd.DataFrame(pooled)
    for metric in ("ap","auroc","brier","log_loss"):
        combined = fold_frame.groupby(["family","design"])[metric]
        summary = combined.agg(["mean","std"]).rename(columns={"mean":f"outer_mean_{metric}","std":f"outer_sd_{metric}"})
        output = output.merge(summary,on=["family","design"],validate="one_to_one")
    output.to_csv(stage/"FEATURE_GROUP_ABLATION_RESULTS.csv",index=False)
    options = plan["bootstrap"]
    arms,draws = paired_rank_bootstrap(data.y,data.frame[GROUP],predictions,options["replicates"],options["seed"])
    np.savez_compressed(stage/"PAIRED_DRAWS.npz",arms=np.asarray(arms),draws=draws)
    comparisons = []
    for m in plan["ablation"]["families"]:
        variants = [(f"ADD_{y}",f"ADD_{x}") for x,y in zip("ABCD","BCDE")] + [("ADD_E",f"DROP_{g}") for g in "ABCDE"]
        for left,right in variants:
            for i,metric in enumerate(("ap","auroc")):
                a,b = arms.index(f"{m}_{left}"),arms.index(f"{m}_{right}")
                values = draws[:,a,i]-draws[:,b,i]
                finite = values[np.isfinite(values)]
                lower,upper = np.quantile(finite,[.025,.975])
                rows = output.loc[output.family.eq(m)].set_index("design")
                difference = rows.loc[left,metric]-rows.loc[right,metric]
                fold_left = fold_frame.loc[fold_frame.family.eq(m)&fold_frame.design.eq(left)].set_index("fold")[metric]
                fold_right = fold_frame.loc[fold_frame.family.eq(m)&fold_frame.design.eq(right)].set_index("fold")[metric]
                comparisons.append({"family":m,"metric":metric,"left":left,"right":right,"value":difference,
                    "lower_95":lower,"upper_95":upper,"valid_replicates":len(finite),"outer_positive":int((fold_left>fold_right).sum())})
    pd.DataFrame(comparisons).to_csv(stage/"PAIRED_BOOTSTRAP_RESULTS.csv",index=False)
    return {"replicates":options["replicates"],"model_variants":len(predictions),"rows_per_variant":len(data.y),
            "comparisons":len(comparisons),"new_ablations":int((~fold_frame.historical).sum()),
            "oof_sha256":sha256(stage/"ABLATION_OUTER_OOF.parquet")}

