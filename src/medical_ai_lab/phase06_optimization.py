"""Train-only descriptive review and non-executable optimization candidates."""
from itertools import product
import random

import numpy as np
import pandas as pd
import yaml

from .clinical_features import PREP,SCHEMA_FILE,schema
from .cohort import BINARY
from .core import write_json
from .partition import read_json
from .phase04_data import LR
from .phase05_data import OUT as PHASE05
from .phase06_data import AUDIT,DRAFT,OUT,check_source,frame_check,train_identity
from .uci_source import sha256

LABS = ("A1Cresult","max_glu_serum")


def frozen_draft():
    draft = yaml.safe_load(DRAFT.read_bytes())
    if (draft["state"]!="proposal_only" or draft["training_authorized"] or
            draft["frozen_schema_replacement_authorized"] or not draft["feature_variant_requires_new_schema"]):
        raise PermissionError("Optimization proposals cannot modify or train the primary model")
    return draft


def proposed_grid(space, reference, count, seed):
    grid = [dict(zip(space,terms,strict=True)) for terms in product(*space.values())]
    point = {k:reference[k] for k in space}
    grid.remove(point)
    options = [point,*random.Random(seed).sample(grid,count-1)]
    return [{"trial":f"draft_{i:02d}","reference":i==0,"parameters":reference | cfg}
            for i,cfg in enumerate(options)]


def summarize(table, columns):
    grouped = table.groupby(columns,dropna=False,observed=True)[BINARY].agg(n="size",events="sum").reset_index()
    grouped["event_rate"] = grouped.events/grouped.n
    return grouped


def audit_opportunities(result):
    draft = frozen_draft()
    train,expected = train_identity()
    identity = read_json(AUDIT)
    definition = schema()
    features = definition["numeric"] + definition["categorical"]
    sample = train[[*features,BINARY]].copy()
    sample["prior_inpatient_band"] = pd.cut(pd.to_numeric(sample.number_inpatient,errors="coerce"),
                                         [-1,0,1,2,np.inf],labels=["0","1","2","3+"])
    sample["prior_emergency_band"] = pd.cut(pd.to_numeric(sample.number_emergency,errors="coerce"),
                                         [-1,0,1,np.inf],labels=["0","1","2+"])
    lab_rows, context_rows = [], []
    for lab in LABS:
        states = sample[lab]
        normalized = np.select([states.eq("None"),states.eq("Norm"),states.str.startswith(">",na=False)],
                               ["not recorded as measured","measured normal","measured abnormal"],default="unresolved")
        coded = sample.assign(lab_result=states,measurement=normalized)
        lab_rows.extend(summarize(coded,["lab_result","measurement"]).assign(lab=lab).to_dict("records"))
        for variable in ("age","gender","prior_inpatient_band","prior_emergency_band","diabetesMed"):
            stratified = summarize(coded.assign(stratum=coded[variable].astype(str)),["stratum","measurement"])
            context_rows.extend(stratified.assign(lab=lab,variable=variable).to_dict("records"))
    tables = OUT/"tables"
    tables.mkdir(exist_ok=True)
    pd.DataFrame(lab_rows).to_csv(tables/"TRAIN_GLYCEMIC_MEASUREMENT.csv",index=False)
    pd.DataFrame(context_rows).to_csv(tables/"TRAIN_GLYCEMIC_BY_CONTEXT.csv",index=False)
    utilization = summarize(sample,["prior_inpatient_band","prior_emergency_band"])
    utilization.to_csv(tables/"TRAIN_PRIOR_UTILIZATION.csv",index=False)
    summarize(sample,["age","prior_inpatient_band"]).to_csv(tables/"TRAIN_AGE_AND_PRIOR_INPATIENT.csv",index=False)
    registry = pd.read_csv(PREP/"full_train/logistic/feature_names.csv")
    inventory = []
    for field in features:
        values = sample[field]
        inventory.append({"field":field,"kind":"numeric" if field in definition["numeric"] else "categorical",
                          "train_observed_cardinality":int(values.nunique(dropna=False)),
                          "encoded_columns":int(registry.source_field.eq(field).sum()),
                          "no_use_or_none":int(values.isin(["No","None"]).sum()),
                          "documented_missing_or_unknown":int(values.isna().sum()+values.isin(["?","__MISSING__","__UNKNOWN__"]).sum())})
    pd.DataFrame(inventory).to_csv(tables/"TRAIN_FROZEN_FEATURE_REVIEW.csv",index=False)
    lr_oof = pd.read_parquet(check_source(identity["selected_oof"][LR]))
    frame_check(lr_oof,expected,folds=True)
    cut = np.quantile(lr_oof.probability,.9)
    top = lr_oof.loc[lr_oof.probability.ge(cut),"label"]
    searches = {}
    for prefix in ("rf","xgb"):
        source = read_json(PHASE05/f"{prefix.upper()}_MODEL_SELECTION.json")
        options = pd.read_csv(PHASE05/f"{prefix.upper()}_HYPERPARAMETER_SEARCH.csv")
        next_ = draft[f"{prefix}_local"]
        searches[prefix] = {"phase05_winner":source["parameters"],"phase05_trial":source["trial"],
                            "phase05_boundary":source["boundary"],"cv_ap_min":float(options.mean_cv_ap.min()),
                            "cv_ap_max":float(options.mean_cv_ap.max()),
                            "cv_ap_winner":source["mean_cv_ap"],"planned_space":next_["space"],
                            "planned_trials":proposed_grid(next_["space"],source["parameters"],
                                                           next_["candidates"],draft["seed"])}
    original = {r["model_id"]: {k:r[k] for k in ("ap","auroc","brier","log_loss")}
                for r in result["results"] if r["method"]=="original"}
    doc = {"state":"proposal_only","training_authorized":False,"validation_retuned":False,
           "train_rows":len(train),"frozen_schema_sha256":sha256(SCHEMA_FILE),"draft_sha256":sha256(DRAFT),
           "frozen_predictor_count":len(features),"full_encoded_width":len(registry),"original_validation":original,
           "search":searches,"class_weight":draft["class_weight"],
           "feature_variants":{"new_schema_required":True,"deployment_timing_review_required":True,
                               "proposals":draft["derived_feature_proposals"]},
           "missingness":{"labels":lab_rows,"unrecorded_as_normal":False,"mechanism_identified":False},
           "selected_lr_oof_high_risk_decile":{"n":len(top),"events":int(top.sum()),"event_rate":float(top.mean()),
                                             "recall_at_decile":float(top.sum()/lr_oof.label.sum()),
                                             "interpretation":"Descriptive Train quantile with ties included; selection-dependent"},
           "patient_level_optimization":"nested_train_cross_validation_after_approval"}
    write_json(OUT/"MODEL_OPTIMIZATION_ASSESSMENT.json",doc)
    return doc
