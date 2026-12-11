"""Read the immutable prediction checkpoint and publish prespecified aggregates."""
from hashlib import sha256 as bytes_sha256
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .core import ROOT, write_json
from .partition import GROUP, ID, read_json
from .phase08_access import AUDIT, CHECKPOINT_FILE, LOCK, MODES, PHASE05, PHASE06, PHASE07B, PHASE07C, PREDICTIONS, PRIVATE
from .phase08_access import checked_lock, checkpoint
from .phase08_metrics import BASE_METRICS, ci_plan, classify, clinical_replication, curves, decision
from .phase08_metrics import patient_draws, performance, resampled, subgroup_evaluation
from .publication import fingerprints, stage_directory
from .uci_source import sha256


RESULTS=PRIVATE/"evaluation"


def csv(path,values):
    pd.DataFrame(values).to_csv(path,index=False)


def development_comparison(performance_frame):
    name={"M00_Dummy_Prior":"Dummy","M01_LR_L2":"LR","M02_RandomForest":"RF","M03_XGBoost":"XGBoost"}
    historical=pd.read_csv(PHASE05/"FOUR_MODEL_COMPARISON.csv")
    phase6=pd.read_csv(PHASE06/"CALIBRATION_RESULTS.csv")
    label=phase6.loc[phase6.model_id.eq("M01_LR_L2")&phase6.method.eq("isotonic")].iloc[0]
    oof=read_json(PHASE07B/"acceptance.json")["model_comparison"]
    rows=[]
    for item in historical.itertuples():
        d={"model":name[item.model_id],"partition":"Phase 5 Development Validation","source":"archived uncalibrated"}
        rows.append(d|{k:float(getattr(item,f"validation_{k}")) for k in BASE_METRICS})
    rows.append({"model":"LR_Isotonic","partition":"Phase 6 Development Validation","source":"archived isotonic"}|
                {k:float(label[k]) for k in BASE_METRICS})
    for short in ("LR","RF","XGB"):
        data=oof["REF_"+short]["pooled"]
        rows.append({"model":"XGBoost" if short=="XGB" else short,"partition":"Phase 7B Fixed Outer OOF",
                     "source":"fixed reference fold models"}|{k:data[k] for k in BASE_METRICS})
    for item in performance_frame:
        rows.append({"model":item["model"],"partition":"Phase 8 Internal Holdout Test","source":"original" if
                     item["model"]!="LR_Isotonic" else "locked secondary"}|{k:item[k] for k in BASE_METRICS})
    return rows


def source_replication():
    raw=pd.read_csv(PHASE07C/"tables/NONLINEAR_AND_LAB_COUNTS.csv",keep_default_na=False)
    set_=raw.loc[raw.variable.isin(["number_inpatient","A1Cresult","max_glu_serum"])].copy()
    name=set_.level.map({"None":"Not measured or recorded","Norm":"Measured normal"})
    set_["level"]=name.fillna(set_.level)
    set_.loc[set_.level.str.startswith(">"),"level"]="Measured abnormal"
    result=set_.groupby(["variable","level"],sort=False)[["n","events"]].sum().reset_index()
    result["train_observed_rate"]=result.events/result.n
    return result


def compute(frame, cfg, stage):
    samples=cfg["bootstrap"]
    y=frame.label.to_numpy(dtype=np.int8)
    if not frame[ID].is_unique or set(y)!={0,1}:
        raise ValueError("The inference checkpoint lacks aligned labels or unique encounters")
    codes,draws=patient_draws(frame[GROUP],samples["replicates"],samples["seed"])
    performance_rows,calibration_rows,bin_rows,threshold_rows,boot_rows,paired=[],[],[],[],[],[]
    stored={}
    metrics={}
    for model in MODES:
        p=frame[model].to_numpy(dtype=float)
        result,bins=performance(y,p,cfg["calibration"]["quantile_bins"],cfg["calibration"]["logit_clip"])
        performance_rows.append({"model":model,"n":len(y),"events":int(y.sum()),"patients":frame[GROUP].nunique(),
                                 "analysis":"main" if model!="LR_Isotonic" else "prespecified secondary"}|result)
        metrics[model]=result
        calibration_rows.append({"model":model,**{k:result[k] for k in ("brier","log_loss","mean_risk","event_rate",
            "calibration_in_the_large","joint_calibration_intercept","calibration_slope","slope_reason",
            "effective_bins","distinct_probabilities","observed_expected_ratio","mean_risk_minus_rate")}})
        bin_rows.extend({"model":model,**row} for row in bins)
        threshold_rows.extend({"model":model,"reference":"technical" if row["threshold"]==.50 else "exploratory",**row}
                              for row in classify(y,p,cfg["thresholds"]))
        all_pr,all_roc=curves(y,p)
        all_pr.to_csv(stage/f"{model}_PR.csv",index=False)
        all_roc.to_csv(stage/f"{model}_ROC.csv",index=False)
        histogram,cut=np.histogram(p,bins=np.linspace(0,1,51))
        csv(stage/f"{model}_RISK_DISTRIBUTION.csv",
            [{"model":model,"lo":a,"hi":b,"n":n} for a,b,n in zip(cut[:-1],cut[1:],histogram,strict=True)])
        boot=resampled(y,p,codes,draws,cfg)
        for metric, values in boot.items():
            stored[f"overall|{model}|{metric}"]=values
            boot_rows.append({"model":model,"metric":metric}|ci_plan(result[metric],values,cfg))
    dummy=metrics["Dummy"]
    if (not np.isclose(dummy["ap"],y.mean(),rtol=0,atol=1e-12) or
            not np.isclose(dummy["auroc"],.5,rtol=0,atol=1e-12) or np.isfinite(dummy["calibration_slope"])):
        raise ValueError("Dummy invariants failed")
    for row,col in zip(performance_rows,calibration_rows,strict=True):
        row["brier_skill_vs_dummy"]=1-row["brier"]/dummy["brier"]
        col["brier_skill_vs_dummy"]=row["brier_skill_vs_dummy"]
    for lhs,rhs in cfg["comparisons"]:
        selected=BASE_METRICS[:3] if (lhs,rhs)==("XGBoost","LR") else BASE_METRICS
        for metric in selected:
            delta=stored[f"overall|{lhs}|{metric}"]-stored[f"overall|{rhs}|{metric}"]
            scope="primary" if (lhs,rhs,metric)==("XGBoost","LR","ap") else "secondary_descriptive"
            paired.append({"left":lhs,"right":rhs,"metric":metric,"inference":scope}|
                          ci_plan(metrics[lhs][metric]-metrics[rhs][metric],delta,cfg))
            stored[f"paired|{lhs}|{rhs}|{metric}"]=delta
    csv(stage/"TEST_MODEL_PERFORMANCE.csv",performance_rows)
    csv(stage/"TEST_CALIBRATION_RESULTS.csv",calibration_rows)
    csv(stage/"TEST_CALIBRATION_BINS.csv",bin_rows)
    csv(stage/"TEST_THRESHOLDS.csv",threshold_rows)
    csv(stage/"TEST_MODEL_BOOTSTRAP.csv",boot_rows)
    csv(stage/"PAIRED_BOOTSTRAP_RESULTS.csv",paired)
    dca,dca_ci,dca_draws=decision(y,frame,codes,draws,cfg)
    csv(stage/"TEST_DCA_RESULTS.csv",dca)
    csv(stage/"TEST_DCA_BOOTSTRAP.csv",dca_ci)
    stored.update({f"dca|{key}":array for key,array in dca_draws.items()})
    counts,fair,fair_draws=subgroup_evaluation(frame,codes,draws,cfg)
    csv(stage/"TEST_SUBGROUP_COUNTS.csv",counts)
    csv(stage/"TEST_SUBGROUP_RESULTS.csv",fair)
    raw_age=frame.age.astype("string").fillna("Unrecorded")
    csv(stage/"TEST_ORIGINAL_AGE_COUNTS.csv",[{"level":level,"n":int(held.sum()),"events":int(y[held].sum()),
          "patients":frame.loc[held,GROUP].nunique(),"event_rate":float(y[held].mean())} for level in sorted(raw_age.unique())
         for held in [raw_age.eq(level).to_numpy(dtype=bool)]])
    for key,arr in fair_draws:
        stored.update({f"fairness|{key}|{metric}":vector for metric,vector in arr.items()})
    replication,clinic_draws=clinical_replication(frame,codes,draws,cfg)
    pd.DataFrame(replication).merge(source_replication(),on=["variable","level"],how="left",
                                    suffixes=("","_train"),validate="one_to_one").to_csv(
                                    stage/"CLINICAL_FINDING_REPLICATION.csv",index=False)
    stored.update({f"clinical|{key}":array for key,array in clinic_draws.items()})
    csv(stage/"FINAL_MODEL_PERFORMANCE_TABLE.csv",development_comparison(performance_rows))
    np.savez_compressed(stage/"BOOTSTRAP_DRAWS.npz",**stored)
    return {"bootstrap_replicates":len(draws),"patient_clusters":draws.shape[1],"prespecified_comparisons":len(paired),
            "subgroups_reported":len(counts),"subgroups_eligible":sum(r["eligible"] for r in counts),
            "draw_weight_sha256":bytes_sha256(draws.tobytes()).hexdigest(),
            "score_output_rows":len(performance_rows),"direction":"higher AP/AUROC, lower Brier/log loss"}


def verified_results():
    meta=read_json(RESULTS/"COMPLETE.json")
    files=fingerprints(RESULTS)
    files.pop("COMPLETE.json")
    if (files!=meta["files"] or meta["lock_sha256"]!=sha256(LOCK)
            or meta["prediction_sha256"]!=checkpoint()["files"][CHECKPOINT_FILE]):
        raise ValueError("Published holdout evaluation differs from its bound checkpoint")
    return meta


def evaluate():
    lock=checked_lock()
    prediction=checkpoint()
    if RESULTS.exists():
        return verified_results()
    frame=pd.read_parquet(PREDICTIONS/CHECKPOINT_FILE)
    start=perf_counter()
    with stage_directory(RESULTS) as stage, threadpool_limits(2):
        outcome=compute(frame,lock["analysis"],stage)
        write_json(stage/"EVALUATION_SUMMARY.json",outcome|{"elapsed_seconds":perf_counter()-start})
        write_json(stage/"COMPLETE.json",{"lock_sha256":sha256(LOCK),"prediction_sha256":prediction["files"][CHECKPOINT_FILE],
                                          "files":fingerprints(stage)})
    return verified_results()
