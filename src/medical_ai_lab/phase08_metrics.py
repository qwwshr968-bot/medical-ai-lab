"""Patient-paired performance, calibration, decision and subgroup estimands."""
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.metrics import precision_recall_curve, roc_curve
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import PerfectSeparationWarning

from .partition import GROUP
from .phase04_metrics import score
from .phase06_metrics import threshold_statistics
from .phase08_access import MODES


FAIR_METRICS = ("ap","auroc","brier","mean_risk","event_rate","ap_above_prevalence","ap_lift","calibration_in_the_large")
BASE_METRICS = ("ap","auroc","brier","log_loss")
DCA_MODELS = ("LR","RF","XGBoost","LR_Isotonic")


def divide(a,b):
    return np.divide(a,b,out=np.full(np.broadcast_shapes(np.shape(a),np.shape(b)),np.nan),where=np.asarray(b)!=0)


def valid_float(value):
    return float(value) if np.isfinite(value) else None


def calibration(y,p,bins=10,clip=1e-12):
    y,p = np.asarray(y),np.asarray(p,dtype=float)
    lp=logit(np.clip(p,clip,1-clip))
    rate=y.mean()
    citl=brentq(lambda a: expit(lp+a).mean()-rate,-100,100) if 0<rate<1 else np.nan
    reason=None
    intercept,slope=np.nan,np.nan
    if not 0<rate<1:
        reason="single observed outcome class"
    elif np.ptp(lp)<=1e-12:
        reason="constant predicted log odds; joint intercept and slope are unidentified"
    else:
        try:
            with warnings.catch_warnings(record=True) as notes:
                warnings.simplefilter("always",PerfectSeparationWarning)
                fit=sm.GLM(y,sm.add_constant(lp,has_constant="add"),family=sm.families.Binomial()).fit()
            if fit.converged and np.isfinite(fit.params).all() and not any(
                    issubclass(n.category,PerfectSeparationWarning) for n in notes):
                intercept,slope=fit.params
            else:
                reason="unreliable or separated calibration diagnostic"
        except (ValueError,np.linalg.LinAlgError,RuntimeError):
            reason="diagnostic regression not estimable"
    boundaries=np.unique(np.quantile(p,np.linspace(0,1,bins+1)))
    member=np.searchsorted(boundaries[1:-1],p,side="right")
    groups=[]
    for i,level in enumerate(np.unique(member),1):
        use=member==level
        groups.append({"bin":i,"n":int(use.sum()),"events":int(y[use].sum()),"mean_predicted":p[use].mean(),
                       "observed":y[use].mean(),"risk_min":p[use].min(),"risk_max":p[use].max()})
    return {"calibration_in_the_large":citl,"joint_calibration_intercept":intercept,"calibration_slope":slope,
            "slope_reason":reason,"effective_bins":len(groups),"distinct_probabilities":int(np.unique(p).size),
            "observed_expected_ratio":float(divide(rate,p.mean())),"mean_risk_minus_rate":p.mean()-rate},groups


def performance(y,p,bins,clip):
    ordinary=score(y,p)
    ordinary.pop("risk_quantiles")
    diag,groups=calibration(y,p,bins,clip)
    return ordinary|diag,groups


def classify(y,p,thresholds):
    values=[]
    for record in threshold_statistics(y,p,thresholds):
        tp,tn,fp,fn=(record[k] for k in ("tp","tn","fp","fn"))
        values.append(record|{"npv":valid_float(divide(tn,tn+fn)),
                             "fpr":valid_float(divide(fp,fp+tn)),"n":len(y)})
    return values


def ci(point,air,n,lo,hi):
    good=np.asarray(air,dtype=float)
    finite=good[np.isfinite(good)]
    interval=np.percentile(finite,[lo,hi]) if len(finite) else (np.nan,np.nan)
    return {"value":valid_float(point),"lower_95":valid_float(interval[0]),"upper_95":valid_float(interval[1]),
            "valid_replicates":len(finite),"invalid_replicates":n-len(finite)}


def ci_plan(point,array,cfg):
    plan=cfg["bootstrap"]
    return ci(point,array,plan["replicates"],plan["lower_percentile"],plan["upper_percentile"])


def patient_draws(groups,replicates,seed):
    codes,people=pd.factorize(np.asarray(groups),sort=True)
    if len(people)==0 or (codes<0).any():
        raise ValueError("Complete patient grouping is mandatory")
    rng=np.random.default_rng(seed)
    n=len(people)
    draws=np.empty((replicates,n),dtype=np.uint16)
    for i in range(replicates):
        draws[i]=np.bincount(rng.integers(n,size=n),minlength=n)
    return codes,draws


def weighted_ranks(y,p,weights):
    """Encounter weights from patient multiplicities; group by tied scores."""
    order=np.argsort(-p,kind="stable")
    cuts=np.r_[0,np.flatnonzero(np.diff(p[order])!=0)+1]
    total=np.add.reduceat(weights[:,order],cuts,axis=1,dtype=float)
    pos=np.add.reduceat(weights[:,order]*y[order],cuts,axis=1,dtype=float)
    neg=total-pos
    tp,all_=np.cumsum(pos,axis=1),np.cumsum(total,axis=1)
    pn,nn=pos.sum(axis=1),neg.sum(axis=1)
    precision=np.divide(tp,all_,out=np.zeros_like(tp),where=all_!=0)
    ap=divide((pos*precision).sum(axis=1),pn)
    auroc=divide((neg*(tp-.5*pos)).sum(axis=1),pn*nn)
    ap[nn==0]=np.nan
    return ap,auroc


def weighted_offset(lp,weights,events,total):
    keep=(events>0)&(events<total)
    result=np.full(len(events),np.nan)
    if not keep.any():
        return result
    y=events[keep]/total[keep]
    w=weights[keep]
    lower=np.full(len(w),-100.)
    upper=np.full(len(w),100.)
    x=np.zeros(len(w))
    for _ in range(52):
        p=expit(lp+x[:,None])
        intercept=(w*p).sum(axis=1)/total[keep]
        residual=intercept-y
        if np.max(np.abs(residual))<1e-11:
            result[keep]=x
            return result
        lower=np.where(residual<0,x,lower)
        upper=np.where(residual>0,x,upper)
        derivative=(w*p*(1-p)).sum(axis=1)/total[keep]
        step=x-divide(residual,derivative)
        x=np.where((step>lower)&(step<upper),step,(lower+upper)/2)
    result[keep]=np.where(np.abs((w*expit(lp+x[:,None])).sum(axis=1)/total[keep]-y)<1e-9,x,np.nan)
    return result


def resampled(y,p,codes,draws,cfg,*,fair=False):
    keys=list(BASE_METRICS) if not fair else list(FAIR_METRICS)
    thresholds=cfg["fairness_thresholds"] if fair else []
    stats=("sensitivity","precision","specificity")
    keys.extend(f"{name}_{t:.2f}" for t in thresholds for name in stats)
    result={name:np.empty(len(draws)) for name in keys}
    loss=np.square(p-y)
    clipped=p.clip(np.finfo(float).eps,1-np.finfo(float).eps)
    log_loss=-y*np.log(clipped)-(1-y)*np.log1p(-clipped)
    lp=logit(p.clip(cfg["calibration"]["logit_clip"],1-cfg["calibration"]["logit_clip"]))
    size=cfg["bootstrap"]["chunk"]
    for start in range(0,len(draws),size):
        group=slice(start,start+size)
        w=draws[group][:,codes]
        total=w.sum(axis=1,dtype=float)
        events=w@y
        ap,auc=weighted_ranks(y,p,w)
        result["ap"][group],result["auroc"][group]=ap,auc
        result["brier"][group]=divide(w@loss,total)
        if not fair:
            result["log_loss"][group]=divide(w@log_loss,total)
            continue
        rate=divide(events,total)
        result["event_rate"][group]=rate
        result["mean_risk"][group]=divide(w@p,total)
        result["ap_above_prevalence"][group]=ap-rate
        result["ap_lift"][group]=divide(ap,rate)
        result["calibration_in_the_large"][group]=weighted_offset(lp,w,events,total)
        for t in thresholds:
            call=p>=t
            positive=w@call
            hits=w@(call*y)
            result[f"sensitivity_{t:.2f}"][group]=divide(hits,events)
            result[f"precision_{t:.2f}"][group]=divide(hits,positive)
            result[f"specificity_{t:.2f}"][group]=divide(total-events-positive+hits,total-events)
    return result


def subgroup_labels(frame,cfg):
    rules=cfg["subgroups"]
    missing=rules["missing_label"]
    invalid=rules["unknown_label"]
    other=rules["unexpected_label"]
    age={raw:group for group,levels in rules["age"].items() for raw in levels}
    mappings={"age":age,"sex":{name:name for name in rules["sex"]},"race":{name:name for name in rules["race"]}}
    result={}
    for factor,lookup in mappings.items():
        source=frame["gender" if factor=="sex" else factor].astype("string")
        cleaned=source.str.strip()
        known=cleaned.map(lookup)
        unknown=cleaned.str.lower().isin(["unknown","unknown/invalid","invalid","__unknown__"])
        unrecorded=cleaned.isna()|cleaned.isin(["?","","NA","N/A","__MISSING__"])
        values=known.mask(unknown,invalid).mask(unrecorded,missing).fillna(other)
        order=list(dict.fromkeys([*lookup.values(),invalid,missing,other]))
        result[factor]={value:values.eq(value).to_numpy(dtype=bool) for value in order}
        if not np.all(np.column_stack(list(result[factor].values())).sum(axis=1)==1):
            raise ValueError("Subgroup labels are not exhaustive and mutually exclusive")
    return result


def subgroup_counts(y,codes,rules):
    n=len(y)
    positive=int(y.sum())
    clusters=len(np.unique(codes))
    event_clusters=len(np.unique(codes[y==1]))
    noevent_clusters=len(np.unique(codes[y==0]))
    eligible=(min(positive,n-positive)>=rules["minimum_event_or_nonevent"] and
              clusters>=rules["minimum_patient_clusters"] and
              min(event_clusters,noevent_clusters)>=rules["minimum_event_or_nonevent_clusters"])
    return {"n":n,"patients":clusters,"events":positive,"nonevents":n-positive,
            "event_patient_clusters":event_clusters,"nonevent_patient_clusters":noevent_clusters,
            "event_rate":float(positive/n) if n else np.nan,
            "status":"eligible" if eligible else "insufficient for estimation" if n else "empty",
            "eligible":eligible}


def subgroup_evaluation(frame,codes,draws,cfg):
    values=frame.label.to_numpy()
    counts,results,working=[],[],[]
    for factor,groups in subgroup_labels(frame,cfg).items():
        for level,member in groups.items():
            y=values[member]
            group=codes[member]
            definition={"factor":factor,"subgroup":level}|subgroup_counts(y,group,cfg["subgroups"])
            counts.append(definition)
            for model in MODES:
                p=frame[model].to_numpy()[member]
                base=definition|{"model":model}
                if not definition["eligible"]:
                    for key,v in (("event_rate",definition["event_rate"]),("mean_risk",p.mean() if len(p) else np.nan)):
                        results.append(base|{"metric":key,"value":valid_float(v),"lower_95":None,"upper_95":None,
                                              "valid_replicates":0,"invalid_replicates":0,"wide_interval":False})
                    continue
                boot=resampled(y,p,group,draws,cfg,fair=True)
                summary,_=performance(y,p,cfg["calibration"]["quantile_bins"],cfg["calibration"]["logit_clip"])
                summary["ap_lift"]=summary["ap"]/definition["event_rate"]
                summary["ap_above_prevalence"]=summary["ap"]-definition["event_rate"]
                for point in classify(y,p,cfg["fairness_thresholds"]):
                    for name in ("sensitivity","precision","specificity"):
                        summary[f"{name}_{point['threshold']:.2f}"]=np.nan if point[name] is None else point[name]
                for metric,array in boot.items():
                    record=ci_plan(summary[metric],array,cfg)
                    wide=(metric in ("ap","auroc") and record["lower_95"] is not None and
                          record["upper_95"]-record["lower_95"]>=cfg["subgroups"]["wide_ap_or_auc_interval"])
                    results.append(base|{"metric":metric,"wide_interval":bool(wide)}|record)
                working.append((f"{factor}|{level}|{model}",boot))
    return counts,results,working


def curves(y,p):
    precision,recall,threshold=precision_recall_curve(y,p)
    fpr,tpr,limits=roc_curve(y,p,drop_intermediate=False)
    return pd.DataFrame({"recall":recall,"precision":precision,"threshold":np.r_[threshold,np.nan]}),pd.DataFrame(
        {"fpr":fpr,"tpr":tpr,"threshold":np.where(np.isfinite(limits),limits,np.nan)})


def grouped_weighted(values,codes,draws):
    size=draws.shape[1]
    totals=np.bincount(codes,minlength=size)
    weighted=np.bincount(codes,weights=values,minlength=size)
    return divide(draws@weighted,draws@totals)


def decision(y,frame,codes,draws,cfg):
    specification=cfg["dca"]
    thresholds=np.arange(specification["start_percent"],specification["end_percent"]+1,
                         specification["step_percent"])/100
    rows,intervals=[],[]
    all_draws={}
    for model in DCA_MODELS:
        prob=frame[model].to_numpy()
        for row in threshold_statistics(y,prob,thresholds):
            rows.append({"model":model,"threshold":row["threshold"],"net_benefit":row["net_benefit"],
                         "treat_all":row["treat_all"],"treat_none":row["treat_none"],
                         "delta_all":row["net_benefit"]-row["treat_all"],"delta_none":row["net_benefit"]})
        for point in specification["interval_percent"]:
            pt=point/100
            odds=pt/(1-pt)
            contribution=y-odds*(1-y)
            call=prob>=pt
            values_by_reference={"treat_none":contribution*call,"treat_all":contribution*(call.astype(int)-1)}
            for reference,values in values_by_reference.items():
                numbers=grouped_weighted(values,codes,draws)
                intervals.append({"model":model,"threshold":pt,"contrast":reference}|ci_plan(values.mean(),numbers,cfg))
                all_draws[f"{model}|{point}|{reference}"]=numbers
    for point in specification["interval_percent"]:
        pt=point/100
        allvalues=y-(1-y)*pt/(1-pt)
        numbers=grouped_weighted(allvalues,codes,draws)
        intervals.append({"model":"Treat all","threshold":pt,"contrast":"treat_none"}|ci_plan(allvalues.mean(),numbers,cfg))
        all_draws[f"Treat all|{point}|treat_none"]=numbers
    return rows,intervals,all_draws


def clinical_replication(frame,codes,draws,cfg):
    prior=pd.to_numeric(frame.number_inpatient,errors="coerce")
    bins=pd.cut(prior,[-.5,.5,1.5,2.5,np.inf],labels=cfg["replication"]["prior_inpatient"]).astype("string").fillna("Unresolved")
    groups={"number_inpatient":(bins,[*cfg["replication"]["prior_inpatient"],"Unresolved"])}
    for field in cfg["replication"]["laboratories"]:
        raw=frame[field].astype("string")
        level=np.select([raw.eq("None").fillna(False).to_numpy(dtype=bool),raw.eq("Norm").fillna(False).to_numpy(dtype=bool),
                         raw.str.startswith(">").fillna(False).to_numpy(dtype=bool)],cfg["replication"]["labs"][:3],"Unresolved")
        groups[field]=(pd.Series(level,index=frame.index),cfg["replication"]["labs"])
    rows,samples=[],{}
    for name,(series,labels) in groups.items():
        for level in labels:
            held=series.eq(level).to_numpy(dtype=bool)
            q=frame.loc[held]
            value=q.label.mean()
            counts=grouped_weighted(q.label.to_numpy(),codes[held],draws)
            record={"variable":name,"level":level,"n":len(q),"patients":q[GROUP].nunique(),"events":int(q.label.sum())}
            for model in MODES:
                record[f"{model}_mean_risk"]=q[model].mean()
            rows.append(record|ci_plan(value,counts,cfg))
            samples[f"{name}|{level}"]=counts
    return rows,samples
