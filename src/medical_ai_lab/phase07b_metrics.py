"""Nested selection, aligned ranking and paired patient-bootstrap metrics."""
import numpy as np
import pandas as pd

from .partition import GROUP,ID


def select_candidate(arm,options,scores,config):
    losses = {}
    for candidate in options:
        found = [row for row in scores if row["candidate"]==candidate["id"]]
        if (len(found)!=3 or {row["inner"] for row in found}!={1,2,3}
                or not all(row["source"]=="inner_held" for row in found)):
            raise ValueError("Candidate selection requires exactly three complete inner held folds")
        aps = [row["metrics"]["ap"] for row in found]
        if not np.isfinite(aps).all():
            raise ValueError("Nonfinite candidate AP")
        losses[candidate["id"]] = float(np.mean(aps))
    maximum = max(losses.values())
    tolerance = config["weight_tie_tolerance"] if arm.startswith("B_") else (
        config["feature_simplicity_tolerance"] if arm.startswith("C_") else 0.)
    # Candidate order encodes low weight, simple feature set or fixed manifest order.
    best = next(c for c in options if maximum-losses[c["id"]]<=tolerance)
    return {"choice":best,"max_inner_ap":maximum,"means":losses,"tolerance":tolerance,
            "selection_source":"inner_only"}


def align_outer(expected,rows,arm):
    fields = [ID,GROUP,"label","fold"]
    if len(rows)!=len(expected) or not rows[ID].is_unique or not rows.arm.eq(arm).all():
        raise ValueError("Outer coverage or model arm differs")
    aligned = expected[fields].merge(rows,on=fields,how="left",sort=False,validate="one_to_one")
    if aligned.probability.isna().any() or aligned.groupby(GROUP).fold.nunique().max()!=1:
        raise ValueError("Outer probabilities and frozen encounter labels are not aligned")
    values = aligned.probability.to_numpy()
    if not np.isfinite(values).all() or ((values<0)|(values>1)).any():
        raise ValueError("Invalid outer probability")
    return aligned


def rank_inputs(y,p,codes):
    order = np.argsort(-p,kind="stable")
    cuts = np.r_[0,np.flatnonzero(np.diff(p[order])!=0)+1]
    return y[order],codes[order],cuts


def weighted_rank(precomputed,weights):
    y,g,cuts = precomputed
    sample_weight = weights[g]
    total = np.add.reduceat(sample_weight,cuts)
    pos = np.add.reduceat(sample_weight*y,cuts)
    neg = total-pos
    pos_total,neg_total = pos.sum(),neg.sum()
    if not pos_total or not neg_total:
        return np.nan,np.nan
    tp,n = np.cumsum(pos),np.cumsum(total)
    precision = np.divide(tp,n,out=np.zeros_like(tp,dtype=float),where=n!=0)
    ap = np.dot(pos,precision)/pos_total
    auc = np.dot(neg,tp-.5*pos)/(pos_total*neg_total)
    return float(ap),float(auc)


def paired_rank_bootstrap(y,patients,predictions,replicates,seed):
    y = np.asarray(y,dtype=np.int64)
    codes,names = pd.factorize(np.asarray(patients),sort=True)
    if len(y)!=len(codes) or (codes<0).any() or set(np.unique(y))!={0,1}:
        raise ValueError("Valid patient grouping and binary outcomes are required")
    arms = list(predictions)
    if not all(np.shape(p)==np.shape(y) and np.isfinite(p).all() for p in predictions.values()):
        raise ValueError("Paired predictions and labels are not aligned")
    rank = [rank_inputs(y,np.asarray(predictions[arm]),codes) for arm in arms]
    rng = np.random.default_rng(seed)
    results = np.empty((replicates,len(arms),2))
    people = len(names)
    for repetition in range(replicates):
        counts = np.bincount(rng.integers(people,size=people),minlength=people)
        results[repetition] = [weighted_rank(data,counts) for data in rank]
    return arms,results


def intervals(arms,arrays,pooled):
    refs = {"A_XGB":"REF_XGB","B_LR":"REF_LR","B_XGB":"REF_XGB","C_LR":"REF_LR","C_XGB":"REF_XGB"}
    comparisons = [(arm,None) for arm in arms] + list(refs.items()) + [("A_XGB","REF_LR"),("A_XGB","REF_RF")]
    rows = []
    for arm,reference in comparisons:
        data = arrays[:,arms.index(arm)]
        if reference:
            data = data-arrays[:,arms.index(reference)]
        for column,metric in enumerate(("ap","auroc")):
            point = pooled[arm][metric]-(pooled[reference][metric] if reference else 0)
            rep = data[:,column]
            finite = rep[np.isfinite(rep)]
            lower,upper = np.quantile(finite,[.025,.975])
            rows.append({"arm":arm,"reference":reference,"metric":metric,"value":point,
                         "lower_95":float(lower),"upper_95":float(upper),"valid_replicates":len(finite),
                         "invalid_replicates":len(rep)-len(finite)})
    return rows
