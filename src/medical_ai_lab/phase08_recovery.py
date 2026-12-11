"""Recover the published prediction checkpoint under the original statistical plan."""
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from . import phase08_evaluate as evaluation
from . import phase08_metrics as stats
from .partition import read_json
from .phase08_access import CHECKPOINT_FILE, LOCK, OUT, checked_lock, checkpoint, exclusive_json, now
from .uci_source import sha256


def offset(lp, weights, events, totals):
    """Use independent safeguarded Newton steps and retire solved draws."""
    result = np.full(len(totals), np.nan)
    active = np.flatnonzero((events > 0) & (events < totals))
    x, low, high = np.zeros(len(totals)), np.full(len(totals), -100.), np.full(len(totals), 100.)
    for _ in range(64):
        if not len(active):
            break
        w = weights[active]
        p = expit(lp+x[active,None])
        delta = (w*p).sum(axis=1)-events[active]
        solved = np.abs(delta) <= 1e-12*totals[active]
        result[active[solved]] = x[active[solved]]
        if solved.all():
            break
        derivative = (w*p*(1-p)).sum(axis=1)
        active = active[~solved]
        delta = delta[~solved]
        low[active] = np.where(delta<0,x[active],low[active])
        high[active] = np.where(delta>0,x[active],high[active])
        step = x[active]-stats.divide(delta,derivative[~solved])
        x[active] = np.where((step>low[active])&(step<high[active]),step,(low[active]+high[active])/2)
    return result


def resample(y,p,codes,draws,cfg,*,fair=False):
    keys=list(stats.FAIR_METRICS if fair else stats.BASE_METRICS)
    eps=np.finfo(float).eps
    clipped=p.clip(eps,1-eps)
    columns={"brier":np.square(p-y)}
    if fair:
        columns.update(mean_risk=p,event_rate=y)
    else:
        columns["log_loss"]=-y*np.log(clipped)-(1-y)*np.log1p(-clipped)
    points=[f"{t:.2f}" for t in cfg["fairness_thresholds"]] if fair else []
    for t in points:
        flag=p>=float(t)
        columns.update({f"called_{t}":flag,f"hits_{t}":flag*y})
        keys.extend(f"{name}_{t}" for name in ("sensitivity","precision","specificity"))
    matrix=np.column_stack(list(columns.values())).astype(float)
    positions={name:i for i,name in enumerate(columns)}
    result={key:np.empty(len(draws)) for key in keys}
    clip=cfg["calibration"]["logit_clip"]
    lp=logit(p.clip(clip,1-clip))
    chunk=cfg["bootstrap"]["chunk"]
    for start in range(0,len(draws),chunk):
        block=slice(start,start+chunk)
        w=draws[block][:,codes].astype(float)
        total=w.sum(axis=1)
        product=w@matrix
        def numerator(key):
            return product[:,positions[key]]
        ap,auc=stats.weighted_ranks(y,p,w)
        result["ap"][block],result["auroc"][block]=ap,auc
        result["brier"][block]=stats.divide(numerator("brier"),total)
        if not fair:
            result["log_loss"][block]=stats.divide(numerator("log_loss"),total)
            continue
        events=numerator("event_rate")
        rate=stats.divide(events,total)
        result["event_rate"][block]=rate
        result["mean_risk"][block]=stats.divide(numerator("mean_risk"),total)
        result["ap_above_prevalence"][block]=ap-rate
        result["ap_lift"][block]=stats.divide(ap,rate)
        result["calibration_in_the_large"][block]=offset(lp,w,events,total)
        for t in points:
            hits,called=numerator(f"hits_{t}"),numerator(f"called_{t}")
            result[f"sensitivity_{t}"][block]=stats.divide(hits,events)
            result[f"precision_{t}"][block]=stats.divide(hits,called)
            result[f"specificity_{t}"][block]=stats.divide(total-events-called+hits,total-events)
    return result


def equivalence(cfg):
    rng=np.random.default_rng(123)
    y=rng.binomial(1,.15,730)
    p=np.round(rng.uniform(.01,.65,len(y)),2)
    codes,draws=stats.patient_draws(np.arange(len(y))//2,131,42)
    errors={}
    with threadpool_limits(2):
        for probability in (p,np.full(len(y),.11143)):
            for fair in (False,True):
                original=stats.resampled(y,probability,codes,draws,cfg,fair=fair)
                revised=resample(y,probability,codes,draws,cfg,fair=fair)
                for field in original:
                    np.testing.assert_allclose(revised[field],original[field],atol=1e-8,rtol=0,equal_nan=True)
                    delta=np.abs(revised[field]-original[field])
                    errors[field]=max(errors.get(field,0),float(np.nanmax(delta)) if np.isfinite(delta).any() else 0)
    return errors


def recover():
    cfg=checked_lock()["analysis"]
    prior=checkpoint()
    proof=OUT/"POST_ACCESS_EXECUTION_RECOVERY.json"
    payload={"reason":"The original command ended before atomic publication of the subgroup results",
             "change":"Batched float products and per-draw convergence of the identical calibration offset equation",
             "original_lock_sha256":sha256(LOCK),
             "prediction_sha256":prior["files"][CHECKPOINT_FILE],
             "implementation_sha256":sha256(Path(__file__)),
             "synthetic_max_abs_difference":equivalence(cfg),"test_decoded_again":False}
    if proof.exists():
        saved=read_json(proof)
        if any(saved.get(k)!=v for k,v in payload.items()):
            raise ValueError("Recovery implementation or verification changed")
    else:
        exclusive_json(proof,payload|{"registered_at":now()})
    original_evaluation,original_subgroup=evaluation.resampled,stats.resampled
    evaluation.resampled=stats.resampled=resample
    try:
        return evaluation.evaluate()
    finally:
        evaluation.resampled,stats.resampled=original_evaluation,original_subgroup
