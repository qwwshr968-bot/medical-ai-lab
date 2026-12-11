"""Unweighted probability mappings and development evaluation."""
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from statsmodels.tools.sm_exceptions import PerfectSeparationError, PerfectSeparationWarning

from .phase04_metrics import score


def probability_vector(values):
    p = np.asarray(values, dtype=float)
    if p.ndim != 1 or not len(p) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Expected a finite one-dimensional probability vector")
    return p


def sigmoid_input(p, clip):
    return logit(np.clip(probability_vector(p), clip, 1-clip)).reshape(-1,1)


def fit_mapping(method, p, y, config):
    p = probability_vector(p)
    y = np.asarray(y)
    if y.shape != p.shape or set(np.unique(y)) != {0,1} or np.ptp(p) == 0:
        raise ValueError("Calibration fitting requires aligned binary outcomes and nonconstant probabilities")
    if method == "sigmoid":
        params = {k:v for k,v in config["sigmoid"].items() if k not in {"clip","input"}}
        clip = config["sigmoid"]["clip"]
        model = LogisticRegression(**params).fit(sigmoid_input(p,clip),y)
        slope, intercept = float(model.coef_[0,0]), float(model.intercept_[0])
        if slope <= 0 or not np.isfinite(slope+intercept) or model.n_iter_[0] >= params["max_iter"]:
            raise ValueError("Sigmoid failed to produce a converged increasing map")
        mapping = {"method":method,"estimator":model,"clip":clip}
        properties = {"parameters":params | {"clip":clip,"input":"logit(original_probability)"},
                      "intercept":intercept,"slope":slope,"iterations":int(model.n_iter_[0])}
    elif method == "isotonic":
        model = IsotonicRegression(**config["isotonic"]).fit(p,y)
        mapping = {"method":method,"estimator":model}
        fitted = model.y_thresholds_
        properties = {"parameters":model.get_params(deep=False),"threshold_count":len(fitted),
                      "distinct_fitted_levels":int(np.unique(fitted).size),
                      "input_range":[float(model.X_min_),float(model.X_max_)],
                      "output_range":[float(fitted.min()),float(fitted.max())]}
    else:
        raise ValueError("Unsupported calibration method")
    return mapping, properties


def mapped(mapping, p):
    p = probability_vector(p)
    model = mapping["estimator"]
    if mapping["method"] == "sigmoid":
        result = model.predict_proba(sigmoid_input(p,mapping["clip"]))[:,1]
    elif mapping["method"] == "isotonic":
        result = model.predict(p)
    else:
        raise ValueError("Unknown saved calibration mapping")
    if np.shape(result) != np.shape(p):
        raise ValueError("Calibrated output has a different length")
    return probability_vector(result)


def diagnostic_slope(y, lp):
    if np.ptp(lp) <= 1e-12:
        return None,"constant or near-constant predicted log odds"
    try:
        with warnings.catch_warnings(record=True) as observed:
            warnings.simplefilter("always",PerfectSeparationWarning)
            fit = sm.GLM(y,sm.add_constant(lp,has_constant="add"),family=sm.families.Binomial()).fit()
        if any(issubclass(w.category,PerfectSeparationWarning) for w in observed):
            return None,"separation in calibration diagnostic"
    except (PerfectSeparationError, np.linalg.LinAlgError, ValueError):
        return None,"unidentifiable calibration diagnostic"
    if not fit.converged or not np.isfinite(fit.params[1]):
        return None,"calibration diagnostic failed to converge"
    return float(fit.params[1]),None


def reliability(y,p,bins):
    boundaries = np.unique(np.quantile(p,np.linspace(0,1,bins+1)))
    membership = np.searchsorted(boundaries[1:-1],p,side="right")
    rows = []
    for label in np.unique(membership):
        selected = membership == label
        rows.append({"bin":len(rows)+1,"n":int(selected.sum()),"mean_predicted":float(p[selected].mean()),
                     "observed":float(y[selected].mean()),"risk_min":float(p[selected].min()),
                     "risk_max":float(p[selected].max())})
    return rows


def diagnostics(y,p,bins):
    p = probability_vector(p)
    y = np.asarray(y)
    out = score(y,p)
    lp = logit(np.clip(p,1e-12,1-1e-12))
    intercept = brentq(lambda difference: expit(lp+difference).mean()-y.mean(),-100,100)
    slope, reason = diagnostic_slope(y,lp)
    groups = reliability(y,p,bins)
    return out | {"intercept":float(intercept),"slope":slope,"slope_reason":reason,
                  "effective_bins":len(groups),"reliability":groups,
                  "ece":sum(b["n"]*abs(b["mean_predicted"]-b["observed"]) for b in groups)/len(p),
                  "distinct_probability_count":int(np.unique(p).size)}


def threshold_statistics(y,p,thresholds):
    """Count encounters at or above each fixed probability threshold."""
    p = probability_vector(p)
    y = np.asarray(y)
    thresholds = np.asarray(thresholds,dtype=float)
    if (p.shape != y.shape or set(np.unique(y)) != {0,1} or thresholds.ndim != 1
            or not len(thresholds) or not np.isfinite(thresholds).all()
            or ((thresholds < 0) | (thresholds >= 1)).any()):
        raise ValueError("DCA requires aligned binary outcomes and thresholds in [0,1)")
    positives, negatives = np.sort(p[y==1]),np.sort(p[y==0])
    n = len(p)
    event_rate = len(positives)/n
    rows = []
    for pt,tp,fp in zip(thresholds,len(positives)-np.searchsorted(positives,thresholds),
                        len(negatives)-np.searchsorted(negatives,thresholds),strict=True):
        tp,fp = int(tp),int(fp)
        fn,tn = len(positives)-tp,len(negatives)-fp
        odds = pt/(1-pt)
        rows.append({"threshold":float(pt),"net_benefit":float(tp/n-fp/n*odds),
                     "treat_all":float(event_rate-(1-event_rate)*odds),"treat_none":0.,
                     "tp":tp,"fp":fp,"tn":tn,"fn":fn,"sensitivity":tp/len(positives),
                     "specificity":tn/len(negatives),"precision":tp/(tp+fp) if tp+fp else None,
                     "f1":2*tp/(2*tp+fp+fn),"action_fraction":(tp+fp)/n})
    return rows


def paired_losses(y, groups, variants, replicates, seed):
    """Common patient resamples for every calibrated-minus-raw loss contrast."""
    codes, patients = pd.factorize(groups,sort=True)
    if (codes < 0).any() or len(codes) != len(y) or not len(patients):
        raise ValueError("Patient grouping required for every probability row")
    y = np.asarray(y)
    sizes = np.bincount(codes).astype(float)
    eps = np.finfo(np.float64).eps

    def losses(p):
        v = np.clip(probability_vector(p),eps,1-eps)
        return {"brier":(p-y)**2,"log_loss":-(y*np.log(v)+(1-y)*np.log1p(-v))}

    contrast = []
    for model, methods in variants.items():
        raw = losses(methods["original"])
        for method in ("sigmoid","isotonic"):
            for metric, values in losses(methods[method]).items():
                delta = values-raw[metric]
                contrast.append((model,method,metric,delta.mean(),np.bincount(codes,weights=delta)))
    cluster_totals = np.column_stack([r[4] for r in contrast])
    rng = np.random.default_rng(seed)
    draws = np.empty((replicates,len(contrast)))
    for start in range(0,replicates,32):
        end = min(start+32,replicates)
        groups_drawn = rng.integers(len(patients),size=(end-start,len(patients)))
        draws[start:end] = cluster_totals[groups_drawn].sum(axis=1)/sizes[groups_drawn].sum(axis=1)[:,None]
    bounds = np.quantile(draws,[.025,.975],axis=0)
    return [{"model_id":r[0],"method":r[1],"metric":r[2],"difference":float(r[3]),
             "lower_95":float(bounds[0,i]),"upper_95":float(bounds[1,i]),"replicates":replicates,
             "patients":len(patients)} for i,r in enumerate(contrast)]
