"""Prespecified encounter-level association with patient-clustered inference."""
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2, norm
from statsmodels.stats.multitest import multipletests
from statsmodels.tools.sm_exceptions import PerfectSeparationError, PerfectSeparationWarning

from .cohort import BINARY
from .partition import GROUP


def reference(variable, plan):
    return plan["references"].get(variable, plan["references"]["other_drugs"])


def bin_counts(values, spec):
    return pd.cut(values, [-np.inf,*spec["upper_bounds"],np.inf], labels=spec["labels"], ordered=True)


def standardized_difference(a, b):
    denom = np.sqrt((a.var(ddof=0)+b.var(ddof=0))/2)
    return float((a.mean()-b.mean())/denom) if denom and np.isfinite(denom) else np.nan


def descriptive(raw, outcome, features, numeric):
    stats = []
    for variable in features:
        values = raw[variable]
        a,b = (values.loc[outcome.eq(y)] for y in (1,0))
        if variable in numeric:
            effect = standardized_difference(a,b)
            for label, group in ((1,a),(0,b)):
                stats.append({"variable":variable,"level":"count","early":label,"denominator":len(group),
                     "n":int(group.count()),"missing":int(group.isna().sum()),"mean":group.mean(),
                     "sd":group.std(),"median":group.median(),"q1":group.quantile(.25),"q3":group.quantile(.75),
                     "min":group.min(),"max":group.max(),"standardized_difference":effect})
        else:
            a,b = a.astype(str),b.astype(str)
            for level in sorted(values.astype(str).unique()):
                effect = standardized_difference(a.eq(level),b.eq(level))
                for label,group in ((1,a),(0,b)):
                    n = int(group.eq(level).sum())
                    missing = int(group.isin(["__MISSING__","?","nan","<NA>"]).sum())
                    stats.append({"variable":variable,"level":level,"early":label,"denominator":len(group),
                                  "n":n,"fraction":n/len(group),"missing":missing,"standardized_difference":effect})
    return pd.DataFrame(stats)


def design_term(values, field, plan, override=None, adjusted=False):
    if field in plan["numeric"] and override is None:
        spec = plan["numeric"][field]
        scale = values.astype(float)/spec["step"] if spec["form"]=="linear" else np.log2(1+values.astype(float))
        unit = f"+{spec['step']} original units" if spec["form"]=="linear" else "doubling of (1 + count)"
        return pd.DataFrame({field:scale}), [{"term":field,"level":unit,"reference":"one unit lower"}], None
    base = override or reference(field,plan)
    values = values.astype(str)
    if field not in {"A1Cresult","max_glu_serum"} and override is None:
        dense = values.value_counts()
        limit = plan["rare_levels"]["min_encounters"]
        if adjusted:
            limit = plan["adjusted_level_count_floor"].get(field,limit)
        rare = set(dense[dense < limit].index)-{base,"__UNKNOWN__","__MISSING__"}
        common = "__UNKNOWN__" if field in {"admission_type_id","admission_source_id"} and "__UNKNOWN__" in dense else "Other sparse levels"
        values = values.mask(values.isin(rare),common)
    order = sorted(set(values)-{base})
    if base not in set(values) or not order:
        raise ValueError("Reference absent or predictor constant")
    columns = {f"{field}::{key}":values.eq(key).astype(float) for key in order}
    return pd.DataFrame(columns), [{"term":term,"level":level,"reference":base} for term,level in zip(columns,order)], values


def checked_glm(matrix, y, group, factor_values, min_count):
    vals = matrix.to_numpy()
    if len(vals)==0 or not np.isfinite(vals).all() or y.nunique()!=2:
        raise ValueError("Incomplete design or outcome")
    for field, values in factor_values.items():
        cell = pd.crosstab(values,y).reindex(columns=[0,1],fill_value=0)
        if cell.min().min()<min_count:
            labels = cell.index[cell.min(axis=1)<min_count].tolist()
            raise ValueError(f"Too few events or nonevents in {field}: {', '.join(labels)}")
    scale = vals[:,1:]
    corr = np.atleast_2d(np.corrcoef(scale,rowvar=False))
    if not np.isfinite(corr).all() or np.linalg.matrix_rank(vals)!=vals.shape[1]:
        raise ValueError("Rank-deficient design")
    with warnings.catch_warnings(record=True) as history:
        warnings.simplefilter("always")
        fit = sm.GLM(y, matrix, family=sm.families.Binomial()).fit(
            maxiter=100,tol=1e-8,cov_type="cluster",cov_kwds={"groups":group,"use_correction":True})
    ses = fit.bse.to_numpy()
    if (not fit.converged or any(issubclass(w.category,PerfectSeparationWarning) for w in history)
            or not np.isfinite(ses).all() or (ses<=0).any()
            or (np.abs(fit.params)>20).any() or (ses>8).any()):
        raise ValueError("Nonconvergence, separation or unstable estimate")
    cov = fit.cov_params().to_numpy()
    if not np.isfinite(cov).all():
        raise ValueError("Nonfinite robust covariance")
    vif = np.diag(np.linalg.pinv(corr))
    diagnostics = {"parameters":vals.shape[1],"rank":vals.shape[1],"condition_number":float(np.linalg.cond(vals)),
                   "max_vif":float(vif.max()),"events_per_parameter":float(y.sum()/vals.shape[1]),
                   "clusters":int(group.nunique()),"iterations":int(fit.fit_history["iteration"])}
    return fit,diagnostics


def associations(data,y,patients,fields,plan,name,mode,overrides=None,focus=None):
    overrides = overrides or {}
    base = {"model":name,"mode":mode,"n":len(data),"patients":int(patients.nunique()),"events":int(y.sum()),
            "covariance":"patient cluster, finite-sample-corrected"}
    terms = {}
    factors = {}
    columns = [pd.DataFrame({"intercept":1.0},index=data.index)]
    try:
        for field in fields:
            design,values,factor = design_term(data[field],field,plan,overrides.get(field),adjusted=len(fields)>1)
            columns.append(design)
            terms[field] = values
            if factor is not None:
                factors[field] = factor
        fit,quality = checked_glm(pd.concat(columns,axis=1),y,patients,factors,
                                  plan["rare_levels"]["min_binary_events_in_level"])
    except (ValueError,np.linalg.LinAlgError,PerfectSeparationError) as error:
        return [base | {"variable":var,"reference":overrides.get(var) or reference(var,plan),
                        "test":"omnibus","status":"not estimable","limitation":str(error)}
                for var in (focus or fields)],base | {"status":"not estimable","limitation":str(error)}
    results = []
    for variable in (focus or fields):
        contrasts = terms[variable]
        names = [row["term"] for row in contrasts]
        params = fit.params[names].to_numpy()
        cov = fit.cov_params().loc[names,names].to_numpy()
        stat = params @ np.linalg.pinv(cov,hermitian=True) @ params
        row = base | {"variable":variable,"status":"converged","limitation":""}
        dof = np.linalg.matrix_rank(cov)
        results.append(row | {"test":"omnibus","reference":contrasts[0]["reference"],
                              "degrees_of_freedom":int(dof),"p_value":float(chi2.sf(stat,dof))})
        for contrast in contrasts:
            co,se = fit.params[contrast["term"]],fit.bse[contrast["term"]]
            lo,hi = co + np.array([-1,1])*norm.ppf(.975)*se
            results.append(row | contrast | {"test":"contrast","coefficient":co,"se":se,"odds_ratio":np.exp(co),
                "lower_95":np.exp(lo),"upper_95":np.exp(hi),"p_value":2*norm.sf(abs(co/se))})
    return results,base | quality | {"status":"converged"}


def adjust_fdr(table):
    for field in ("level","coefficient","se","odds_ratio","lower_95","upper_95","p_value","degrees_of_freedom"):
        if field not in table:
            table[field] = np.nan
    table["fdr_p"] = np.nan
    for _, block in table.groupby(["fdr_family","test"]):
        valid = block.p_value.notna()
        ix = block.index[valid]
        if len(ix):
            table.loc[ix,"fdr_p"] = multipletests(block.loc[ix,"p_value"],method="fdr_bh")[1]
    return table


def output_table(rows, path):
    pd.DataFrame(rows).to_csv(path,index=False)


def run_association(data, plan, stage):
    values = data.base.copy()
    for field in ("admission_type_id","admission_source_id"):
        values[field] = values[field].str.split(" · ",n=1).str[0]
    y = data.frame[BINARY]
    cluster = data.frame[GROUP]
    numeric = list(plan["numeric"])
    descriptive(values,y,data.features,numeric).to_csv(stage/"TABLE_2_OUTCOME_STRATIFIED.csv",index=False)
    valid_gender = values.gender.isin(plan["gender_inference_levels"])
    common = values[numeric].notna().all(axis=1) & valid_gender
    diagnostics,unadjusted,adjusted,nonlinear,lab,levels = [],[],[],[],[],[]
    def fit(columns, mask, fields, name, mode, family, target, refs=None, focus=None):
        records,note = associations(columns.loc[mask],y.loc[mask],cluster.loc[mask],
                                    fields,plan,name,mode,refs,focus)
        target.extend(x | {"fdr_family":family} for x in records)
        diagnostics.append(note)
    for name in data.features:
        mask = valid_gender if name=="gender" else (values[name].notna() if name in numeric else y.notna())
        fit(values,mask,[name],"Unadjusted "+name,"unadjusted","unadjusted",unadjusted)
    controls = []
    for name,block in plan["adjustment"].items():
        controls.extend(block)
        fit(values,common,controls,f"Model {name}","adjusted","adjusted_D" if name=="D" else "adjusted_A_to_C",adjusted)
    for field,spec in plan["nonlinear"].items():
        changed = values.assign(**{field:bin_counts(values[field],spec)})
        fit(changed,common,controls,"Binned "+field,"nonlinear","nonlinear",
            nonlinear,{field:spec["labels"][0]},[field])
        for level,idx in changed.groupby(field,observed=True).groups.items():
            levels.append({"variable":field,"level":str(level),"n":len(idx),
                           "events":int(y.loc[idx].sum()),"event_rate":y.loc[idx].mean()})
    for field in ("A1Cresult","max_glu_serum"):
        for level,idx in values.groupby(field,observed=True).groups.items():
            levels.append({"variable":field,"level":level,"n":len(idx),"patients":cluster.loc[idx].nunique(),
                           "events":int(y.loc[idx].sum()),"event_rate":y.loc[idx].mean()})
        use = values[field].ne("None") & ~values[field].str.startswith("__")
        binary = values.assign(**{field:np.where(use,"Measured","Unmeasured")})
        for scenario,columns,member,ref in (("measurement",binary,y.notna(),"Unmeasured"),
                                           ("measured_result",values,use,"Norm")):
            fit(columns,member,[field],f"{field} {scenario} crude",scenario,
                "laboratory",lab,{field:ref},[field])
            fit(columns,member&common,plan["laboratory_adjustment"]+[field],f"{field} {scenario} adjusted",
                scenario,"laboratory",lab,{field:ref},[field])
    for name,rows in (("UNIVARIABLE_OR_RESULTS",unadjusted),("MULTIVARIABLE_OR_RESULTS",adjusted),
                      ("NONLINEAR_OR_RESULTS",nonlinear),("LABORATORY_OR_RESULTS",lab)):
        adjust_fdr(pd.DataFrame(rows)).to_csv(stage/(name+".csv"),index=False)
    output_table(diagnostics,stage/"STATISTICAL_MODEL_DIAGNOSTICS.csv")
    output_table(levels,stage/"NONLINEAR_AND_LAB_COUNTS.csv")
    return {"n":len(y),"events":int(y.sum()),"patients":int(cluster.nunique()),"adjusted_common_n":int(common.sum()),
            "inference_fits":sum(r["status"]=="converged" for r in diagnostics),
            "nonestimable":sum(r["status"]!="converged" for r in diagnostics)}

