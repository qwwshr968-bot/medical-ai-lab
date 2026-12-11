"""Verify checkpoint payloads and publish de-identified explanation evidence."""
from collections import defaultdict
from datetime import datetime
from itertools import combinations
import shutil
import sqlite3

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .core import ROOT, canonical, digest, write_json
from .partition import GROUP, ID, read_json
from .phase04_publish import git
from .phase07c_association import bin_counts, reference
from .phase07c_data import FAMILIES, FOLDS, LOCK, OUT, PRIVATE, checked_lock, load_study, prior_files, seed_for
from .phase07c_engine import CHECKPOINTS, read_checkpoint, scoped_engine, status, verify
from .publication import fingerprints
from .uci_source import sha256


ASSOCIATION=("TABLE_2_OUTCOME_STRATIFIED.csv","UNIVARIABLE_OR_RESULTS.csv","MULTIVARIABLE_OR_RESULTS.csv",
             "NONLINEAR_OR_RESULTS.csv","LABORATORY_OR_RESULTS.csv","STATISTICAL_MODEL_DIAGNOSTICS.csv",
             "NONLINEAR_AND_LAB_COUNTS.csv")
ABLATION=("FEATURE_GROUP_ABLATION_RESULTS.csv","PAIRED_BOOTSTRAP_RESULTS.csv","ABLATION_FOLD_METRICS.csv")


def ordered_rank(frame, by, value, result="rank"):
    table = frame.sort_values([*by,value,"name"],ascending=[True]*len(by)+[False,True]).copy()
    table[result] = table.groupby(by,sort=False).cumcount()+1
    return table


def explain_tables(data,locked,collection,tables):
    plan = locked["association"]
    features = data.features
    columns = np.concatenate([np.arange(len(features))[np.isin(features,fields)]
                              for fields in plan["groups"].values()])
    if len(columns)!=len(features) or len(set(columns))!=len(features):
        raise ValueError("SHAP groups are not a disjoint partition")
    raw_by_model,all_ranks,global_rows,mappings,indices,case_base = {},[],[],[],{},{}
    for family in FAMILIES:
        pieces,x_all,rows = [],[],[]
        for fold in FOLDS:
            held,within,encoded = [],[],[]
            mapping = None
            for path,summary in collection[family,fold]:
                who = pd.read_parquet(path/"identities.parquet")
                with np.load(path/"CONTRIBUTIONS.npz",allow_pickle=False) as payload:
                    idx = payload["indices"]
                    pd.testing.assert_frame_equal(who[[ID,GROUP]].reset_index(drop=True),
                         data.frame.iloc[idx][[ID,GROUP]].reset_index(drop=True))
                    np.testing.assert_array_equal(idx,data.held(fold,summary["batch"]))
                    np.testing.assert_array_equal(who.label,data.y[idx])
                    np.testing.assert_array_equal(who.probability,data.oof[family].probability.to_numpy()[idx])
                    within.append(payload["original"])
                    encoded.append(payload["encoded"])
                keys = pd.read_csv(path/"MAPPING.csv")
                if mapping is None:
                    mapping = keys
                else:
                    pd.testing.assert_frame_equal(mapping,keys)
                held.extend(idx)
                rows.append(who)
            signed = np.concatenate(within)
            e = np.concatenate(encoded)
            mapped = mapping.assign(family=family,fold=fold,position=np.arange(len(mapping)),
                model_sha256=data.reference[family,fold]["model_sha256"],
                preprocessor_sha256=data.reference[family,fold]["preprocessor_sha256"])
            mappings.append(mapped)
            pieces.append(signed)
            x_all.append(pd.DataFrame(e,columns=mapping.encoded_feature))
            values = np.abs(signed)
            weights = dict(zip(features,values.mean(axis=0),strict=True))
            for name,importance in weights.items():
                all_ranks.append({"family":family,"fold":fold,"name":name,"n":len(held),"mean_abs":importance})
        identities = pd.concat(rows,ignore_index=True)
        track_index = data.frame.reset_index().set_index(ID)["index"]
        idx = track_index.loc[identities[ID]].to_numpy()
        np.testing.assert_array_equal(np.sort(idx),data.sample.index)
        values = np.concatenate(pieces)
        if not np.array_equal(identities.fold,data.folds[idx]) or idx.size!=np.unique(idx).size:
            raise ValueError("Shared explanation sample is not unique and aligned")
        if indices:
            np.testing.assert_array_equal(idx,next(iter(indices.values())))
        indices[family] = idx
        raw_by_model[family] = values
        case_base[family] = identities[["expected_value","explained_output"]].to_numpy()
        orig = pd.DataFrame(values,columns=features)
        encoded_values = pd.concat(x_all,ignore_index=True).fillna(0)
        clinical = pd.DataFrame({f"Group {key}":orig[members].sum(axis=1) for key,members in plan["groups"].items()})
        lookup = locked["explanation"]["explainers"][family]["output"]
        for name,values in (("original",orig),("encoded",encoded_values),("clinical_group",clinical)):
            absolute = values.abs()
            table = pd.DataFrame({"name":absolute.columns,"mean_abs":absolute.mean().to_numpy(),
                                  "median_abs":absolute.median().to_numpy(),"mean_signed":values.mean().to_numpy()})
            global_rows.append(table.assign(level=name,family=family,n=len(idx),output_space=lookup))
    stability = ordered_rank(pd.DataFrame(all_ranks),["family","fold"],"mean_abs")
    global_table = ordered_rank(pd.concat(global_rows,ignore_index=True),["family","level"],"mean_abs")
    correspondence = []
    def compare(a,b,kind,family,left,right):
        ranks = a.set_index("name")["rank"].sort_index()
        other = b.set_index("name")["rank"].reindex(ranks.index)
        rho = spearmanr(ranks,other).statistic
        return {"kind":kind,"family":family,"left":left,"right":right,"spearman":rho,
                "top10_overlap":len(set(ranks.nsmallest(10).index)&set(other.nsmallest(10).index)),
                "top20_overlap":len(set(ranks.nsmallest(20).index)&set(other.nsmallest(20).index))}
    for family in FAMILIES:
        subset = stability.loc[stability.family.eq(family)]
        for a,b in combinations(FOLDS,2):
            correspondence.append(compare(subset.loc[subset.fold.eq(a)],subset.loc[subset.fold.eq(b)],"within_family",family,a,b))
    original = global_table.loc[global_table.level.eq("original")]
    for a,b in combinations(FAMILIES,2):
        correspondence.append(compare(original.loc[original.family.eq(a)],original.loc[original.family.eq(b)],
                                      "between_families","all",a,b))
    rank_spread = stability.groupby(["family","name"]).agg(rank_min=("rank","min"),rank_max=("rank","max")).reset_index()
    for path,table in (("ORIGINAL_FEATURE_SHAP_MAPPING.csv",pd.concat(mappings,ignore_index=True)),
                       ("SHAP_GLOBAL_IMPORTANCE.csv",global_table),("SHAP_FOLD_STABILITY.csv",stability)):
        table.to_csv(OUT/path,index=False)
    pd.DataFrame(correspondence).to_csv(tables/"SHAP_RANK_AGREEMENT.csv",index=False)
    rank_spread.to_csv(tables/"SHAP_RANK_RANGES.csv",index=False)
    return indices,raw_by_model,case_base,global_table,stability,pd.DataFrame(correspondence),rank_spread


def shape_levels(data,locked,field):
    raw = data.base[field]
    plan = locked["association"]
    bins = plan["nonlinear"]
    if field in bins:
        return bin_counts(raw,bins[field]).astype(str)
    if field=="num_medications":
        return bin_counts(raw,{"upper_bounds":[10,20,30],"labels":["1–10","11–20","21–30","31+"]}).astype(str)
    return raw.astype(str)


def direction_tables(data,locked,indices,raw,tables):
    dependence,within,direction = [],[],[]
    plan = locked["association"]
    outcome = pd.Series(data.y)
    for family in FAMILIES:
        idx = indices[family]
        signed = pd.DataFrame(raw[family],columns=data.features)
        for name in data.features:
            factor = data.base[name].iloc[idx].reset_index(drop=True)
            if name in plan["numeric"]:
                if name in plan["groups"]["B"]:
                    low,high = factor.eq(0),factor.gt(0)
                    ref,comp = "0","1+"
                else:
                    lo,hi = np.quantile(factor.dropna(),[.25,.75])
                    low,high = factor.le(lo),factor.ge(hi)
                    ref,comp = f"≤{lo:g}",f"≥{hi:g}"
            else:
                ref = reference(name,plan)
                if name in {"admission_type_id","admission_source_id"}:
                    factor = factor.str.split(" · ",n=1).str[0]
                comparable = factor.loc[factor.ne(ref)&~factor.str.startswith("__")].value_counts()
                comp = comparable.index[0] if len(comparable) else None
                low,high = factor.eq(ref),factor.eq(comp) if comp is not None else factor.isna()
            delta = signed.loc[high,name].mean()-signed.loc[low,name].mean()
            direction.append({"family":family,"name":name,"reference":ref,"comparison":comp,
                              "comparison_n":int(high.sum()),"reference_n":int(low.sum()),"mean_signed_delta":delta,
                              "direction":("higher" if delta>1e-10 else "lower" if delta< -1e-10 else "similar")
                              if np.isfinite(delta) else "insufficient range"})
        for name in locked["explanation"]["dependence"]:
            levels = shape_levels(data,locked,name)
            total = pd.DataFrame({"level":levels,"outcome":outcome}).groupby("level").outcome.agg(["size","mean"])
            feature = pd.DataFrame({"level":levels.iloc[idx].to_numpy(),"shap":signed[name]})
            for level,group in feature.groupby("level",sort=False):
                dependence.append({"family":family,"name":name,"level":level,"n":len(group),
                    "mean_signed":group.shap.mean(),"median":group.shap.median(),"q25":group.shap.quantile(.25),
                    "q75":group.shap.quantile(.75),"train_n":int(total.loc[level,"size"]),
                    "observed_train_rate":total.loc[level,"mean"]})
        for primary,secondary in locked["explanation"]["interactions"]:
            one,two = (shape_levels(data,locked,name).iloc[idx].to_numpy() for name in (primary,secondary))
            table = pd.DataFrame({"level":one,"stratum":two,"shap":signed[primary],"observed":data.y[idx]})
            aggregate = table.groupby(["level","stratum"]).agg(n=("shap","size"),contribution=("shap","mean"),
                                                                   observed_rate=("observed","mean")).reset_index()
            within.append(aggregate.assign(family=family,primary=primary,secondary=secondary))
    frames = {"DEPENDENCE_PATTERNS":pd.DataFrame(dependence),"INTERACTION_STRATA":pd.concat(within,ignore_index=True),
              "SHAP_DIRECTION":pd.DataFrame(direction)}
    for name,table in frames.items():
        table.to_csv(tables/(name+".csv"),index=False)
    return frames


def pick_cases(data,locked,indices,raw,base):
    case,private = [],[]
    policy = locked["explanation"]["cases"]
    fields = ("age","number_inpatient","number_emergency","time_in_hospital","A1Cresult","max_glu_serum")
    clinical_summary = {field:shape_levels(data,locked,field).to_numpy() for field in fields}
    for family_index,family in enumerate(FAMILIES):
        idx = indices[family]
        probabilities = data.oof[family].probability.to_numpy()
        cuts = np.quantile(probabilities,[policy["low_quantile"],policy["high_quantile"]])
        used = set()
        rng = seed_for(locked["explanation"]["seed"],4,family_index)
        for direction in ("high","low"):
            enough = probabilities[idx]>=cuts[1] if direction=="high" else probabilities[idx]<=cuts[0]
            for label in (1,0):
                eligible = np.flatnonzero(enough & (data.y[idx]==label))
                group = data.frame.iloc[idx[eligible]][GROUP].to_numpy()
                people = np.sort(np.setdiff1d(group,list(used)))
                draw = rng.choice(people,size=min(policy["per_cell"],len(people)),replace=False)
                for ordinal,patient in enumerate(draw,1):
                    used.add(patient)
                    k = int(rng.choice(eligible[group==patient]))
                    index = idx[k]
                    code = f"{family.upper()}-{direction[0].upper()}{label}-{ordinal}"
                    values = dict(zip(data.features,raw[family][k],strict=True))
                    top_plus = sorted((j for j in values.items() if j[1]>0),key=lambda t:-t[1])[:4]
                    top_minus = sorted((j for j in values.items() if j[1]<0),key=lambda t:t[1])[:4]
                    items = top_plus+top_minus
                    # Display only a compact clinical summary and binned utilization; patient keys stay private.
                    clinical = {field:str(values[index]) for field,values in clinical_summary.items()}
                    row = {"case":code,"family":family,"fold":int(data.folds[index]),"risk_band":direction,
                           "probability":float(probabilities[index]),"outcome":label,"expected":float(base[family][k,0]),
                           "explained_output":float(base[family][k,1]),"summary":clinical,
                           "output_space":locked["explanation"]["explainers"][family]["output"],
                           "decile_bounds":cuts.tolist(),"contributions":[{"name":n,"value":float(v)} for n,v in items],
                           "other":float(sum(values.values())-sum(v for _,v in items))}
                    case.append(row)
                    private.append({ID:int(data.frame.iloc[index][ID]),GROUP:int(patient),"case":code,
                                    "case_hash":digest(canonical(row))})
    return case,private


def permutation_tables(items,tables):
    rows = pd.concat([pd.read_csv(path/"PERMUTATION.csv") for path in items],ignore_index=True)
    fold = rows.groupby(["family","fold","kind","name"])[["ap","auroc","brier"]].mean()
    fold.reset_index().to_csv(tables/"PERMUTATION_FOLD_MEANS.csv",index=False)
    mean = fold.reset_index().groupby(["family","kind","name"])[["ap","auroc","brier"]].agg(["mean","std"])
    mean.columns = ["_".join(pair) for pair in mean.columns]
    summary = ordered_rank(mean.reset_index(),["family","kind"],"ap_mean")
    summary.to_csv(OUT/"GROUPED_PERMUTATION_IMPORTANCE.csv",index=False)
    rows.to_csv(tables/"PERMUTATION_REPEATS.csv",index=False)
    return summary


INTERPRETATION = {
    "age":("Recorded ten-year age bands","Age, comorbidity and care pathways may share associations."),
    "number_inpatient":("Recorded prior-year inpatient utilization","Severity, access and previous care trajectories may explain part of the association."),
    "number_emergency":("Recorded prior-year emergency utilization","Prior illness severity, referral and access can influence utilization."),
    "number_outpatient":("Recorded prior-year outpatient utilization","Access, surveillance and underlying illness affect encounter frequency."),
    "A1Cresult":("Recorded HbA1c test status and categorical result","Clinical indication, test selection, care workflows and recording may affect the association."),
    "max_glu_serum":("Recorded serum glucose test status and categorical result","Clinical indication, test selection, severity and recording may affect the association."),
    "time_in_hospital":("Length of the index inpatient stay","Reason for prolongation, care complexity and discharge context are incompletely measured."),
    "insulin":("Recorded insulin status during index admission","Clinical indications, glycemic severity and prescribing patterns may account for the association."),
    "num_medications":("Number of recorded index-encounter generic medications","Measures treatment complexity as well as clinical severity and contact intensity."),
    "diabetesMed":("Any recorded diabetes medication","Multiple treatment pathways and indications can produce the same record."),
}


def evidence_matrix(features,locked,global_table,stability,direction,perm):
    crude = pd.read_csv(OUT/"UNIVARIABLE_OR_RESULTS.csv")
    adjusted = pd.read_csv(OUT/"MULTIVARIABLE_OR_RESULTS.csv")
    adjusted = adjusted.loc[adjusted.model.eq("Model D")]
    catalog = pd.read_csv(OUT.parent/"phase03/FEATURE_REGISTRY.csv").set_index("field")["clinical_meaning"]
    group = {f:g for g,fields in locked["association"]["groups"].items() for f in fields}
    rows = []
    for name in features:
        u = crude.loc[crude.variable.eq(name)&crude.test.eq("omnibus")].iloc[0]
        subset = adjusted.loc[adjusted.variable.eq(name)]
        om = subset.loc[subset.test.eq("omnibus")]
        q = om.fdr_p.iloc[0] if len(om) else np.nan
        contrast = subset.loc[subset.test.eq("contrast")].copy()
        comparable = direction.loc[direction.name.eq(name)&direction.family.eq("lr")].iloc[0]
        has_matching_effect = False
        if len(contrast):
            contrast["effect_size"] = contrast.coefficient.abs()
            matched = contrast.loc[contrast.level.eq(comparable.comparison)&contrast.reference.eq(comparable.reference)]
            has_matching_effect = not matched.empty or len(contrast)==1 and str(contrast.iloc[0].reference)=="one unit lower"
            most = matched.iloc[0] if not matched.empty else contrast.sort_values("effect_size",ascending=False).iloc[0]
            effect = {key:most[key] for key in ("level","reference","odds_ratio","lower_95","upper_95","p_value","fdr_p")}
        else:
            effect = {key:np.nan for key in ("level","reference","odds_ratio","lower_95","upper_95","p_value","fdr_p")}
        row = {"variable":name,"group":group[name],"unadjusted_omnibus_fdr":u.fdr_p,
               "unadjusted_status":u.status,"adjusted_D_omnibus_fdr":q,
               "adjusted_status":om.status.iloc[0] if len(om) else "not prespecified in Model D",
               **effect}
        ranks,signs = [],[]
        for family in FAMILIES:
            shap = global_table.loc[global_table.family.eq(family)&global_table.level.eq("original")&global_table.name.eq(name)].iloc[0]
            p = perm.loc[perm.family.eq(family)&perm.kind.eq("variable")&perm.name.eq(name)].iloc[0]
            fold = stability.loc[stability.family.eq(family)&stability.name.eq(name),"rank"]
            s = direction.loc[direction.family.eq(family)&direction.name.eq(name)].iloc[0]
            signs.append(s.direction)
            ranks.append(shap["rank"])
            row |= {f"{family}_shap_rank":shap["rank"],f"{family}_rank_min":fold.min(),f"{family}_rank_max":fold.max(),
                    f"{family}_direction":s.direction,f"{family}_permutation_ap_loss":p.ap_mean}
        clinical,context = INTERPRETATION.get(name,(catalog.loc[name],"Care pathways, treatment indication and residual confounding may affect observed results."))
        effect_sign = "higher" if effect["odds_ratio"]>1 else "lower" if effect["odds_ratio"]<1 else "similar"
        agrees = has_matching_effect and effect_sign!="similar" and signs.count(effect_sign)>=2
        if (q<.05 and agrees and sum(r<=15 for r in ranks)>=2):
            classification = "A · Consistent association and predictive contribution"
        elif min(ranks)<=12 and max(ranks)-min(ranks)>=12:
            classification = "B · Model-dependent predictive contribution"
        elif name in locked["association"]["nonlinear"] or name=="age":
            classification = "C · Nonlinear or interaction-dependent patterns examined"
        elif u.status=="not estimable" or (max(ranks)-min(ranks)>=13):
            classification = "E · Uncertain or unstable"
        else:
            classification = "D · Limited contribution in current diagnostics"
        rows.append(row | {"evidence_class":classification,"clinical_interpretation":clinical,
            "potential_confounding":context,"limitations":"Development only. Category effects vary by contrast. Feature ranks and perturbation are separate from conditional odds ratios."})
    output = pd.DataFrame(rows)
    output.to_csv(OUT/"CLINICAL_EVIDENCE_MATRIX.csv",index=False)
    return output


def publish():
    locked = checked_lock()
    run,tasks,attempts = status()
    if not tasks or not all(t["state"]=="Completed" for t in tasks):
        raise ValueError("Phase 7C task ledger is incomplete")
    verify(CHECKPOINTS,run["id"])
    engine = scoped_engine()
    prior = read_json(OUT/"PHASE07C_INTEGRITY_AUDIT.json")
    if prior_files()!=prior["historical"] or git("ls-files","--","data","outputs") or git("remote"):
        raise ValueError("Historic artifacts or local data governance differ")
    tables = OUT/"tables"
    tables.mkdir(exist_ok=True)
    data = load_study(locked)
    previous = PRIVATE.with_name("phase07c_explainability_v1")/"checkpoints/engine.sqlite3"
    with sqlite3.connect(previous.as_uri()+"?mode=ro",uri=True) as old:
        superseded_run, = old.execute("SELECT id FROM runs").fetchone()
        superseded_error, = old.execute("SELECT reason FROM attempts WHERE state='Failed'").fetchone()
        if old.execute("SELECT COUNT(*) FROM tasks WHERE state='Completed'").fetchone()[0]:
            raise ValueError("Superseded run unexpectedly contains completed tasks")
    archived = {"run":superseded_run,"reason":superseded_error,"ledger_sha256":sha256(previous),
                "lock_sha256":sha256(OUT/"superseded_v1/PHASE07C_CONFIG_LOCK.json")}
    positions = {x["id"]:x for x in attempts}
    ledger,shap_tasks,perm_items,ablation_fits = [],defaultdict(list),[],[]
    for task in tasks:
        path,doc = read_checkpoint(engine,run["id"],task["kind"],task["trial"],task["fold"],task["batch"])
        use = positions[task["current_attempt"]]
        ledger.append(doc | {"directory":path.relative_to(ROOT).as_posix(),"manifest_sha256":sha256(path/"COMPLETE.json"),
                             "started":use["started"],"ended":use["ended"],"heartbeat":use["heartbeat"],
                             "files":read_json(path/"COMPLETE.json")["files"]})
        if task["kind"]=="shap":
            shap_tasks[doc["family"],doc["fold"]].append((path,doc))
        elif task["kind"]=="permutation":
            perm_items.append(path)
        elif task["kind"]=="ablation":
            ablation_fits.append(doc)
        elif task["kind"]=="association":
            inference = doc
            for name in ASSOCIATION:
                shutil.copyfile(path/name,(OUT if name in ASSOCIATION[:3] else tables)/name)
        elif task["kind"]=="aggregate":
            aggregate_path,aggregate = path,doc
            for name in ABLATION:
                shutil.copyfile(path/name,(tables if name==ABLATION[2] else OUT)/name)
    indices,raw,base,importance,stability,agreement,spread = explain_tables(data,locked,shap_tasks,tables)
    structures = direction_tables(data,locked,indices,raw,tables)
    perm = permutation_tables(perm_items,tables)
    matrix = evidence_matrix(data.features,locked,importance,stability,structures["SHAP_DIRECTION"],perm)
    cases,private = pick_cases(data,locked,indices,raw,base)
    private_path = PRIVATE/"INDIVIDUAL_CASE_IDENTITIES.parquet"
    old = pd.read_parquet(private_path) if private_path.exists() else None
    private_df = pd.DataFrame(private)
    if old is None:
        private_df.to_parquet(private_path,index=False)
    else:
        pd.testing.assert_frame_equal(private_df,old)
    write_json(OUT/"INDIVIDUAL_EXPLANATIONS.json",{"cases":cases})
    checks = {"batches":[row for row in ledger if row["kind"]=="shap"],"sample_rows":len(data.sample),
              "sample_patients":int(data.sample[GROUP].nunique()),"sample_events":int(data.sample.label.sum()),
              "definitions":locked["explanation"]["explainers"]}
    write_json(OUT/"SHAP_ADDITIVITY_VALIDATION.json",checks)
    write_json(OUT/"MODEL_ARTIFACT_MANIFEST.json",{"run":run["id"],"tasks":ledger,"historical_reused":prior["reference"],
              "superseded":archived,"attempts":[{k:a[k] for k in ("id","task","state","reason","started","ended","heartbeat")} for a in attempts],
              "private_ablation_predictions":(aggregate_path/"ABLATION_OUTER_OOF.parquet").relative_to(ROOT).as_posix(),
              "private_ablation_sha256":aggregate["oof_sha256"],"private_cases_sha256":sha256(private_path),
              "plan_sha256":sha256(LOCK),"software":locked["software"]})
    runtime = {"tasks":len(tasks),"attempts":len(attempts),"new_ablation_fits":len(ablation_fits),
        "elapsed_seconds":(datetime.fromisoformat(attempts[-1]["ended"])-datetime.fromisoformat(attempts[0]["started"])).total_seconds(),
        "task_seconds":sum(d["elapsed_seconds"] for d in ledger),"peak_rss_mib":max(d["peak_rss_bytes"] for d in ledger)/2**20,
        "kinds":{k:sum(d["elapsed_seconds"] for d in ledger if d["kind"]==k)
                 for k in ("association","shap","permutation","ablation","aggregate")},
        "resumed":len(attempts)-len(tasks),"cpu_seconds":sum(d["cpu_seconds"] for d in ledger)}
    write_json(OUT/"RUNTIME_SUMMARY.json",runtime)
    return {"locked":locked,"data":data,"indices":indices,"raw":raw,"importance":importance,"stability":stability,
            "agreement":agreement,"spread":spread,"perm":perm,"structures":structures,"integrated":matrix,
            "cases":cases,"checks":checks,"inference":inference,"aggregate":aggregate,"runtime":runtime}
