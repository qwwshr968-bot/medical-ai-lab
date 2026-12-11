"""Verify model, transform and prediction publications and write aggregate evidence."""
from collections import Counter
from datetime import datetime
from itertools import combinations
from pathlib import Path
import shutil
import sqlite3

import numpy as np
import pandas as pd

from .cohort import BINARY
from .core import ROOT,write_json
from .partition import read_json
from .phase04_publish import git
from .phase04_run import write_csv
from .phase07b_data import BASE,LOCK,MANIFEST,NESTED,OUT,PHASE05,checked_lock,historical_files,train_frame
from .phase07b_run import completed,status,verify_plan
from .publication import fingerprints
from .uci_source import sha256

LABS = ("A1Cresult","max_glu_serum")
METRICS = ("ap","auroc","brier","log_loss")


def verify_history():
    expected = read_json(OUT/"HISTORICAL_FINGERPRINTS.json")
    if historical_files()!=expected:
        raise ValueError("Frozen historical Phase 4–6 files changed")
    snapshot = read_json(BASE/"prior-after.json")
    old = Path(snapshot["repository"])
    if (git("rev-parse","HEAD",directory=old)!=snapshot["head"]
            or git("status","--porcelain",directory=old).splitlines()!=snapshot["status"]):
        raise ValueError("The separate imaging repository changed")
    if git("ls-files","--","data","outputs") or git("remote"):
        raise ValueError("Private material staged or a remote is configured")
    return {"phase04_phase06_files_unchanged":True,"prior_imaging_unchanged":True,
            "private_artifacts_untracked":True,"historical_files":sum(
                len(value) if isinstance(value,dict) else 1 for value in expected.values())}


def archive_status():
    root = NESTED.with_name("phase07b_nested_v1")
    database = root/"engine.sqlite3"
    with sqlite3.connect(database.as_uri()+"?mode=ro",uri=True) as db:
        run, = db.execute("SELECT id FROM runs").fetchone()
        states = dict(db.execute("SELECT state,COUNT(*) FROM tasks GROUP BY state"))
        errors = [word for word, in db.execute("SELECT reason FROM attempts WHERE state='Failed'")]
    if states.get("Completed",0) or states.get("Failed",0)!=1 or len(errors)!=1:
        raise ValueError("Initial no-fit archive differs")
    return {"run":run,"fit_calls":0,"failed_before_fit":1,"states":states,"errors":errors,
            "database":database.relative_to(ROOT).as_posix(),"database_sha256":sha256(database),
            "lock_sha256":sha256(OUT/"superseded_v1/PHASE07B_CONFIG_LOCK.json")}


def collect(run,tasks,attempts):
    records = {}
    ledger = []
    precached = {}
    positions = {a["id"]:a for a in attempts}
    export = None
    for task in tasks:
        path = completed(run,task["trial"],task["batch"],task["fold"])
        attempt = positions[task["current_attempt"]]
        doc = read_json(path/"COMPLETE.json")
        result = read_json(path/"result.json")
        records[task["id"]] = result
        entry = {"task":task["id"],"run":run,"attempt":attempt["id"],"kind":task["kind"],
                 "state":task["state"],"trial":task["trial"],"outer":task["batch"],"inner":task["fold"],
                 "start":attempt["started"],"end":attempt["ended"],"heartbeat":attempt["heartbeat"],
                 "directory":path.relative_to(ROOT).as_posix(),"checkpoint_sha256":attempt["manifest_sha256"],
                 "files":doc["files"]}
        if task["kind"] in ("inner_fit","outer_fit"):
            pre = result["preprocessor"]
            if pre["path"] not in precached:
                directory = ROOT/pre["path"]
                files = fingerprints(directory)
                publication = files.pop("COMPLETE.json")
                if files!=pre["files"] or pre["fit_sha256"]!=read_json(directory/"COMPLETE.json")["fit_sha256"]:
                    raise ValueError("Fold preprocessor integrity check failed")
                precached[pre["path"]] = pre | {"manifest_sha256":publication}
            if (result["model_sha256"]!=doc["files"][result["model_file"]]
                    or pre!= {k:v for k,v in precached[pre["path"]].items() if k!="manifest_sha256"}):
                raise ValueError("Model and preprocessor binding differs")
            entry |= {k:result[k] for k in ("model_id","arm","candidate","feature_set","weight","parameters",
                                           "device","model_file","model_sha256","reload_max_abs_difference",
                                           "split_sha256","inner_manifest_sha256","outer_manifest_sha256")}
            entry["preprocessor"] = pre["path"]
            entry["preprocessor_sha256"] = pre["preprocessor_sha256"]
        if task["kind"]=="export":
            export = path
        ledger.append(entry)
    if not export:
        raise ValueError("No complete aggregate task")
    archive = archive_status()
    report = {"run":run,"lock_sha256":sha256(LOCK),"superseded_before_fit":archive,
              "task_count":len(ledger),"tasks":ledger,"fold_preprocessors":precached,
              "oof_artifact":(export/"OUTER_OOF_PREDICTIONS.parquet").relative_to(ROOT).as_posix(),
              "oof_sha256":sha256(export/"OUTER_OOF_PREDICTIONS.parquet"),
              "bootstrap_draw_artifact":(export/"PAIRED_BOOTSTRAP_DRAWS.npz").relative_to(ROOT).as_posix(),
              "bootstrap_draw_sha256":sha256(export/"PAIRED_BOOTSTRAP_DRAWS.npz"),
              "worker_logs":{p.relative_to(ROOT).as_posix():sha256(p) for p in sorted(NESTED.glob(f"{run}-*.log"))},
              "validation_decoded":False,"test_decoded":False}
    return records,report,export


def missingness():
    frame,_ = train_frame()
    util = pd.cut(pd.to_numeric(frame.number_inpatient,errors="coerce"),[-1,0,1,2,10000],
                  labels=["0","1","2","3+"])
    values = []
    comparison = []
    keys = pd.read_csv(OUT/"ORIGINAL_173_FEATURES.csv")
    coefficient = pd.read_csv(BASE/"LR_COEFFICIENTS.csv")
    rf = pd.read_csv(PHASE05/"RF_INTERNAL_IMPORTANCE.csv")
    xgb = pd.read_csv(PHASE05/"XGB_INTERNAL_IMPORTANCE.csv")
    for lab in LABS:
        source = frame[lab]
        state = source.map(lambda raw:"Unmeasured" if raw=="None" else (
            "Normal" if raw=="Norm" else ("Abnormal" if str(raw).startswith(">") else "Unresolved")))
        specimen = frame.assign(measurement=state,prior_inpatient=util)
        table = specimen.groupby("measurement",observed=True)[BINARY].agg(n="size",events="sum").reset_index()
        table["share"] = table.n/len(frame)
        table["rate"] = table.events/table.n
        values.extend(table.assign(lab=lab).to_dict("records"))
        for field in ("age","prior_inpatient","gender","diabetesMed"):
            grouped = specimen.groupby([field,"measurement"],observed=True)[BINARY].agg(
                n="size",events="sum").reset_index().rename(columns={field:"level"})
            grouped["share_in_stratum"] = grouped.n/grouped.groupby("level",observed=True).n.transform("sum")
            comparison.extend(grouped.assign(variable=field,lab=lab).to_dict("records"))
    columns = []
    for lab in LABS:
        name = f"categorical__{lab}_None"
        if not keys.encoded_feature.eq(name).any():
            raise ValueError("Required historical None coding is missing")
        columns.append({"lab":lab,"none_encoded_name":name,
                        "historical_LR_coefficient":float(coefficient.loc[coefficient.encoded_feature.eq(name),"coefficient"].iloc[0]),
                        "historical_RF_MDI":float(rf.loc[rf.encoded_feature.eq(name),"importance"].iloc[0]),
                        "historical_XGB_gain":float(xgb.loc[xgb.encoded_feature.eq(name),"importance"].iloc[0])})
    return {"counts":values,"strata":comparison,"encoding_and_model_evidence":columns,
            "duplicate_indicator_added":False,"independent_missingness_sensitivity_fitted":False,
            "clinical_site_or_missingness_mechanism_identifiable":False}


def runtime(tasks,attempts,records):
    fits = [r for r in records.values() if r["kind"] in ("inner_fit","outer_fit")]
    rr = []
    for arm in dict.fromkeys(r["arm"] for r in fits):
        for kind in ("inner_fit","outer_fit"):
            group = [r for r in fits if r["arm"]==arm and r["kind"]==kind]
            if group:
                rr.append({"arm":arm,"kind":kind,"fits":len(group),"fit_seconds":sum(r["fit_seconds"] for r in group),
                           "median_fit_seconds":float(pd.Series([r["fit_seconds"] for r in group]).median()),
                           "total_cpu_seconds":sum(r["cpu_seconds"] for r in group),
                           "peak_rss_bytes":max(r["peak_rss_bytes"] for r in group),
                           "max_model_bytes":max(r["model_bytes"] for r in group),
                           "peak_vram_mib":max((r["peak_device_memory"]["used_mib"] for r in group
                                               if r["peak_device_memory"]),default=None),
                           "device":group[0]["device"]})
    wall = (datetime.fromisoformat(attempts[-1]["ended"])-datetime.fromisoformat(attempts[0]["started"])).total_seconds()
    attempts_state = dict(Counter(row["state"] for row in attempts))
    all_cpu = sum(row["cpu_seconds"] for row in records.values())
    return {"by_arm":rr,"fit_seconds":sum(r["fit_seconds"] for r in fits),"wall_seconds":wall,
            "cpu_seconds":all_cpu,"tasks":len(tasks),"attempts":len(attempts),"attempt_states":attempts_state,
            "fits":len(fits),"peak_rss_bytes":max(r["peak_rss_bytes"] for r in records.values()),
            "resumed_tasks":sum(n>1 for n in Counter(a["task"] for a in attempts).values()),
            "recovered_complete":[row["id"] for row in tasks if row["reason"]=="Recovered complete publication"]}


def publish():
    lock = checked_lock()
    row,tasks,attempts = status()
    if not row or len(tasks)!=366 or not all(task["state"]=="Completed" for task in tasks):
        raise ValueError("The formal nested run is not complete")
    verify_plan(row["id"])
    records,manifest,export = collect(row["id"],tasks,attempts)
    governance = verify_history()
    study = read_json(export/"NESTED_RESULTS.json")
    if (study["inner_fits"],study["outer_fits"],study["bootstrap_replicates"])!=(300,40,2000):
        raise ValueError("Invalid final fits or paired bootstrap scope")
    for file in export.iterdir():
        if file.suffix in (".csv",".json") and file.name not in ("COMPLETE.json","result.json"):
            shutil.copyfile(file,OUT/file.name)
    tables = OUT/"tables"
    tables.mkdir(exist_ok=True)
    rr = runtime(tasks,attempts,records)
    miss = missingness()
    write_csv(tables/"FITTING_RESOURCES.csv",rr["by_arm"])
    write_csv(tables/"LAB_MEASUREMENT_COUNTS.csv",miss["counts"])
    write_csv(tables/"LAB_MEASUREMENT_STRATA.csv",miss["strata"])
    write_csv(tables/"HISTORICAL_LAB_ENCODING_USAGE.csv",miss["encoding_and_model_evidence"])
    write_csv(tables/"OUTER_POOLED_METRICS.csv",list(study["pooled"].values()))
    write_csv(tables/"OUTER_THRESHOLDS.csv",[{"arm":arm,**threshold} for arm,result in study["pooled"].items()
                                           for threshold in result["thresholds"]])
    threshold_folds = pd.DataFrame([{"arm":r["arm"],"outer":r["outer"],**t}
                                    for r in study["folds"] for t in r["thresholds"]])
    fold_threshold_summary = threshold_folds.groupby(["arm","threshold"],sort=True)[
        ["sensitivity","specificity","precision","f1"]].agg(["mean","std","count"])
    fold_threshold_summary.columns = ["_".join(column) for column in fold_threshold_summary.columns]
    fold_threshold_summary.reset_index().to_csv(tables/"OUTER_THRESHOLD_MEAN_SD.csv",index=False)
    with np.load(export/"PAIRED_BOOTSTRAP_DRAWS.npz",allow_pickle=False) as payload:
        all_arms, draws = payload["arms"].tolist(),payload["draws"]
    differences=[]
    for i,j in combinations(range(len(all_arms)),2):
        a,b = all_arms[i],all_arms[j]
        for dimension,metric in enumerate(("ap","auroc")):
            observed = draws[:,i,dimension]-draws[:,j,dimension]
            valid = observed[np.isfinite(observed)]
            lo,hi = np.quantile(valid,[.025,.975])
            differences.append({"arm":a,"reference":b,"metric":metric,"lower_95":float(lo),"upper_95":float(hi),
                                "value":study["pooled"][a]["pooled"][metric]-study["pooled"][b]["pooled"][metric],
                                "valid_replicates":len(valid),"scope":"exploratory all-pairs"})
    write_csv(tables/"EXPLORATORY_ALL_PAIRED_CONTRASTS.csv",differences)
    write_csv(tables/"OUTER_SELECTED_CANDIDATES.csv",study["choices"])
    write_csv(tables/"WEIGHT_INNER_THRESHOLDS.csv",[
        {"arm":r["arm"],"outer":r["outer"],"inner":r["inner"],"weight":r["weight"],
         "ap":r["metrics"]["ap"],"brier":r["metrics"]["brier"],"mean_risk":r["metrics"]["mean_risk"],**point}
        for r in records.values() if r["kind"]=="inner_fit" and r["arm"].startswith("B_")
        for point in r["thresholds"]])
    write_json(OUT/"MODEL_ARTIFACT_MANIFEST.json",manifest)
    write_json(OUT/"RUNTIME_SUMMARY.json",rr)
    write_json(OUT/"MISSINGNESS_ANALYSIS.json",miss)
    write_json(OUT/"OUTER_OOF_PREDICTIONS.LOCATION.json",
               {"local_parquet":manifest["oof_artifact"],"sha256":manifest["oof_sha256"],
                "total_rows":8*63303,"oof_rows_per_arm":63303})
    return {"lock":lock,"run":row,"manifest":manifest,"study":study,"runtime":rr,"missingness":miss,
            "governance":governance,"design":read_json(MANIFEST)}
