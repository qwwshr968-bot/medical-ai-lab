"""Verify private ensemble artifacts and publish only development aggregates."""
from collections import Counter
from datetime import datetime
from pathlib import Path
import shutil
import sqlite3

import pandas as pd

from .clinical_features import SCHEMA_FILE
from .core import OUTPUTS, ROOT, write_json
from .partition import read_json
from .phase04_run import write_csv
from .phase04_publish import git
from .phase05_data import BASE, LOCK, MODELS, OUT, checked_lock
from .phase05_figures import draw_all
from .phase05_run import completed, status, verified_plan
from .publication import fingerprints, stage_directory
from .resumable import ENSEMBLE
from .uci_source import sha256


def collect(lock, run, tasks, attempts):
    by_id = {row["id"]:row for row in attempts}
    paths, data, artifacts = {}, {}, []
    for task in tasks:
        trial,fold = task["trial"],task["fold"]
        path = completed(run["id"],trial,fold)
        latest = by_id[task["current_attempt"]]
        info = read_json(path/"COMPLETE.json")
        relative = path.relative_to(ROOT).as_posix()
        paths[trial,fold] = path
        data[trial,fold] = read_json(path/"result.json")
        artifacts.append({"trial":trial,"fold":fold,"kind":task["kind"],"task":task["id"],"run":run["id"],
                          "attempt":latest["id"],"started":latest["started"],"ended":latest["ended"],
                          "heartbeat":latest["heartbeat"],"directory":relative,
                          "checkpoint_sha256":latest["manifest_sha256"],"files":info["files"]})
    finals = []
    for family in MODELS:
        file = paths[f"{family}_final",0]
        result = data[f"{family}_final",0]
        prep = (ROOT/"data/processed/baseline_001/preprocessing_v1"/result["preprocessor_path"])
        if sha256(prep) != result["preprocessor_sha256"]:
            raise ValueError("Final transform identity differs from the recorded fit")
        finals.append({key:result[key] for key in ("model_id","parameters","device","model_bytes","model_sha256",
                      "config_sha256","split_sha256","cv_manifest_sha256","feature_schema_sha256",
                      "preprocessor_sha256","input","reload_max_abs_difference","reload_absolute_tolerance",
                      "selection_sha256","fit_counts")} | {"model_path":(file/result["model_file"]).relative_to(ROOT).as_posix(),
                      "preprocessor_path":prep.relative_to(ROOT).as_posix(),"software":lock["identity"]["software"]})
    logs = {p.relative_to(ROOT).as_posix():sha256(p) for p in sorted(ENSEMBLE.glob(f"{run['id']}-*.log"))}
    archive = read_json(OUT / "superseded_v1" / "INITIAL_EXECUTION_AUDIT.json")
    old = ROOT/archive["directory"]
    archive["files"] = {p.relative_to(ROOT).as_posix():sha256(p) for p in old.glob("*") if p.is_file()
                        and (p.suffix==".log" or p.name=="engine.sqlite3")}
    archive["lock_sha256"] = sha256(OUT/"superseded_v1"/"PHASE05_CONFIG_LOCK.json")
    csr_archive = read_json(OUT/"superseded_v1_1"/"EXECUTION_AUDIT.json")
    csr_root = ROOT/csr_archive["directory"]
    db_path = csr_root/"engine.sqlite3"
    with sqlite3.connect(db_path.as_uri()+"?mode=ro", uri=True) as db:
        control, = db.execute("SELECT control FROM runs WHERE id=?", (csr_archive["run"],)).fetchone()
        old_states = dict(db.execute("SELECT state,COUNT(*) FROM tasks WHERE run=? AND kind='fit' GROUP BY state",
                                     (csr_archive["run"],)))
        old_attempts = db.execute("SELECT artifact,manifest_sha256 FROM attempts WHERE state='Completed'").fetchall()
    if control != "paused" or old_states.get("Running"):
        raise ValueError("Superseded sparse execution did not stop at a task boundary")
    for relative, manifest_hash in old_attempts:
        path = csr_root/relative
        manifest = read_json(path/"COMPLETE.json")
        files = fingerprints(path)
        if files.pop("COMPLETE.json") != manifest_hash or files != manifest["files"]:
            raise ValueError("Superseded sparse execution checkpoint failed verification")
    csr_archive |= {"fit_states":old_states,"completed_fits":len(old_attempts),
                    "lock_sha256":sha256(OUT/"superseded_v1_1"/"PHASE05_CONFIG_LOCK.json"),
                    "files":{p.relative_to(ROOT).as_posix():sha256(p) for p in csr_root.glob("*")
                             if p.is_file() and (p.suffix==".log" or p.name=="engine.sqlite3")}}
    out = {"project":run["project"],"experiment":run["experiment"],"run":run["id"],"final_models":finals,
           "checkpoint_tasks":artifacts,"log_files":logs,"config_lock_sha256":sha256(LOCK),
           "schema_file_sha256":sha256(SCHEMA_FILE),
           "superseded_execution":archive,"superseded_csr_execution":csr_archive,"test_scored":False,"test_transformed":False}
    return paths,data,out


def runtime_report(tasks, attempts, data, artifacts):
    fits = [row for row in data.values() if row["kind"]=="fit"]
    fit_by_family = {}
    for family, name in MODELS.items():
        subset = [f for f in fits if f["family"]==family]
        max_gpu = [f["peak_gpu_device_memory"]["used_mib"] for f in subset if f["peak_gpu_device_memory"]]
        total = sum(f["fit_seconds"] for f in subset)
        fit_by_family[family] = {"model_id":name,"fits":len(subset),"cv_fit_seconds":sum(f["fit_seconds"] for f in subset if f["fold"]),
            "total_fit_seconds":total,"mean_fit_seconds":total/len(subset),"max_fit_seconds":max(f["fit_seconds"] for f in subset),
            "first_fold":next(f for f in subset if f["fold"]==1),
            "peak_sampled_rss_bytes":max(f["peak_rss_bytes"] for f in subset),
            "peak_device_memory_mib":max(max_gpu, default=None), "device":subset[0]["device"],
            "max_reload_difference":max(f["reload_max_abs_difference"] for f in subset)}
    states = Counter(a["state"] for a in attempts)
    start = datetime.fromisoformat(attempts[0]["started"])
    end = datetime.fromisoformat(attempts[-1]["ended"])
    csr_fits = artifacts["superseded_csr_execution"]["completed_fits"]
    first_failed = artifacts["superseded_execution"]["discarded_fit_attempts"]
    return {"fit_count":len(fits),"superseded_csr_completed_fits":csr_fits,"initial_failed_fit_calls":first_failed,
            "fit_calls_including_superseded":len(fits)+csr_fits+first_failed,
            "fit_seconds":sum(f["fit_seconds"] for f in fits),"cpu_seconds":sum(f["cpu_seconds"] for f in data.values()),
            "wall_seconds":(end-start).total_seconds(),"tasks":len(tasks),"attempts":len(attempts),
            "interrupted":states["Interrupted"],"failed":states["Failed"],
            "resumed":sum(count>1 for count in Counter(a["task"] for a in attempts).values()),
            "attempt_states":dict(states),"by_model":fit_by_family,"gpu_memory_scope":"device-wide sampled by nvidia-smi",
            "rss_scope":"worker, per task, sampled once per second and at end"}


def verify_history(lock):
    expected = read_json(OUT/"HISTORICAL_PHASE04_FINGERPRINTS.json")
    if fingerprints(BASE) != expected:
        raise ValueError("Phase 4 historical products changed")
    path = OUTPUTS/"PHASE04_REPORT.md"
    if sha256(path) != lock["identity"]["previous"]["files"][path.name]:
        raise ValueError("Historical Phase 4 report changed")
    snapshot = read_json(BASE/"prior-after.json")
    imaging = Path(snapshot["repository"])
    if (git("rev-parse","HEAD",directory=imaging) != snapshot["head"]
            or git("status","--porcelain",directory=imaging).splitlines() != snapshot["status"]):
        raise ValueError("Previous imaging Git state changed")
    if git("ls-files","--","data","outputs") or git("remote"):
        raise ValueError("Private files or remote found in research repository")
    return {"phase04_files_preserved":len(expected)+1,"imaging_repository_unchanged":True,
            "no_private_artifacts_tracked":True}


def derived_tables(paths, data, comparison, out):
    tables = OUT/"tables"
    tables.mkdir(exist_ok=True)
    evaluation = read_json(paths["validation",None]/"result.json")
    for key,x,y in (("roc","fpr","tpr"),("pr","recall","precision")):
        write_csv(tables/f"VALIDATION_{key.upper()}.csv",
                  [{"model_id":m["model_id"],x:a,y:b} for m in evaluation["models"]
                   for a,b in zip(m["validation"][key][x],m["validation"][key][y],strict=True)])
    write_csv(tables/"VALIDATION_RELIABILITY.csv",
              [{"model_id":m["model_id"],**b} for m in evaluation["models"] for b in m["validation"]["reliability"]])
    write_csv(tables/"VALIDATION_RISK_HISTOGRAM.csv",
              [{"model_id":m["model_id"],"lower":l,"upper":u,"count":n} for m in evaluation["models"]
               for h in [m["validation"]["risk_histogram"]]
               for l,u,n in zip(h["edges"][:-1],h["edges"][1:],h["counts"],strict=True)])
    prior_rows = read_json(BASE/"FOLD_AGGREGATES.json")["folds"]
    prior_selected = read_json(BASE/"LR_MODEL_SELECTION.json")["selected_c"]
    rows = [r for r in prior_rows if r["c"] in (None,prior_selected)]
    searches, selection = {}, {}
    for family in MODELS:
        bundle = read_json(paths[f"{family}_selection",None]/"aggregates.json")
        selected = bundle["selected"]
        selection[family] = selected
        rows += [r for r in bundle["folds"] if r["trial"] == selected["trial"]]
        searches[family] = pd.DataFrame(bundle["search"]).assign(selected=lambda d:d.trial.eq(selected["trial"]))
    folds = pd.DataFrame([{"model_id":r["model_id"],"fold":r["fold"],"trial":r["trial"],
                           "ap":r["metrics"]["ap"],"auroc":r["metrics"]["auroc"]} for r in rows])
    folds.to_csv(tables/"SELECTED_FOLD_DISCRIMINATION.csv",index=False)
    write_csv(tables/"FIT_RESOURCE_AUDIT.csv",[r for r in data.values() if r["kind"]=="fit"])
    base_time = read_json(BASE/"TRAINING_RUNTIME_SUMMARY.json")["fit_durations_by_model"]
    tree_time = {name:sum(r["fit_seconds"] for r in data.values() if r["kind"]=="fit" and r["model_id"]==name
                         and r["fold"]) for name in MODELS.values()}
    duration = {k:v["cv_fit_seconds"] for k,v in base_time.items()} | tree_time
    comparison["total_cv_fit_seconds"] = comparison.model_id.map(duration)
    comparison.to_csv(OUT/"FOUR_MODEL_COMPARISON.csv",index=False)
    comparison.to_csv(tables/"COMPUTE_AND_PERFORMANCE.csv", index=False)
    figure_path = OUT/"figures"
    receipt_path = OUT/"FIGURES_RECEIPT.json"
    if not receipt_path.is_file():
        with stage_directory(figure_path) as stage:
            draw_all(stage,comparison,folds,searches,evaluation)
        write_json(receipt_path,{"state":"Completed","run":out["run"],"files":fingerprints(figure_path)})
    receipt = read_json(receipt_path)
    if receipt["files"] != fingerprints(figure_path) or len(receipt["files"]) != 30 or receipt["run"] != out["run"]:
        raise ValueError("Publication figure manifest mismatch")
    return evaluation,searches,selection


def publish():
    lock = checked_lock()
    run,tasks,attempts = status()
    if not run or len(tasks)!=246 or not all(t["state"]=="Completed" for t in tasks):
        raise ValueError("Ensemble plan still has unfinished work")
    verified_plan(run["id"], lock["config"])
    paths,data,artifacts = collect(lock,run,tasks,attempts)
    governance = verify_history(lock)
    runtime = runtime_report(tasks,attempts,data,artifacts)
    for p in paths["aggregates",None].iterdir():
        if p.name not in {"COMPLETE.json","result.json"}:
            shutil.copyfile(p,OUT/p.name)
    write_json(OUT/"MODEL_ARTIFACT_MANIFEST.json",artifacts)
    write_json(OUT/"TRAINING_RUNTIME_SUMMARY.json",runtime)
    comparison = pd.read_csv(OUT/"FOUR_MODEL_COMPARISON.csv")
    evaluation,search,selection = derived_tables(paths,data,comparison,artifacts)
    return {"lock":lock,"run":run,"artifacts":artifacts,"comparison":comparison,"evaluation":evaluation,
            "search":search,"selection":selection,"runtime":runtime,"governance":governance}
