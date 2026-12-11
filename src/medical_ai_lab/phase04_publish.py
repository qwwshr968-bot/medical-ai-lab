"""Publish de-identified Phase 4 aggregates and verify private checkpoint bindings."""
from collections import Counter
from datetime import datetime
from pathlib import Path
import shutil
import subprocess

import joblib
import numpy as np
import pandas as pd

from .core import ROOT, write_json
from .partition import read_json
from .phase04_data import DUMMY, LR, LOCK, OUTPUT, check_lock
from .phase04_figures import draw_all
from .phase04_run import completed, registered, write_csv
from .publication import fingerprints, stage_directory
from .resumable import FORMAL, inventory
from .uci_source import sha256

def git(*args, directory=ROOT):
    return subprocess.check_output(["git", *args], cwd=directory, encoding="utf-8").rstrip()


def elapsed(first, last):
    return (datetime.fromisoformat(last) - datetime.fromisoformat(first)).total_seconds()


def private_manifest(run, tasks, attempts, lock):
    latest = {attempt["id"]: attempt for attempt in attempts}
    entries = []
    for task in tasks:
        attempt = latest[task["current_attempt"]]
        path = completed(run["id"], task["trial"], task["fold"])
        payload = read_json(path / "COMPLETE.json")
        local_path = path.relative_to(ROOT).as_posix()
        if (attempt["state"] != "Completed" or payload["files"] != {
                name: value for name, value in fingerprints(path).items() if name != "COMPLETE.json"}):
            raise ValueError("Formal task and artifact inventory differ")
        entries.append({"run": run["id"], "task": task["id"], "trial": task["trial"], "fold": task["fold"],
                        "kind": task["kind"], "attempt": attempt["id"], "started_utc": attempt["started"],
                        "finished_utc": attempt["ended"], "directory": local_path,
                        "checkpoint_sha256": attempt["manifest_sha256"], "files": payload["files"]})
    finals = []
    for task in [task for task in entries if task["kind"] == "fit" and task["fold"] == 0]:
        path = ROOT / task["directory"]
        result = read_json(path / "result.json")
        finals.append({"model_id": result["model_id"], "model_path": f"{task['directory']}/model.joblib",
                       "model_sha256": result["model_sha256"], "preprocessor_path": (
                           "data/processed/baseline_001/preprocessing_v1/" + result["preprocessor_path"]
                           if result["preprocessor_path"] else None),
                       "preprocessor_sha256": result["preprocessor_sha256"],
                       "selected_configuration_sha256": result["selection_sha256"],
                       "effective_config_sha256": result["config_sha256"], "split_sha256": result["split_sha256"],
                       "cohort_sha256": result["cohort_sha256"], "feature_rules_sha256": lock["identity"][
                           "feature_rules_sha256"], "parameters": result["model_parameters"],
                       "max_reload_prediction_difference": result["reload_max_abs_difference"],
                       "final_train_reference_rows": result["fit_counts"]["records"],
                       "feature_schema": "configs/FEATURE_SCHEMA.yaml" if result["preprocessor_path"] else None,
                       "software": lock["identity"]["software"],
                       "fit_checkpoint_sha256": task["checkpoint_sha256"]})
    logs = {path.relative_to(ROOT).as_posix(): sha256(path) for path in sorted(FORMAL.glob(f"{run['id']}-*.log"))}
    return {"project": run["project"], "experiment": run["experiment"], "run": run["id"],
            "source_git": lock["source_git"], "config_lock_sha256": sha256(LOCK), "final_models": finals,
            "worker_logs": logs, "tasks": entries, "storage_scope": "Private local checkpoints and prediction files",
            "test_transformed": False, "test_scored": False}


def runtime(run, tasks, attempts, fits, lock):
    fitted = {}
    for model in (DUMMY, LR):
        values = [r for r in fits if r["model_id"] == model]
        total = sum(r["fit_seconds"] for r in values)
        fitted[model] = {"fits": len(values), "total_fit_seconds": total, "mean_fit_seconds": total/len(values),
                         "cv_fit_seconds": sum(r["fit_seconds"] for r in values if r["fold"]),
                         "final_fit_seconds": next(r["fit_seconds"] for r in values if not r["fold"]),
                         "all_converged": all(r["converged"] for r in values),
                         "warnings": [w for r in values for w in r["warnings"]]}
    by_state = Counter(attempt["state"] for attempt in attempts)
    all_task_data = [read_json(completed(run["id"], task["trial"], task["fold"]) / "result.json")
                     for task in tasks]
    measured_cpu = sum(task["process_cpu_seconds"] for task in all_task_data)
    measured_total = sum(task["elapsed_seconds"] for task in all_task_data)
    return {"run": run["id"], "fits": len(fits), "total_fit_seconds": sum(r["fit_seconds"] for r in fits),
            "fit_durations_by_model": fitted, "tasks": len(tasks), "attempts": len(attempts),
            "attempt_states": dict(by_state), "interrupted_tasks": by_state["Interrupted"],
            "recovered_completed_checkpoints": [task["trial"] for task in tasks if task["reason"] ==
                                                "Recovered complete publication"],
            "resumed_tasks": sum(1 for n in Counter(a["task"] for a in attempts).values() if n > 1),
            "worker_wall_seconds_rounded": elapsed(attempts[0]["started"], attempts[-1]["ended"]),
            "measured_task_seconds": measured_total, "measured_cpu_seconds": measured_cpu,
            "mean_cpu_percent_of_one_logical_core": 100*measured_cpu/measured_total,
            "peak_task_cpu_percent_of_one_logical_core": max(t["process_cpu_percent_single_core"]
                                                            for t in all_task_data),
            "peak_worker_sampled_rss_bytes": max(t["peak_rss_sampled_bytes"] for t in all_task_data),
            "rss_observation_interval_seconds": .1, "device": "CPU", "threads_limit": lock["config"]["threads"],
            "outer_workers": 1, "threadpools_observed": fits[0]["threadpools"],
            "test_transform": False, "test_scoring": False}


def attach_numerical_audit(folds, finals, manifest):
    """Check every stored coefficient and report exact nonzero counts without refitting."""
    checks = []
    by_attempt = {item["attempt"]: item for item in manifest["tasks"]}
    for result in folds + finals:
        item = by_attempt[result["attempt"]]
        estimator = joblib.load(ROOT / item["directory"] / "model.joblib")
        row = {"model_id": result["model_id"], "trial": result["trial"], "c": result["c"],
               "fold": result["fold"], "model_sha256": result["model_sha256"],
               "coefficient_nonzero_count": 0, "coefficients_finite": None, "intercept_finite": None}
        if result["model_id"] == LR:
            coef = estimator.coef_
            row |= {"coefficient_nonzero_count": int(np.count_nonzero(coef)),
                    "coefficients_finite": bool(np.isfinite(coef).all()),
                    "intercept_finite": bool(np.isfinite(estimator.intercept_).all())}
            if (coef.shape != (1, result["encoded_features"]) or not row["coefficients_finite"]
                    or not row["intercept_finite"] or np.linalg.norm(coef) != result["coefficient_l2_norm"]):
                raise ValueError("Saved numerical fit diagnostics do not agree")
        checks.append(row)
    table = pd.DataFrame(checks)
    table.to_csv(OUTPUT / "tables" / "FIT_NUMERICAL_DIAGNOSTICS.csv", index=False)
    cv = pd.read_csv(OUTPUT / "LR_FOLD_METRICS.csv")
    columns = ["trial", "fold", "coefficient_nonzero_count", "coefficients_finite", "intercept_finite"]
    cv.merge(table.loc[table.model_id.eq(LR) & table.fold.gt(0), columns], on=["trial", "fold"],
             validate="one_to_one").to_csv(OUTPUT / "LR_FOLD_METRICS.csv", index=False)
    return checks


def verify_governance():
    historical = read_json(OUTPUT / "historical-files.json")
    changed = [item["path"] for item in historical if (
        not (ROOT / item["path"]).is_file() or sha256(ROOT / item["path"]) != item["sha256"])]
    if changed:
        raise ValueError(f"Historical output fingerprint changed: {', '.join(changed)}")
    before = read_json(OUTPUT / "prior-before.json")
    imaging = Path(before["repository"])
    after = {"repository": str(imaging), "head": git("rev-parse", "HEAD", directory=imaging),
             "status": git("status", "--porcelain", directory=imaging).splitlines()}
    if before != after or git("ls-files", "--", "data", "outputs") or git("remote"):
        raise ValueError("Local Git or prior-repository scope mismatch")
    write_json(OUTPUT / "prior-after.json", after)
    return {"historical_files_verified": len(historical), "previous_imaging_project_unchanged": True,
            "private_output_untracked": True, "configured_git_remotes": []}


def prepare_outputs():
    lock = check_lock()
    run = registered()
    tasks, attempts = inventory(FORMAL, run["id"])
    if (len(tasks) != 45 or sum(task["kind"] == "fit" for task in tasks) != 42
            or not all(task["state"] == "Completed" for task in tasks)):
        raise ValueError("Phase 4 run is incomplete")
    export = completed(run["id"], "phase04_aggregates")
    for path in export.iterdir():
        if path.name not in {"COMPLETE.json", "result.json"}:
            shutil.copyfile(path, OUTPUT / path.name)
    folds = read_json(export / "FOLD_AGGREGATES.json")["folds"]
    validation = read_json(export / "VALIDATION_AGGREGATES.json")
    search = read_json(export / "SEARCH_AGGREGATES.json")
    selection = read_json(export / "LR_MODEL_SELECTION.json")
    fits = folds + validation["models"]
    if set(model["reload_max_abs_difference"] for model in fits) != {0}:
        raise ValueError("Estimator reload agreement failure")
    runtime_summary = runtime(run, tasks, attempts, fits, lock)
    manifest = private_manifest(run, tasks, attempts, lock)
    write_json(OUTPUT / "MODEL_ARTIFACT_MANIFEST.json", manifest)
    write_json(OUTPUT / "TRAINING_RUNTIME_SUMMARY.json", runtime_summary)
    governance = verify_governance()
    tables = OUTPUT / "tables"
    tables.mkdir(exist_ok=True)
    attach_numerical_audit(folds, validation["models"], manifest)
    write_csv(tables / "VALIDATION_RELIABILITY.csv", [{"model_id": row["model_id"], **item}
        for row in validation["models"] for item in row["validation"]["reliability"]])
    write_csv(tables / "VALIDATION_REFERENCE_THRESHOLD_0_5.csv",
              [{"model_id": row["model_id"], **row["validation"]["reference"]} for row in validation["models"]])
    write_csv(tables / "VALIDATION_ROC.csv", [{"model_id": row["model_id"], "false_positive_rate": x,
                                             "true_positive_rate": y} for row in validation["models"]
                                            for x, y in zip(row["validation"]["roc"]["fpr"],
                                                            row["validation"]["roc"]["tpr"], strict=True)])
    write_csv(tables / "VALIDATION_PR.csv", [{"model_id": row["model_id"], "recall": x, "precision": y}
                                           for row in validation["models"]
                                           for x, y in zip(row["validation"]["pr"]["recall"],
                                                           row["validation"]["pr"]["precision"], strict=True)])
    write_csv(tables / "VALIDATION_RISK_HISTOGRAM.csv", [{"model_id": row["model_id"], "lower": low,
        "upper": high, "n": n} for row in validation["models"] for h in [row["validation"]["risk_histogram"]]
        for low, high, n in zip(h["edges"][:-1], h["edges"][1:], h["counts"], strict=True)])
    write_csv(tables / "FIT_ATTEMPTS.csv", [{key: item[key] for key in (
        "model_id", "trial", "fold", "run", "task", "attempt", "fit_seconds", "prediction_seconds", "n_iter",
        "converged", "encoded_features", "coefficient_l2_norm", "peak_rss_sampled_bytes")} for item in fits])
    stamp = OUTPUT / "FIGURE_EXPORT_RECEIPT.json"
    if not stamp.exists():
        with stage_directory(OUTPUT / "figures") as stage:
            draw_all(stage, pd.DataFrame([row | {"metrics_ap": row["metrics"]["ap"]} for row in folds]),
                     pd.DataFrame(search["candidates"]), validation["models"],
                     pd.read_csv(OUTPUT / "LR_COEFFICIENTS.csv"), selection["selected_c"])
        write_json(stamp, {"task": "publication_figures", "state": "Completed", "run": run["id"],
                           "evaluation_checkpoint_sha256": next(t["checkpoint_sha256"] for t in manifest["tasks"]
                                                                if t["kind"] == "evaluate"),
                           "generator_sha256": sha256(ROOT / "src/medical_ai_lab/phase04_figures.py"),
                           "outputs": fingerprints(OUTPUT / "figures")})
    receipt = read_json(stamp)
    if len(receipt["outputs"]) != 26 or receipt["outputs"] != fingerprints(OUTPUT / "figures"):
        raise ValueError("Phase 4 figure integrity failure")
    return {"lock": lock, "run": run, "folds": folds, "validation": validation, "search": search,
            "selection": selection, "runtime": runtime_summary, "manifest": manifest,
            "governance": governance, "figure_receipt": receipt}
