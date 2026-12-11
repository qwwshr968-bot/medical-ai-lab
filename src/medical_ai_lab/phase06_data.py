"""Audited prediction inputs and immutable Phase 6 execution identity."""
import json
import subprocess

import numpy as np
import pandas as pd
import yaml

from .clinical_features import PREP, SCHEMA_FILE
from .cohort import BINARY, COHORT_PARENT
from .core import OUTPUTS, ROOT, canonical, digest, git_commit, write_json
from .experiments import now
from .partition import GROUP, ID, describe, read_cv, read_development, read_json
from .phase04_data import DUMMY, LR, EXPECTED_COUNTS
from .phase04_run import completed as baseline_checkpoint
from .phase05_data import BASE, OUT as PHASE05, RF, XGB, checked_lock as prior_lock
from .phase05_run import completed as ensemble_checkpoint, status
from .publication import fingerprints
from .uci_source import sha256

OUT = OUTPUTS / "phase06"
PRIVATE = COHORT_PARENT / "phase06_calibration"
CONFIG = ROOT / "configs/phase06_calibration.yaml"
PROTOCOL = ROOT / "docs/PHASE06_CALIBRATION_PROTOCOL.md"
DRAFT = ROOT / "configs/phase06_optimization_draft.yaml"
LOCK = OUT / "PHASE06_CONFIG_LOCK.json"
AUDIT = OUT / "PRIOR_INTEGRITY_AUDIT.json"
HISTORY = OUT / "HISTORICAL_FINGERPRINTS.json"
MODELS = (DUMMY, LR, RF, XGB)
KEYS = [ID, GROUP, "label"]
PREVIOUS = "c38cb4a0afd879b3590ef413300f359007b888be"


def design():
    cfg = yaml.safe_load(CONFIG.read_bytes())
    if (cfg["models"] != list(MODELS[1:]) or cfg["reference"] != DUMMY
            or cfg["methods"] != ["original", "sigmoid", "isotonic"]
            or cfg["train_source"] != "selected_non_nested_grouped_oof_only"
            or cfg["test"] != "sealed" or cfg["validation"] != "development_evaluation_only"
            or any(cfg[x] for x in ("optimization_execution", "base_classifier_fits", "threshold_optimization"))):
        raise PermissionError("Unsupported calibration configuration")
    draft = yaml.safe_load(DRAFT.read_bytes())
    if (draft["training_authorized"] or draft["frozen_schema_replacement_authorized"]
            or not draft["feature_variant_requires_new_schema"] or not draft["sealed_test"]):
        raise PermissionError("Proposed optimization must remain isolated from the frozen workflow")
    return cfg


def implementation():
    files = [CONFIG, PROTOCOL, DRAFT, SCHEMA_FILE, ROOT/"scripts/run_phase06.py"]
    files.extend(ROOT/"src/medical_ai_lab"/name for name in (
        "phase06_data.py", "phase06_metrics.py", "phase06_run.py", "phase04_metrics.py", "partition.py"))
    return {path.relative_to(ROOT).as_posix(): sha256(path) for path in files}


def repo_file(relative):
    path = (ROOT / relative).resolve()
    if not path.is_relative_to(ROOT.resolve()) or not path.is_file():
        raise ValueError("Evidence points outside the local research repository")
    return path


def check_source(item):
    path = repo_file(item["path"])
    if sha256(path) != item["sha256"]:
        raise ValueError(f"Prediction source hash differs: {path.name}")
    return path


def bound(path):
    return {"path":path.relative_to(ROOT).as_posix(), "sha256":sha256(path)}


def frame_check(pred, expected, *, folds=False):
    keys = [*KEYS, "fold"] if folds else KEYS
    if len(pred) != len(expected) or not pred[ID].is_unique:
        raise ValueError("Duplicate or missing prediction encounters")
    pd.testing.assert_frame_equal(pred[keys].reset_index(drop=True), expected[keys].reset_index(drop=True),
                                  check_dtype=False)
    p = pred.probability.to_numpy(dtype=float)
    if not np.isfinite(p).all() or not ((0 <= p) & (p <= 1)).all():
        raise ValueError("Prediction probabilities out of range")
    if folds and (set(pred.fold) != set(range(1,6)) or pred.groupby(GROUP).fold.nunique().max() != 1):
        raise ValueError("A patient crosses held-out folds")


def check_binding(pred, result, *, fold):
    expected = {"fold":fold,"model_id":result["model_id"],"model_sha256":result["model_sha256"]}
    if any(not pred[key].eq(value).all() for key, value in expected.items()):
        raise ValueError("Probability/model binding mismatch")
    pre = result["preprocessor_sha256"]
    matched = pred.preprocessor_sha256.isna() if pre is None else pred.preprocessor_sha256.eq(pre)
    if not matched.all():
        raise ValueError("Probability/preprocessor binding mismatch")


def train_identity():
    train = read_development("train", "describe")
    expected = read_cv().assign(label=train[BINARY].to_numpy())
    pd.testing.assert_frame_equal(expected[[ID,GROUP]], train[[ID,GROUP]], check_dtype=False)
    if tuple(describe(train)[k] for k in ("records","patients","positive")) != EXPECTED_COUNTS["train"]:
        raise ValueError("Frozen Train counts changed")
    return train, expected


def inspect_trials(run, selection_path, expected, files, lookup):
    trial_sources = {}
    for trial, name in files.items():
        path = selection_path / name
        frame = pd.read_parquet(path)
        frame_check(frame, expected, folds=True)
        for fold in range(1,6):
            cp = lookup(run, trial, fold)
            result = read_json(cp / "result.json")
            captured = pd.read_parquet(cp / "predictions.parquet")
            held = expected.loc[expected.fold.eq(fold)]
            produced = frame.loc[frame.fold.eq(fold)].reset_index(drop=True)
            frame_check(captured, held)
            pd.testing.assert_frame_equal(captured.reset_index(drop=True), produced, check_dtype=False,
                                          check_like=True)
            check_binding(produced, result, fold=fold)
            if not produced.trial_id.eq(trial).all():
                raise ValueError("OOF trial ID differs")
            if result["fold"] != fold:
                raise ValueError("Registered fold result mismatch")
        trial_sources[trial] = bound(path) | {"model_id":str(frame.model_id.iloc[0]), "rows":len(frame)}
    return trial_sources


def verify_history():
    if history_snapshot() != read_json(HISTORY):
        raise ValueError("Phase 4 or Phase 5 historical outputs changed")


def history_snapshot():
    return {path.name:fingerprints(path) for path in (BASE, PHASE05)} | {
        name:sha256(OUTPUTS/name) for name in ("PHASE04_REPORT.md","PHASE05_REPORT.md")}


def audit():
    OUT.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git","merge-base","--is-ancestor",PREVIOUS,"HEAD"],cwd=ROOT,check=True)
    prior = prior_lock()
    accepted = read_json(PHASE05 / "acceptance.json")
    report = OUTPUTS/"PHASE05_REPORT.md"
    manifest_file = PHASE05/"MODEL_ARTIFACT_MANIFEST.json"
    base_manifest = read_json(BASE/"MODEL_ARTIFACT_MANIFEST.json")
    manifest = read_json(manifest_file)
    if (accepted["git_commit"] != PREVIOUS or not accepted["complete"] or not accepted["test_sealed"]
            or accepted["test_decoded"] or accepted["test_scored"] or manifest["run"] != accepted["run"]
            or accepted["report_sha256"] != sha256(report)
            or accepted["artifact_manifest_sha256"] != sha256(manifest_file)):
        raise ValueError("Accepted ensemble evidence or Test seal differs")
    run,tasks,attempts = status()
    if run["id"] != manifest["run"] or len(tasks) != 246 or not all(t["state"]=="Completed" for t in tasks):
        raise ValueError("Phase 5 registered task ledger differs")
    archived = {t["attempt"]:t for t in manifest["checkpoint_tasks"]}
    if any(archived[t["current_attempt"]]["task"] != t["id"] for t in tasks):
        raise ValueError("Ledger and checkpoint manifest disagree")
    _, expected = train_identity()
    p4_id, p5_id = base_manifest["run"], manifest["run"]
    p4_select = baseline_checkpoint(p4_id,"selection")
    lr_choice = read_json(p4_select/"LR_MODEL_SELECTION.json")
    lr_trial = f"lr_c_{lr_choice['selected_c']:g}"
    p4_trials = {r["trial"]: f"oof_{r['trial']}.parquet" for r in
                 read_json(p4_select/"search.json")["candidates"]}
    sources = inspect_trials(p4_id,p4_select,expected,p4_trials,baseline_checkpoint)
    selected = {DUMMY:sources["dummy_prior"], LR:sources[lr_trial]}
    for family, mid in (("rf",RF),("xgb",XGB)):
        path = ensemble_checkpoint(p5_id,f"{family}_selection")
        choice = read_json(path/"selection.json")
        public = PHASE05/f"{family.upper()}_MODEL_SELECTION.json"
        if read_json(public) != choice:
            raise ValueError("Published selection differs from signed checkpoint")
        names = {item["trial"]:f"{item['trial']}_OOF.parquet" for item in
                 read_json(PHASE05/f"{family.upper()}_TRIAL_MANIFEST.json")["trials"]}
        family_sources = inspect_trials(p5_id,path,expected,names,ensemble_checkpoint)
        sources.update(family_sources)
        file = path/f"{family.upper()}_SELECTED_OOF.parquet"
        if sha256(file) != sources[choice["trial"]]["sha256"]:
            raise ValueError("Selected OOF differs from candidate OOF")
        selected[mid] = bound(file) | {"model_id":mid,"rows":len(expected)}
    if len(sources) != 56 or set(selected) != set(MODELS):
        raise ValueError("Missing archived grouped CV evidence")
    finals, validation = {}, {}
    for models, run_id, resolve, eval_dir in (
        (base_manifest["final_models"], p4_id, baseline_checkpoint, baseline_checkpoint(p4_id,"validation")),
        (manifest["final_models"], p5_id, ensemble_checkpoint, ensemble_checkpoint(p5_id,"validation"))
    ):
        for model in models:
            mid = model["model_id"]
            trial = dict(zip(MODELS,("dummy_final","lr_final","rf_final","xgb_final"),strict=True))[mid]
            checkpoint = resolve(run_id,trial,0)
            result = read_json(checkpoint/"result.json")
            model_file = repo_file(model["model_path"])
            if (model_file.parent != checkpoint or sha256(model_file) != model["model_sha256"]
                    or result["model_sha256"] != model["model_sha256"]):
                raise ValueError("Final estimator differs from signed checkpoint")
            pre = model["preprocessor_path"]
            if pre is not None and sha256(repo_file(pre)) != model["preprocessor_sha256"]:
                raise ValueError("Final preprocessor SHA differs")
            finals[mid] = model
            validation[mid] = bound(eval_dir/f"{mid}_validation.parquet")
    forensic = {"prior_commit":PREVIOUS, "prior_runs":[p4_id,p5_id], "all_oof":sources,
                "selected_oof":selected, "validation":validation, "models":finals,
                "phase05_report_sha256":sha256(report),"prior_manifest_sha256":sha256(manifest_file),
                "phase05_comparison_sha256":sha256(PHASE05/"FOUR_MODEL_COMPARISON.csv"),
                "cohort_and_split":prior["identity"]["data"],"phase05_fits":242,
                "test_decoded":False,"selection_nested":False}
    if not HISTORY.exists():
        write_json(HISTORY,history_snapshot())
    verify_history()
    write_json(AUDIT,forensic)
    return forensic


def freeze():
    if LOCK.exists():
        return checked_lock()
    if not AUDIT.is_file():
        audit()
    verify_history()
    cfg = design()
    result = {"created_utc":now(), "git_source":git_commit(),"config":cfg,"config_sha256":digest(canonical(cfg)),
              "integrity_audit_sha256":sha256(AUDIT),"historical_fingerprints_sha256":sha256(HISTORY),
              "implementation":implementation(), "authorized_scope":"calibration and exploratory DCA only"}
    with LOCK.open("xt",encoding="utf-8") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write("\n")
    return result


def checked_lock():
    record = read_json(LOCK)
    if (record["config"] != design() or record["config_sha256"] != digest(canonical(record["config"]))
            or record["implementation"] != implementation()
            or record["integrity_audit_sha256"] != sha256(AUDIT)
            or record["historical_fingerprints_sha256"] != sha256(HISTORY)):
        raise PermissionError("Phase 6 frozen inputs, configuration or implementation changed")
    verify_history()
    prior_lock()
    return record
