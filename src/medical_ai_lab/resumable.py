"""SQLite task leases and immutable checkpoint attempts for isolated runs."""
from __future__ import annotations

import json
import os
import platform
import re
import sqlite3
import subprocess
import sys
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path
from time import time
from uuid import uuid4

import psutil

from .clinical_features import rule_hash
from .cohort import COHORT_PARENT
from .core import ROOT, canonical, digest, git_commit
from .experiments import now
from .partition import PHASE03, SPLIT, read_json, verify_lineage, verify_split
from .publication import fingerprints
from .uci_source import sha256

HOME = PHASE03 / "synthetic_engine"
FORMAL = COHORT_PARENT / "phase04_baseline"
ENSEMBLE = COHORT_PARENT / "phase05_ensemble_v1_2"
NESTED = COHORT_PARENT / "phase07b_nested_v1_1"
WORKER = ROOT / "scripts" / "run_phase03_engine.py"
TASK_MODELS = ("dummy", "logistic", "random_forest", "xgboost")
PROJECT = "Independent Research Project 002"
EXPERIMENT = "Baseline 001 · synthetic infrastructure validation"


def location(root):
    root = Path(root).resolve()
    if root not in {FORMAL.resolve(), ENSEMBLE.resolve(), NESTED.resolve()} and not root.is_relative_to(HOME.resolve()):
        raise PermissionError("Worker workspace must be authorized experiment storage")
    return root


def checked_config(config):
    if set(config) != {"scope", "seed", "models", "folds", "batches", "device", "threads"}:
        raise ValueError("Unsupported run configuration")
    if config["scope"] != "synthetic" or config["device"] != "cpu":
        raise PermissionError("Phase 3 worker accepts only CPU synthetic jobs")
    if (config["seed"] != 42 or config["threads"] not in (1, 2)
            or config["folds"] not in (3, 5) or type(config["batches"]) is not bool):
        raise ValueError("Invalid configuration values")
    models = config["models"]
    if not isinstance(models, list) or not models or len(set(models)) != len(models) or set(models) - set(TASK_MODELS):
        raise ValueError("Unsupported model list")
    return config


def demo(models=None, batches=True):
    return {"scope": "synthetic", "seed": 42, "models": list(models or TASK_MODELS), "folds": 3,
            "batches": batches, "device": "cpu", "threads": 2}


def identity(config):
    checked_config(config)
    source = Path(__file__).parent
    implementation = {path.name: sha256(path) for path in [
        *(source / name for name in ("resumable.py", "synthetic_jobs.py", "publication.py",
                                     "data.py", "models.py", "core.py", "evaluation.py")),
        WORKER,
    ]}
    # The synthetic data and folds are a deterministic function of these pinned bytes and versions.
    software = {name: metadata.version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn",
                                                          "joblib", "xgboost", "shap")}
    fixture = digest(canonical({"generator": implementation["data.py"], "seed": config["seed"],
                                "records": 1200, "numpy": software["numpy"]}))
    result = {"git": git_commit(), "implementation": implementation,
              "software": {"python": platform.python_version(), **software}, "fixture_sha256": fixture,
              "partition_sha256": digest(canonical({"fixture": fixture, "seed": config["seed"],
                "folds": config["folds"], "algorithm": "StratifiedGroupKFold", "sklearn": software["scikit-learn"]})),
              "feature_rules_sha256": rule_hash()}
    if (SPLIT / "SPLIT_LOCK.json").exists():
        verified = verify_lineage()
        verify_split(parent=verified)
        result["clinical_lineage"] = verified | {"split_lock_sha256": sha256(SPLIT / "SPLIT_LOCK.json")}
    return result


@contextmanager
def transaction(root):
    root = location(root)
    root.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(root / "engine.sqlite3", timeout=20)
    db.row_factory = sqlite3.Row
    try:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=FULL")
        db.execute("PRAGMA foreign_keys=ON")
        db.executescript("""
          CREATE TABLE IF NOT EXISTS runs (
            id TEXT PRIMARY KEY, project TEXT, experiment TEXT, parent TEXT REFERENCES runs(id),
            config TEXT, config_hash TEXT, context TEXT, created TEXT, control TEXT
          );
          CREATE TABLE IF NOT EXISTS tasks (
            id TEXT PRIMARY KEY, run TEXT REFERENCES runs(id), trial TEXT, fold INTEGER,
            kind TEXT, batch INTEGER, sequence INTEGER, state TEXT, current_attempt TEXT, reason TEXT,
            UNIQUE(run, sequence)
          );
          CREATE TABLE IF NOT EXISTS attempts (
            id TEXT PRIMARY KEY, task TEXT REFERENCES tasks(id), state TEXT,
            pid INTEGER, born REAL, boot REAL, started TEXT, heartbeat REAL, ended TEXT, reason TEXT,
            artifact TEXT, manifest_sha256 TEXT
          );
        """)
        db.execute("BEGIN IMMEDIATE")
        yield db
        db.commit()
    except BaseException:
        db.rollback()
        raise
    finally:
        db.close()


def reserve(config, root=HOME, *, parent=None):
    if location(root) in {FORMAL.resolve(), ENSEMBLE.resolve(), NESTED.resolve()}:
        raise PermissionError("Synthetic runs cannot use formal storage")
    context = identity(config)
    payload = canonical(config)
    run = uuid4().hex
    plan = [(model, fold, "fold", None) for model in config["models"]
            for fold in range(1, config["folds"] + 1)]
    if config["batches"]:
        plan += [(None, None, kind, batch) for kind, count in (("bootstrap", 3), ("shap", 2))
                 for batch in range(count)]
    with transaction(root) as db:
        db.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?)",
                   (run, PROJECT, EXPERIMENT, parent, payload.decode(), digest(payload),
                    canonical(context).decode(), now(), "active"))
        db.executemany("INSERT INTO tasks VALUES (?,?,?,?,?,?,?, 'Pending',NULL,NULL)",
                       [(uuid4().hex, run, *item, seq) for seq, item in enumerate(plan)])
    return run


def verify_run(root, run):
    if not re.fullmatch("[0-9a-f]{32}", run):
        raise ValueError("Invalid run identity")
    with transaction(root) as db:
        row = db.execute("SELECT * FROM runs WHERE id=?", (run,)).fetchone()
    if row is None:
        raise ValueError("Unknown run")
    if location(root) == FORMAL.resolve():
        from .phase04_run import validate_registered_run
        return dict(row), validate_registered_run(dict(row))
    if location(root) == ENSEMBLE.resolve():
        from .phase05_run import validate_registered
        return dict(row), validate_registered(dict(row))
    if location(root) == NESTED.resolve():
        from .phase07b_run import validate_registered
        return dict(row), validate_registered(dict(row))
    config = checked_config(json.loads(row["config"]))
    if digest(canonical(config)) != row["config_hash"] or identity(config) != json.loads(row["context"]):
        raise PermissionError("Effective configuration or data/feature/software/code identity changed")
    return dict(row), config


def process_alive(row):
    if abs(psutil.boot_time() - row["boot"]) > 3:
        return False
    try:
        process = psutil.Process(row["pid"])
        return abs(process.create_time() - row["born"]) < 0.01 and process.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False
    except psutil.AccessDenied:
        return True


def relative_artifact(task, attempt):
    return f"runs/{task['run']}/{task['id']}/{attempt}"


def checkpoint(root, task, attempt, expected_sha=None):
    directory = location(root) / relative_artifact(task, attempt)
    path = directory / "COMPLETE.json"
    doc = read_json(path)
    if (doc["task"] != task["id"] or doc["attempt"] != attempt or doc["run"] != task["run"]
            or doc["config_sha256"] != task["config_hash"]
            or doc["identity_sha256"] != digest(task["context"].encode())
            or (expected_sha is not None and sha256(path) != expected_sha)):
        raise ValueError("Checkpoint identity or manifest hash mismatch")
    manifest = fingerprints(directory)
    publication_sha = manifest.pop("COMPLETE.json")
    if manifest != doc["files"] or not manifest:
        raise ValueError("Checkpoint payload invalid")
    return relative_artifact(task, attempt), publication_sha


def set_terminal(db, task, attempt, state, reason=None, publication=(None, None)):
    db.execute("UPDATE attempts SET state=?, ended=?, reason=?, artifact=?, manifest_sha256=? WHERE id=?",
               (state, now(), reason, *publication, attempt))
    db.execute("UPDATE tasks SET state=?, reason=? WHERE id=? AND current_attempt=?",
               (state, reason, task, attempt))


def reconcile(root, run):
    with transaction(root) as db:
        work = db.execute("""SELECT t.*, a.pid, a.born, a.boot, a.heartbeat, a.manifest_sha256, r.config_hash, r.context
            FROM tasks t JOIN attempts a ON a.id=t.current_attempt JOIN runs r ON r.id=t.run WHERE t.run=?
            AND t.state IN ('Running','Completed')""", (run,)).fetchall()
        for row in work:
            task, attempt = dict(row), row["current_attempt"]
            if row["state"] == "Running" and process_alive(row):
                continue
            try:
                publication = checkpoint(root, task, attempt, row["manifest_sha256"])
            except (OSError, ValueError, KeyError, TypeError):
                state = "Interrupted" if row["state"] == "Running" else "Invalidated"
                reason = "Lease process lost; no complete attempt" if state == "Interrupted" else "Checkpoint integrity failure"
                set_terminal(db, row["id"], attempt, state, reason)
            else:
                if row["state"] == "Running":
                    set_terminal(db, row["id"], attempt, "Completed", "Recovered complete publication", publication)


def control(root, run, action):
    if action == "resume":
        verify_run(root, run)
        reconcile(root, run)
    with transaction(root) as db:
        row = db.execute("SELECT control FROM runs WHERE id=?", (run,)).fetchone()
        if row is None or row["control"] == "cancelled":
            raise PermissionError("Cancelled or unknown run")
        states = {"pause": "paused", "cancel": "cancelled", "resume": "active"}
        db.execute("UPDATE runs SET control=? WHERE id=?", (states[action], run))
        if action == "resume":
            db.execute("""UPDATE tasks SET state='Pending', reason=NULL WHERE run=?
                AND state IN ('Interrupted','Invalidated','Failed')""", (run,))
        if action == "cancel":
            db.execute("""UPDATE tasks SET state='Cancelled', reason='User cancelled' WHERE run=?
                AND state IN ('Pending','Interrupted','Invalidated','Failed')""", (run,))


def claim(root, run):
    process = psutil.Process()
    with transaction(root) as db:
        row = db.execute("SELECT control FROM runs WHERE id=?", (run,)).fetchone()
        if row is None or row["control"] != "active":
            return None
        if db.execute("SELECT 1 FROM tasks WHERE run=? AND state='Running'", (run,)).fetchone():
            return None
        task = db.execute("""SELECT t.*, r.config_hash,r.context FROM tasks t JOIN runs r ON r.id=t.run
                           WHERE t.run=? AND t.state='Pending' ORDER BY t.sequence LIMIT 1""",
                          (run,)).fetchone()
        if task is None:
            return None
        if location(root) in {FORMAL.resolve(), ENSEMBLE.resolve(), NESTED.resolve()} and db.execute(
                "SELECT 1 FROM tasks WHERE run=? AND sequence<? AND state!='Completed'",
                (run, task["sequence"])).fetchone():
            return None
        attempt = uuid4().hex
        db.execute("INSERT INTO attempts VALUES (?,?,'Running',?,?,?,?,?,NULL,NULL,NULL,NULL)",
                   (attempt, task["id"], process.pid, process.create_time(), psutil.boot_time(), now(), time()))
        db.execute("UPDATE tasks SET state='Running', current_attempt=? WHERE id=?", (attempt, task["id"]))
        return dict(task), attempt


def pulse(root, attempt):
    with transaction(root) as db:
        db.execute("UPDATE attempts SET heartbeat=? WHERE id=? AND state='Running'", (time(), attempt))


def finish(root, task, attempt, error=None):
    publication = (None, None) if error else checkpoint(root, task, attempt)
    with transaction(root) as db:
        row = db.execute("SELECT state, current_attempt FROM tasks WHERE id=?", (task["id"],)).fetchone()
        if row is None or row["state"] != "Running" or row["current_attempt"] != attempt:
            raise RuntimeError("Attempt lost its lease")
        status = db.execute("SELECT control FROM runs WHERE id=?", (task["run"],)).fetchone()[0]
        state = "Cancelled" if status == "cancelled" else "Failed" if error else "Completed"
        set_terminal(db, task["id"], attempt, state, error or ("User cancelled" if state == "Cancelled" else None),
                     publication if state == "Completed" else (None, None))


def inventory(root=HOME, run=None):
    with transaction(root) as db:
        runs = [dict(row) for row in db.execute("SELECT * FROM runs ORDER BY rowid DESC")]
    if run is None:
        return runs
    reconcile(root, run)
    with transaction(root) as db:
        tasks = [dict(row) for row in db.execute("SELECT * FROM tasks WHERE run=? ORDER BY sequence", (run,))]
        attempts = [dict(row) for row in db.execute("""SELECT a.* FROM attempts a
            JOIN tasks t ON a.task=t.id WHERE t.run=? ORDER BY a.rowid""", (run,))]
    return tasks, attempts


def launch(run, root=HOME, *, fault=None):
    root = location(root)
    _, config = verify_run(root, run)
    if root in {FORMAL.resolve(), ENSEMBLE.resolve(), NESTED.resolve()}:
        if fault:
            raise PermissionError("Fault injection is synthetic only")
        script = {FORMAL.resolve(): "run_phase04.py", ENSEMBLE.resolve(): "run_phase05.py",
                  NESTED.resolve(): "run_phase07b.py"}[root]
        command = [sys.executable, str(ROOT / "scripts" / script), "--worker", run]
    else:
        command = [sys.executable, str(WORKER), "--worker", run, "--workspace", str(root)]
        if fault:
            command += ["--fault", fault]
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[key] = str(config["threads"])
    env["PYTHONIOENCODING"] = "utf-8"
    options = {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS} if (
        os.name == "nt") else {"start_new_session": True}
    with (root / f"{run}-{uuid4().hex[:8]}.log").open("xb") as log:
        return subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT, **options)
