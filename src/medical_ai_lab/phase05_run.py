"""Connect the locked ensemble plan to the shared SQLite lease engine."""
import json
from threading import Event, Thread
from time import perf_counter
from uuid import uuid4

import psutil
from threadpoolctl import threadpool_info, threadpool_limits

from .core import ROOT, canonical, digest, write_json
from .experiments import now
from .partition import read_json
from .phase05_data import LOCK, MODELS, EnsembleTrain, candidates, checked_lock
from .phase05_probe import gpu_status
from .phase05_tasks import evaluate_task, export_task, fit_task, selection_task
from .publication import fingerprints, stage_directory
from .resumable import (ENSEMBLE, checkpoint, claim, control, finish, launch, pulse, reconcile,
                        relative_artifact, transaction, verify_run)
from .uci_source import sha256


def plan(cfg):
    fits = [(row["trial"], fold, "fit", None) for family in MODELS for row in candidates(cfg, family)
            for fold in range(1,6)]
    return fits + [(f"{f}_selection", None, "select", None) for f in MODELS] + [
        ("rf_final",0,"fit",None), ("xgb_final",0,"fit",None), ("validation",None,"evaluate",None),
        ("aggregates",None,"export",None)]


def bind():
    lock = checked_lock()
    return lock, lock["identity"] | {"phase05_lock_sha256": sha256(LOCK)}


def validate_registered(row):
    lock, binding = bind()
    cfg = lock["config"]
    if (json.loads(row["config"]) != cfg or row["config_hash"] != lock["config_sha256"]
            or json.loads(row["context"]) != binding or row["project"] != cfg["project"]
            or row["experiment"] != cfg["experiment"] or row["parent"] is not None):
        raise PermissionError("Formal ensemble run identity differs from the frozen configuration")
    return cfg


def reserve():
    lock, binding = bind()
    cfg = lock["config"]
    run = uuid4().hex
    with transaction(ENSEMBLE) as db:
        if db.execute("SELECT 1 FROM runs").fetchone():
            raise PermissionError("Use the registered run to resume the locked ensemble plan")
        db.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?)",
                   (run,cfg["project"],cfg["experiment"],None,canonical(cfg).decode(),lock["config_sha256"],
                    canonical(binding).decode(),now(),"active"))
        db.executemany("INSERT INTO tasks VALUES (?,?,?,?,?,?,?,'Pending',NULL,NULL)",
                       [(uuid4().hex,run,*item,seq) for seq,item in enumerate(plan(cfg))])
    return run


def start():
    run = reserve()
    return run, launch(run, ENSEMBLE).pid


def status():
    if not (ENSEMBLE / "engine.sqlite3").exists():
        return None, [], []
    with transaction(ENSEMBLE) as db:
        row = db.execute("SELECT * FROM runs").fetchone()
        if not row:
            return None, [], []
        tasks = db.execute("SELECT * FROM tasks WHERE run=? ORDER BY sequence", (row["id"],)).fetchall()
        tries = db.execute("SELECT a.* FROM attempts a JOIN tasks t ON t.id=a.task WHERE t.run=? ORDER BY a.rowid",
                           (row["id"],)).fetchall()
    return dict(row), list(map(dict,tasks)), list(map(dict,tries))


def completed(run, trial, fold=None):
    with transaction(ENSEMBLE) as db:
        row = db.execute("""SELECT t.*,r.config_hash,r.context,a.manifest_sha256 FROM tasks t
            JOIN runs r ON r.id=t.run JOIN attempts a ON a.id=t.current_attempt
            WHERE t.run=? AND t.trial=? AND t.fold IS ? AND t.state='Completed'""",(run,trial,fold)).fetchone()
    if not row or not row["manifest_sha256"]:
        raise PermissionError(f"Missing completed checkpoint: {trial}, fold {fold}")
    path, _ = checkpoint(ENSEMBLE, dict(row), row["current_attempt"], row["manifest_sha256"])
    return ENSEMBLE / path


def verified_plan(run, cfg):
    _, tasks, _ = status()
    if [(t["trial"],t["fold"],t["kind"],t["batch"]) for t in tasks if t["run"] == run] != plan(cfg):
        raise PermissionError("Task schedule differs from the locked ensemble plan")
    invalidation = next((t["sequence"] for t in tasks if t["state"] == "Invalidated"), None)
    if invalidation is not None and any(t["sequence"] > invalidation and t["state"] == "Completed"
                                       and t["kind"] != "fit" for t in tasks):
        raise PermissionError("Completed dependent artifact references an invalidated checkpoint")


def adjust(run, action):
    if action == "resume":
        _, cfg = verify_run(ENSEMBLE, run)
        reconcile(ENSEMBLE, run)
        verified_plan(run, cfg)
    control(ENSEMBLE, run, action)
    if action == "resume":
        launch(run, ENSEMBLE)


def resource_limit(cfg, rss, gpu):
    policy = cfg["resources"]
    gib = 2**30
    if (psutil.disk_usage(str(ROOT)).free < policy["min_disk_gib"]*gib
            or psutil.virtual_memory().available < policy["min_available_ram_gib"]*gib
            or rss > policy["max_worker_rss_gib"]*gib):
        return "RAM or disk reached the frozen resource limit"
    if gpu and gpu["used_mib"] >= gpu["total_mib"]*policy["max_gpu_usage_fraction"]:
        return "Observed GPU memory reached the frozen resource limit"
    return None


def run_task(train, task, cfg, stage, prior):
    run, trial, kind = task["run"], task["trial"], task["kind"]
    if kind == "fit":
        return fit_task(train, task, cfg, stage, completed)
    if kind == "select":
        return selection_task(train, run, cfg, stage, trial.split("_")[0], completed, prior)
    if kind == "evaluate":
        return evaluate_task(train, run, cfg, stage, completed, prior)
    if kind == "export":
        return export_task(run, stage, completed)
    raise PermissionError("Unknown locked task")


def worker(run):
    row, cfg = verify_run(ENSEMBLE, run)
    reconcile(ENSEMBLE, run)
    verified_plan(run, cfg)
    identity = json.loads(row["context"])
    train = None
    process = psutil.Process()
    while leased := claim(ENSEMBLE, run):
        task, attempt = leased
        uses_gpu = cfg["device"] == "cuda" and (task["kind"] == "evaluate" or
                    (task["trial"].startswith("xgb") and task["kind"] == "fit"))
        started, initial_cpu = perf_counter(), process.cpu_times()
        initial_gpu = gpu_status() if uses_gpu else None
        resources = {"rss": process.memory_info().rss, "gpu": initial_gpu, "blocked": None}
        stopped = Event()

        def monitor():
            last_gpu = perf_counter()
            while not stopped.wait(1):
                resources["rss"] = max(resources["rss"], process.memory_info().rss)
                if uses_gpu and perf_counter()-last_gpu >= 2:
                    current = gpu_status()
                    if current and (not resources["gpu"] or current["used_mib"] >= resources["gpu"]["used_mib"]):
                        resources["gpu"] = current
                    last_gpu = perf_counter()
                resources["blocked"] = resources["blocked"] or resource_limit(cfg, resources["rss"], resources["gpu"])
                pulse(ENSEMBLE, attempt)

        thread = Thread(target=monitor, daemon=True)
        thread.start()
        print(f"{now()} start {task['trial']} fold={task['fold']} attempt={attempt}", flush=True)
        try:
            if uses_gpu and not initial_gpu:
                raise RuntimeError("CUDA monitoring unavailable; cannot change device within this run")
            if reason := resource_limit(cfg, resources["rss"], initial_gpu):
                raise RuntimeError(reason)
            with stage_directory(ENSEMBLE / relative_artifact(task, attempt)) as stage:
                openmp = cfg["threads"] if task["trial"].startswith("xgb") else 1
                with threadpool_limits(cfg["blas_threads"], user_api="blas"), threadpool_limits(openmp, user_api="openmp"):
                    if train is None:
                        train = EnsembleTrain(identity["data"])
                    result = run_task(train, task, cfg, stage, identity["previous"]["run"])
                    pools = [{k:p[k] for k in ("prefix","user_api","num_threads")} for p in threadpool_info()]
                if resources["blocked"]:
                    raise RuntimeError(resources["blocked"])
                elapsed = perf_counter()-started
                cpu = process.cpu_times()
                result |= {"run": run, "task": task["id"], "attempt": attempt, "kind": task["kind"],
                           "experiment": cfg["experiment"], "completed_utc": now(), "elapsed_seconds": elapsed,
                           "cpu_seconds": cpu.user+cpu.system-initial_cpu.user-initial_cpu.system,
                           "peak_rss_bytes": max(resources["rss"],process.memory_info().rss),
                           "peak_gpu_device_memory": resources["gpu"], "threadpools": pools}
                write_json(stage / "result.json", result)
                read_json(stage / "result.json")
                write_json(stage / "COMPLETE.json", {"run":run,"task":task["id"],"attempt":attempt,
                    "config_sha256":task["config_hash"],"identity_sha256":digest(task["context"].encode()),
                    "files":fingerprints(stage)})
            finish(ENSEMBLE, task, attempt)
            print(f"{now()} completed {task['trial']} fold={task['fold']} seconds={elapsed:.3f}", flush=True)
        except Exception as exc:
            finish(ENSEMBLE, task, attempt, f"{type(exc).__name__}: {exc}")
            raise
        finally:
            stopped.set()
            thread.join()
