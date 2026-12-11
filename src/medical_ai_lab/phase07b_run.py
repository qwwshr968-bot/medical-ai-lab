"""Run the immutable nested schedule on the existing checkpoint engine."""
import json
from threading import Event,Thread
from time import perf_counter
from uuid import uuid4

import psutil
from threadpoolctl import threadpool_info,threadpool_limits

from .core import canonical,digest,write_json
from .experiments import now
from .partition import read_json
from .phase05_probe import gpu_status
from .phase05_run import resource_limit
from .phase07b_data import ARMS,LOCK,MANIFEST,NestedData,checked_lock
from .phase07b_tasks import BASELINE,aggregation,fit_task,selection_task
from .publication import fingerprints,stage_directory
from .resumable import (NESTED,checkpoint,claim,control,finish,launch,pulse,reconcile,
                        relative_artifact,transaction,verify_run)
from .uci_source import sha256


def plan(manifest):
    options = manifest["candidates"]
    rows = []
    for outer in range(1,6):
        for arm in ARMS:
            if arm in options:
                rows += [(f"{arm}_{c['id']}",i,"inner_fit",outer) for c in options[arm] for i in range(1,4)]
                rows.append((arm,-1,"select",outer))
            rows.append((arm,0,"outer_fit",outer))
    return rows+[("aggregates",None,"export",None)]


def binding():
    lock = checked_lock()
    return lock,{"lock_sha256":sha256(LOCK),"manifest_sha256":lock["manifest_sha256"]}


def validate_registered(row):
    lock,context = binding()
    cfg = lock["config"]
    if (json.loads(row["config"])!=cfg or row["config_hash"]!=lock["config_sha256"]
            or json.loads(row["context"])!=context or row["project"]!=cfg["project"]
            or row["experiment"]!=cfg["experiment"] or row["parent"] is not None):
        raise PermissionError("Run does not match the frozen nested design")
    return cfg


def status():
    if not (NESTED/"engine.sqlite3").exists():
        return None,[],[]
    with transaction(NESTED) as db:
        row = db.execute("SELECT * FROM runs").fetchone()
        if not row:
            return None,[],[]
        tasks = db.execute("SELECT * FROM tasks WHERE run=? ORDER BY sequence",(row["id"],)).fetchall()
        attempts = db.execute("SELECT a.* FROM attempts a JOIN tasks t ON t.id=a.task WHERE t.run=? "
                              "ORDER BY a.rowid",(row["id"],)).fetchall()
    return dict(row),list(map(dict,tasks)),list(map(dict,attempts))


def reserve():
    lock,context = binding()
    cfg = lock["config"]
    items = plan(read_json(MANIFEST))
    if (sum(r[2]=="inner_fit" for r in items),sum(r[2]=="outer_fit" for r in items))!=(300,40):
        raise ValueError("Unexpected fit plan")
    run = uuid4().hex
    with transaction(NESTED) as db:
        if db.execute("SELECT 1 FROM runs").fetchone():
            raise PermissionError("The single registered run already exists")
        db.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?)",
                   (run,cfg["project"],cfg["experiment"],None,canonical(cfg).decode(),lock["config_sha256"],
                    canonical(context).decode(),now(),"active"))
        db.executemany("INSERT INTO tasks VALUES (?,?,?,?,?,?,?,'Pending',NULL,NULL)",
                       [(uuid4().hex,run,*row,i) for i,row in enumerate(items)])
    return run


def start():
    run = reserve()
    return run,launch(run,NESTED).pid


def completed(run,trial,outer,inner):
    with transaction(NESTED) as db:
        row = db.execute("""SELECT t.*,r.config_hash,r.context,a.manifest_sha256 FROM tasks t
            JOIN runs r ON r.id=t.run JOIN attempts a ON a.id=t.current_attempt
            WHERE t.run=? AND t.trial=? AND t.batch IS ? AND t.fold IS ? AND t.state='Completed'""",
                         (run,trial,outer,inner)).fetchone()
    if not row or not row["manifest_sha256"]:
        raise ValueError(f"Required checkpoint missing for {trial}, outer {outer}, inner {inner}")
    path,_ = checkpoint(NESTED,dict(row),row["current_attempt"],row["manifest_sha256"])
    return NESTED/path


def verify_plan(run):
    _,tasks,_ = status()
    if [(t["trial"],t["fold"],t["kind"],t["batch"]) for t in tasks if t["run"]==run] != plan(read_json(MANIFEST)):
        raise PermissionError("Nested task ledger differs from the planned sequence")
    corrupt = next((row["sequence"] for row in tasks if row["state"]=="Invalidated"),None)
    if corrupt is not None and any(row["sequence"]>corrupt and row["state"]=="Completed"
                                   and row["kind"] in {"select","outer_fit","export"} for row in tasks):
        raise PermissionError("An existing result references an invalidated upstream task")


def adjust(run,action):
    if action=="resume":
        verify_run(NESTED,run)
        reconcile(NESTED,run)
        verify_plan(run)
    control(NESTED,run,action)
    if action=="resume":
        launch(run,NESTED)


def execute(run,task,data,manifest,stage):
    trial,outer,kind = task["trial"],task["batch"],task["kind"]
    choices = manifest["candidates"]

    def lookup(identifier,fold,subfold):
        return completed(run,identifier,fold,subfold)

    if kind=="inner_fit":
        arm,cid = trial.rsplit("_",1)
        candidate = next(c for c in choices[arm] if c["id"]==cid)
        return fit_task(data,task,arm,candidate,manifest,stage)
    if kind=="select":
        return selection_task(trial,outer,choices[trial],lookup,data.lock["config"]) | {
            "arm":trial,"outer":outer}
    if kind=="outer_fit":
        candidate = BASELINE if trial not in choices else read_json(lookup(trial,outer,-1)/"result.json")["choice"]
        return fit_task(data,task,trial,candidate,manifest,stage)
    if kind=="export":
        return aggregation(data,lookup,stage,data.lock["config"])
    raise PermissionError("Invalid registered nested operation")


def worker(run):
    row,cfg = verify_run(NESTED,run)
    reconcile(NESTED,run)
    verify_plan(run)
    lock = read_json(LOCK)
    data = NestedData(lock)
    manifest = read_json(MANIFEST)
    process = psutil.Process()
    while leased := claim(NESTED,run):
        task,attempt = leased
        kind = task["kind"]
        gpu = cfg["device"]=="cuda" and "XGB" in task["trial"] and kind in {"inner_fit","outer_fit"}
        started,initial = perf_counter(),process.cpu_times()
        resources = {"rss":process.memory_info().rss,"gpu":gpu_status() if gpu else None,"blocked":None}
        stopped = Event()

        def monitor():
            last_gpu = perf_counter()
            while not stopped.wait(1):
                resources["rss"] = max(resources["rss"],process.memory_info().rss)
                if gpu and perf_counter()-last_gpu>=2:
                    current = gpu_status()
                    if current and (not resources["gpu"] or current["used_mib"]>=resources["gpu"]["used_mib"]):
                        resources["gpu"] = current
                    last_gpu = perf_counter()
                resources["blocked"] = resources["blocked"] or resource_limit(
                    cfg,resources["rss"],resources["gpu"])
                pulse(NESTED,attempt)

        thread = Thread(target=monitor,daemon=True)
        thread.start()
        print(f"{now()} start {task['trial']} outer={task['batch']} inner={task['fold']}",flush=True)
        try:
            if gpu and not resources["gpu"]:
                raise RuntimeError("CUDA monitoring unavailable at fold start")
            if reason := resource_limit(cfg,resources["rss"],resources["gpu"]):
                raise RuntimeError(reason)
            with stage_directory(NESTED/relative_artifact(task,attempt)) as stage:
                omp = cfg["threads"] if "XGB" in task["trial"] else 1
                with threadpool_limits(cfg["blas_threads"],user_api="blas"),threadpool_limits(omp,user_api="openmp"):
                    result = execute(run,task,data,manifest,stage)
                    threads = [{key:p[key] for key in ("prefix","user_api","num_threads")} for p in threadpool_info()]
                if resources["blocked"]:
                    raise RuntimeError(resources["blocked"])
                elapsed = perf_counter()-started
                cpu = process.cpu_times()
                result |= {"run":run,"task":task["id"],"attempt":attempt,"kind":kind,
                           "outer":task["batch"],"inner":task["fold"],"config_sha256":row["config_hash"],
                           "split_sha256":cfg["split_sha256"],"outer_manifest_sha256":cfg["outer_manifest_sha256"],
                           "inner_manifest_sha256":cfg["inner_manifest_sha256"],"completed_utc":now(),
                           "elapsed_seconds":elapsed,"cpu_seconds":cpu.user+cpu.system-initial.user-initial.system,
                           "peak_rss_bytes":max(resources["rss"],process.memory_info().rss),
                           "peak_device_memory":resources["gpu"],"threadpools":threads}
                write_json(stage/"result.json",result)
                read_json(stage/"result.json")
                write_json(stage/"COMPLETE.json",{"run":run,"task":task["id"],"attempt":attempt,
                    "config_sha256":task["config_hash"],"identity_sha256":digest(task["context"].encode()),
                    "files":fingerprints(stage)})
            finish(NESTED,task,attempt)
            print(f"{now()} completed {task['trial']} outer={task['batch']} inner={task['fold']} sec={elapsed:.3f}",
                  flush=True)
        except Exception as error:
            finish(NESTED,task,attempt,f"{type(error).__name__}: {error}")
            raise
        finally:
            stopped.set()
            thread.join()
