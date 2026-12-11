"""Phase-bound use of the existing checkpoint engine without changing historical code."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Event, Thread
from time import perf_counter
from uuid import uuid4

import psutil
from threadpoolctl import threadpool_limits

from . import resumable
from .core import ROOT, canonical, digest, write_json
from .experiments import now
from .partition import read_json
from .phase07c_association import run_association
from .phase07c_data import FAMILIES, FOLDS, LOCK, PRIVATE, checked_lock, load_study
from .phase07c_models import ablation_aggregate, ablation_design, ablation_fit, explain_batch, permutation_task
from .publication import fingerprints, stage_directory
from .uci_source import sha256


PROJECT = "Independent Research Project 002"
EXPERIMENT = "Baseline 001 · Clinical outcome association and explanations"
SCRIPT = ROOT/"scripts/run_phase07c.py"
CHECKPOINTS = PRIVATE/"checkpoints"


def scoped_engine():
    # The exact historical implementation runs in its own module namespace. Formal dispatch
    # verifies only this phase's lock, leaving every earlier source and engine path unchanged.
    spec = importlib.util.spec_from_file_location("medical_ai_lab._clinical_checkpoint_engine",resumable.__file__)
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    engine.HOME = CHECKPOINTS
    engine.verify_run = verify
    return engine


def plan(locked):
    assoc, options = locked["association"],locked["explanation"]
    batch_count,remainder = divmod(options["shared_patients_per_fold"],options["patients_per_fold_batch"])
    if remainder:
        raise ValueError("Exact patient batch sizes are required")
    tasks = [("association",None,"association",None)]
    for fold in FOLDS:
        for family in FAMILIES:
            tasks.extend((family,fold,"shap",batch) for batch in range(1,batch_count+1))
            tasks.append((family,fold,"permutation",None))
        for family in assoc["ablation"]["families"]:
            tasks.extend((f"{family}_{arm}",fold,"ablation",None) for arm in ablation_design(assoc) if arm!="ADD_E")
    tasks.append(("bootstrap",None,"aggregate",None))
    if sum(t[2]=="ablation" for t in tasks)!=assoc["ablation"]["fit_tasks"]:
        raise ValueError("Unexpected ablation budget")
    return tasks


def binding():
    locked = checked_lock()
    cfg = {"scope":"phase07c_train_only","threads":locked["explanation"]["cpu"]["model_threads"],
           "lock_sha256":sha256(LOCK),"sequence_sha256":digest(canonical(plan(locked)))}
    context = {"audit_sha256":locked["audit_sha256"],"private_design":locked["private_design"],"data":locked["data"]}
    return locked,cfg,context


def status():
    if not (CHECKPOINTS/"engine.sqlite3").exists():
        return None,[],[]
    with scoped_engine().transaction(CHECKPOINTS) as db:
        row = db.execute("SELECT * FROM runs").fetchone()
        if not row:
            return None,[],[]
        tasks = db.execute("SELECT * FROM tasks WHERE run=? ORDER BY sequence",(row["id"],)).fetchall()
        tries = db.execute("SELECT a.* FROM attempts a JOIN tasks t ON t.id=a.task WHERE t.run=? ORDER BY a.rowid",
                           (row["id"],)).fetchall()
    return dict(row),[dict(t) for t in tasks],[dict(t) for t in tries]


def verify(root, run):
    if Path(root)!=CHECKPOINTS:
        raise PermissionError("Only the Phase 7C checkpoint workspace is authorized")
    locked,cfg,context = binding()
    row,tasks,_ = status()
    if (not row or row["id"]!=run or row["parent"] is not None or row["project"]!=PROJECT
            or row["experiment"]!=EXPERIMENT or json.loads(row["config"])!=cfg
            or row["config_hash"]!=digest(canonical(cfg)) or json.loads(row["context"])!=context
            or [(t["trial"],t["fold"],t["kind"],t["batch"]) for t in tasks]!=plan(locked)):
        raise PermissionError("Registered Phase 7C plan or run identity differs")
    return row,cfg


def launch(run):
    _,cfg = verify(CHECKPOINTS,run)
    env = os.environ | {k:str(cfg["threads"]) for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")}
    env["PYTHONIOENCODING"] = "utf-8"
    flags = {"creationflags":subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS} if (
        os.name=="nt") else {"start_new_session":True}
    with (CHECKPOINTS/f"{run}-{uuid4().hex[:8]}.log").open("xb") as log:
        return subprocess.Popen([sys.executable,str(SCRIPT),"--worker",run],cwd=ROOT,env=env,
                                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,**flags).pid


def start():
    locked,cfg,context = binding()
    run = uuid4().hex
    with scoped_engine().transaction(CHECKPOINTS) as db:
        if db.execute("SELECT 1 FROM runs").fetchone():
            raise PermissionError("A single Phase 7C run is registered")
        db.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?)",(run,PROJECT,EXPERIMENT,None,
                    canonical(cfg).decode(),digest(canonical(cfg)),canonical(context).decode(),now(),"active"))
        db.executemany("INSERT INTO tasks VALUES (?,?,?,?,?,?,?,'Pending',NULL,NULL)",
                       [(uuid4().hex,run,*task,seq) for seq,task in enumerate(plan(locked))])
    return run,launch(run)


def adjust(run, action):
    engine = scoped_engine()
    if action=="resume":
        verify(CHECKPOINTS,run)
        engine.reconcile(CHECKPOINTS,run)
        _,tasks,_ = status()
        if any(t["state"]=="Invalidated" for t in tasks) and tasks[-1]["state"]=="Completed":
            raise PermissionError("An invalidated checkpoint is upstream from a completed aggregate")
    engine.control(CHECKPOINTS,run,action)
    if action=="resume":
        launch(run)


def read_checkpoint(engine,run,kind,trial,fold=None,batch=None):
    with engine.transaction(CHECKPOINTS) as db:
        row = db.execute("""SELECT t.*,r.config_hash,r.context,a.manifest_sha256 FROM tasks t
            JOIN runs r ON r.id=t.run JOIN attempts a ON a.id=t.current_attempt
            WHERE t.run=? AND t.kind=? AND t.trial=? AND t.fold IS ? AND t.batch IS ? AND t.state='Completed'""",
            (run,kind,trial,fold,batch)).fetchone()
    if not row:
        raise ValueError(f"Required completed checkpoint missing for {kind} {trial} {fold} {batch}")
    path,_ = engine.checkpoint(CHECKPOINTS,dict(row),row["current_attempt"],row["manifest_sha256"])
    artifact = CHECKPOINTS/path
    return artifact,read_json(artifact/"result.json")


def execute(data,locked,task,lookup,stage):
    kind,family,fold,batch = (task[key] for key in ("kind","trial","fold","batch"))
    assoc = locked["association"]
    if kind=="association":
        return run_association(data,assoc,stage)
    if kind=="shap":
        return explain_batch(data,family,fold,batch,stage)
    if kind=="permutation":
        return permutation_task(data,assoc,family,fold,stage)
    if kind=="ablation":
        family,design = family.split("_",1)
        return ablation_fit(data,assoc,family,fold,design,stage)
    if kind=="aggregate":
        return ablation_aggregate(data,assoc,lookup,stage)
    raise PermissionError("Task outside the frozen Phase 7C plan")


def worker(run):
    engine = scoped_engine()
    row,cfg = verify(CHECKPOINTS,run)
    engine.reconcile(CHECKPOINTS,run)
    locked = read_json(LOCK)
    data = load_study(locked)
    process = psutil.Process()
    def lookup(kind,trial,fold=None,batch=None):
        return read_checkpoint(engine,run,kind,trial,fold,batch)
    while True:
        _,tasks,_ = status()
        if any(t["state"] in {"Failed","Interrupted","Invalidated"} for t in tasks):
            return
        lease = engine.claim(CHECKPOINTS,run)
        if not lease:
            return
        task,attempt = lease
        start, cpu = perf_counter(),process.cpu_times()
        rss = [process.memory_info().rss]
        stop = Event()
        def heartbeat():
            while not stop.wait(2):
                rss.append(process.memory_info().rss)
                engine.pulse(CHECKPOINTS,attempt)
        pulse = Thread(target=heartbeat,daemon=True)
        pulse.start()
        title = f"{task['kind']} {task['trial']} fold={task['fold']} batch={task['batch']}"
        print(f"{now()} start {title}",flush=True)
        try:
            with stage_directory(CHECKPOINTS/engine.relative_artifact(task,attempt)) as stage:
                with threadpool_limits(locked["explanation"]["cpu"]["blas_threads"],user_api="blas"), threadpool_limits(
                        cfg["threads"],user_api="openmp"):
                    doc = execute(data,locked,task,lookup,stage)
                outcome = process.cpu_times()
                doc |= {"task":task["id"],"attempt":attempt,"kind":task["kind"],"run":run,
                        "elapsed_seconds":perf_counter()-start,"cpu_seconds":outcome.user+outcome.system-cpu.user-cpu.system,
                        "peak_rss_bytes":max([process.memory_info().rss,*rss]),"device":"cpu","threads":cfg["threads"],
                        "lock_sha256":cfg["lock_sha256"]}
                write_json(stage/"result.json",doc)
                read_json(stage/"result.json")
                write_json(stage/"COMPLETE.json",{"run":run,"task":task["id"],"attempt":attempt,
                    "config_sha256":row["config_hash"],"identity_sha256":digest(task["context"].encode()),
                    "files":fingerprints(stage)})
            engine.finish(CHECKPOINTS,task,attempt)
            print(f"{now()} completed {title} sec={doc['elapsed_seconds']:.3f}",flush=True)
        except Exception as error:
            engine.finish(CHECKPOINTS,task,attempt,f"{type(error).__name__}: {error}")
            raise
        finally:
            stop.set()
            pulse.join()

