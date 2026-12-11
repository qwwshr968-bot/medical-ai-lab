"""Phase-specific provenance, immutable lock and one-purpose Test reader."""
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
import getpass
import os
import subprocess
from time import perf_counter
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
import yaml

from .clinical_features import PREP, feature_names, prepare, rule_hash, schema
from .cohort import BINARY, COHORT_PARENT, load_config
from .core import OUTPUTS, ROOT, canonical, digest, git_commit, write_json
from .partition import CV_FILE, GROUP, ID, PATHS, SPLIT, cv_assignments, describe, read_cv, read_development, read_json
from .partition import verify_lineage, verify_split
from .phase04_data import AUDIT as CURSOR, DUMMY, EXPECTED_COUNTS, LR, OUTPUT as PHASE04, check_lock as lock04
from .phase05_data import OUT as PHASE05, RF, XGB, checked_lock as lock05
from .phase05_tasks import make_prediction, open_model
from .phase06_data import AUDIT as REVIEW06, OUT as PHASE06, check_source, checked_lock as lock06, frame_check
from .phase06_metrics import mapped, probability_vector
from .phase06_run import MAPS, checked_evaluation, frozen_mappings
from .phase07b_data import OUT as PHASE07B, checked_lock as lock07b
from .phase07b_run import status as status07b
from .phase07c_association import design_term
from .phase07c_data import OUT as PHASE07C, checked_lock as lock07c, prior_files as historical07c
from .phase07c_engine import status as status07c
from .publication import fingerprints, stage_directory, sync_file
from .uci_audit import read_mapping
from .uci_schema import TARGET
from .uci_source import MAPPING, RAW, sha256


OUT = OUTPUTS/"phase08"
PRIVATE = COHORT_PARENT/"phase08_holdout_v1"
EVENTS = PRIVATE/"access_events"
PREDICTIONS = PRIVATE/"predictions"
LOCK = OUT/"PHASE08_CONFIG_LOCK.json"
MODEL_LOCK = OUT/"FINAL_MODEL_LOCK.json"
ARTIFACTS = OUT/"FINAL_MODEL_ARTIFACT_MANIFEST.json"
AUDIT = OUT/"PRE_UNSEAL_INTEGRITY.json"
CONFIG = ROOT/"configs/phase08_holdout.yaml"
SAP = ROOT/"docs/PHASE08_STATISTICAL_ANALYSIS_PLAN.md"
PROTOCOL = ROOT/"docs/TEST_UNSEAL_PROTOCOL.md"
SOURCE = Path(__file__).parent
CHECKPOINT_FILE = "TEST_PREDICTIONS.parquet"
FAMILY = {DUMMY:"dummy",LR:"lr",RF:"rf",XGB:"xgb"}
MODES = ("Dummy","LR","RF","XGBoost","LR_Isotonic")
PRIVATE_COLUMNS = [ID,GROUP,"label","age","gender","race","number_inpatient","A1Cresult","max_glu_serum"]


def now():
    return datetime.now(UTC).isoformat(timespec="microseconds")


def git(*args):
    return subprocess.check_output(["git","-C",str(ROOT),*args],text=True).strip()


def plan():
    cfg = yaml.safe_load(CONFIG.read_bytes())
    if (cfg["scope"]!="independent_internal_holdout" or list(cfg["models"])!=list(FAMILY)
            or tuple(r["alias"] for r in cfg["models"].values())!=MODES[:4]
            or cfg["primary_metric"]!="ap" or cfg["comparisons"][0]!=["XGBoost","LR"]
            or cfg["bootstrap"]["replicates"]!=5000 or cfg["bootstrap"]["seed"]!=42
            or cfg["secondary"]!={"LR_Isotonic":{"base":LR,"prior_phase":6,"method":"isotonic"}}
            or set(cfg["test_operations"])!={"transform","inference","aggregate_evaluation"}):
        raise PermissionError("Phase 8 plan differs from the holdout authorization")
    return cfg


def fingerprint(path):
    return {"path":path.relative_to(ROOT).as_posix(),"sha256":sha256(path)}


def bound(record):
    path = ROOT/record["path"]
    if not path.resolve().is_relative_to(ROOT.resolve()) or sha256(path)!=record["sha256"]:
        raise ValueError(f"Bound study artifact differs: {path.name}")
    return path


def exclusive_json(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=path.parent,prefix=".stage-",suffix=".json",delete=False) as file:
        temporary = Path(file.name)
    try:
        write_json(temporary,value)
        sync_file(temporary)
        os.link(temporary,path)
    finally:
        temporary.unlink(missing_ok=True)


def versions():
    return {key:version(key) for key in ("numpy","pandas","pyarrow","joblib","xgboost","scikit-learn","scipy","statsmodels")}


def implementation():
    paths = [CONFIG,SAP,PROTOCOL,ROOT/"scripts/run_phase08.py"]+[SOURCE/name for name in
             ("phase08_access.py","phase08_metrics.py","phase08_evaluate.py",
              "partition.py","phase04_metrics.py","phase05_tasks.py","phase06_metrics.py","publication.py")]
    return {p.relative_to(ROOT).as_posix():sha256(p) for p in paths}


def historical_hashes():
    configured = [*sorted(OUTPUTS.glob("PHASE0?_REPORT.md")),OUTPUTS/"PHASE07B_REPORT.md",OUTPUTS/"PHASE07C_REPORT.md"]
    rows = {file.relative_to(ROOT).as_posix():sha256(file) for file in configured}
    for phase in ("00","01","02","03"):
        path = OUTPUTS/f"phase{phase}"/"acceptance.json"
        if path.exists():
            rows[path.relative_to(ROOT).as_posix()] = sha256(path)
    for folder in (PHASE04,PHASE05,PHASE06,PHASE07B,PHASE07C):
        rows[folder.relative_to(ROOT).as_posix()] = fingerprints(folder)
    return rows


def split_membership():
    """Work exclusively with frozen governance keys and development data."""
    patient = pd.read_parquet(SPLIT/"manifests/PATIENT_SPLIT_MANIFEST.parquet",columns=[GROUP,"partition"])
    encounters = pd.read_parquet(SPLIT/"manifests/ENCOUNTER_SPLIT_MANIFEST.parquet",columns=[ID,GROUP,"partition"])
    if (not patient[GROUP].is_unique or not encounters[ID].is_unique or len(patient)!=64641 or len(encounters)!=90374
            or not encounters[GROUP].map(patient.set_index(GROUP).partition).eq(encounters.partition).all()):
        raise ValueError("Patient and encounter partition manifests are inconsistent")
    for key in (ID,GROUP):
        members = {name:set(g[key]) for name,g in encounters.groupby("partition")}
        if members["test"] & (members["train"]|members["validation"]) or members["train"] & members["validation"]:
            raise ValueError(f"Cross-partition overlap in {key}")
    for name,frame in encounters.groupby("partition"):
        if (len(frame),frame[GROUP].nunique())!=EXPECTED_COUNTS[name][:2]:
            raise ValueError("Membership differs from the frozen sizes")
    return encounters


def recheck_cv(train, memberships):
    saved = read_cv()
    fresh,_ = cv_assignments(train)
    pd.testing.assert_frame_equal(saved.reset_index(drop=True),fresh.reset_index(drop=True),check_dtype=False)
    pd.testing.assert_frame_equal(memberships.loc[memberships.partition.eq("train"),[ID,GROUP]].reset_index(drop=True),
                                  saved[[ID,GROUP]].reset_index(drop=True),check_dtype=False)
    if set(saved.fold)!=set(range(1,6)) or (saved.groupby(GROUP).fold.nunique()!=1).any():
        raise ValueError("Patient holdout independence within development folds failed")
    return saved


def projection(frame):
    m = read_mapping(RAW/MAPPING)
    return prepare(frame,schema(),{k:m[k] for k in ("admission_type_id","admission_source_id")})


def archive_identities(cfg, review):
    final04 = read_json(PHASE04/"MODEL_ARTIFACT_MANIFEST.json")
    final05 = read_json(PHASE05/"MODEL_ARTIFACT_MANIFEST.json")
    historic = {m["model_id"]:m for part in (final04,final05) for m in part["final_models"]}
    if historic!=review["models"]:
        raise ValueError("Phase 6 base estimators differ from final manifests")
    seal = sha256(SPLIT/"SPLIT_LOCK.json")
    resources = {}
    phase07b = read_json(PHASE07B/"EXPERIMENT_MANIFEST.json")["reference_parameters"]
    for mid, row in historic.items():
        family = FAMILY[mid]
        artifact = fingerprint(ROOT/row["model_path"])
        if artifact["sha256"]!=row["model_sha256"] or row["split_sha256"]!=seal:
            raise ValueError("Frozen estimator or split binding differs")
        if mid==DUMMY and row["parameters"]["strategy"]!="prior":
            raise ValueError("Unexpected Dummy reference policy")
        if mid==LR and (row["parameters"]["class_weight"] is not None or
              any(row["parameters"][key]!=value for key,value in phase07b["lr"].items())):
            raise ValueError("Archived LR configuration differs from the reference")
        if mid in (RF,XGB) and row["parameters"]!=phase07b[family]:
            raise ValueError("Frozen ensemble configuration differs from its authoritative reference")
        if mid in (RF,XGB) and (row["input"]!="dense_float32_explicit_zero_v1" or
              row["feature_schema_sha256"]!=rule_hash()):
            raise ValueError("Ensemble input or schema provenance differs")
        if mid==XGB:
            keys = ("n_estimators","max_depth","learning_rate","min_child_weight","subsample",
                    "colsample_bytree","gamma","reg_alpha","reg_lambda")
            exact = dict(zip(keys,(800,4,.01,1,.7,.6,.1,0,5),strict=True))
            if any(row["parameters"].get(k)!=v for k,v in exact.items()) or row["parameters"]["scale_pos_weight"]!=1:
                raise ValueError("XGBoost differs from the prespecified reference")
        if mid==RF and row["parameters"]["class_weight"] is not None:
            raise ValueError("RF class weighting differs")
        prep = None
        mapping = None
        if row["preprocessor_path"]:
            prep = fingerprint(ROOT/row["preprocessor_path"])
            if prep["sha256"]!=row["preprocessor_sha256"]:
                raise ValueError("Frozen all-Train preprocessor differs")
            mapping = fingerprint((ROOT/row["preprocessor_path"]).parent/"feature_names.csv")
        resources[mid] = {"alias":cfg["models"][mid]["alias"],"role":cfg["models"][mid]["role"],"parameters":row["parameters"],
                          "model":artifact,"model_bytes":(ROOT/row["model_path"]).stat().st_size,"preprocessor":prep,
                          "feature_mapping":mapping,"training_device":row.get("device","cpu"),
                          "inference_device":cfg["xgboost_device"] if mid==XGB else cfg["device"],
                          "historical_validation":review["validation"][mid],"historical_train_oof":review["selected_oof"][mid]}
    return resources


def load_estimator(mid, item, threads):
    file = bound(item["model"])
    if mid in (RF,XGB):
        return open_model(file,FAMILY[mid],item["inference_device"],threads)
    model = joblib.load(file)
    if list(model.classes_) != [0,1]:
        raise ValueError("Unexpected positive-class identity")
    return model


def transform_only(item, projected):
    if item["preprocessor"] is None:
        return np.zeros((len(projected),1),dtype=np.float32)
    pipeline = joblib.load(bound(item["preprocessor"]))
    names = pd.read_csv(bound(item["feature_mapping"]))
    pd.testing.assert_frame_equal(names,feature_names(pipeline,schema()))
    matrix = pipeline.transform(projected)
    if matrix.shape!=(len(projected),173):
        raise ValueError("Frozen encoded feature shape differs")
    if item["alias"] in ("RF","XGBoost"):
        matrix = np.asarray(matrix.toarray(),dtype=np.float32,order="C")
        if not np.isfinite(matrix).all():
            raise ValueError("Invalid dense tree input")
    return matrix


def predictor(estimator, mid, matrix, threads):
    return probability_vector(estimator.predict_proba(matrix)[:,1] if mid in (DUMMY,LR) else
                              make_prediction(estimator,matrix,FAMILY[mid],threads))


def check_preprocessing(resources, projected):
    evidence={}
    for mid,item in resources.items():
        if not item["preprocessor"]:
            continue
        p=joblib.load(bound(item["preprocessor"]))
        columns=p.named_steps["columns"]
        measured = projected.loc[:,schema()["numeric"]]
        np.testing.assert_allclose(columns.named_transformers_["numeric"].named_steps["median"].statistics_,
                                   measured.median().to_numpy(),rtol=0,atol=0)
        categories=columns.named_transformers_["categorical"].categories_
        for field,learned in zip(schema()["categorical"],categories,strict=True):
            if sorted(projected[field].unique())!=list(learned):
                raise ValueError("Frozen category dictionary differs from Train")
        if mid==LR:
            sc=columns.named_transformers_["numeric"].named_steps["scaler"]
            imputed=measured.fillna(measured.median()).to_numpy(dtype=float)
            np.testing.assert_allclose(sc.mean_,imputed.mean(axis=0),atol=1e-10)
            np.testing.assert_allclose(sc.var_,imputed.var(axis=0),atol=1e-8)
        evidence[mid]={"encoded_features":len(pd.read_csv(bound(item["feature_mapping"]))),
                       "imputation_matches_train":True,"categories_match_train":True}
    return evidence


def audit():
    if LOCK.exists() or EVENTS.exists():
        raise PermissionError("Do not run a fresh pre-unseal audit after registering the final lock")
    cfg = plan()
    subprocess.run(["git","-C",str(ROOT),"merge-base","--is-ancestor",cfg["prior_git"],"HEAD"],check=True)
    if git("ls-files","--","data","outputs") or git("remote"):
        raise ValueError("Data governance or repository isolation differs")
    lineage=verify_lineage()
    seal=verify_split(parent=lineage)
    memberships=split_membership()
    train=read_development("train","describe")
    validation=read_development("validation","transform")
    for name,frame in (("train",train),("validation",validation)):
        expected=memberships.loc[memberships.partition.eq(name),[ID,GROUP]].reset_index(drop=True)
        pd.testing.assert_frame_equal(expected,frame[[ID,GROUP]].reset_index(drop=True),check_dtype=False)
        if tuple(describe(frame)[k] for k in ("records","patients","positive"))!=EXPECTED_COUNTS[name]:
            raise ValueError("Development count or scope differs")
    cv=recheck_cv(train,memberships)
    lock04()
    lock05()
    lock06()
    lock07b()
    c=lock07c()
    checked_evaluation()
    review=read_json(REVIEW06)
    plan07c=read_json(PHASE07C/"acceptance.json")
    plan07b=read_json(PHASE07B/"acceptance.json")
    accepted_report=OUTPUTS/"PHASE07C_REPORT.md"
    expected = {PHASE07B:plan07b,PHASE07C:plan07c}
    if any(not r["complete"] or not r["test_sealed"] or r["test_decoded"] for r in expected.values()):
        raise ValueError("Prior experiment seal evidence differs")
    if (plan07c["git_commit"]!=cfg["prior_git"] or plan07c["report_sha256"]!=sha256(accepted_report)
            or plan07c["configuration_sha256"]!=sha256(PHASE07C/"PHASE07C_CONFIG_LOCK.json")
            or plan07c["manifest_sha256"]!=sha256(PHASE07C/"MODEL_ARTIFACT_MANIFEST.json")
            or plan07c["tests"]["passed"]!=160
            or historical07c()!=read_json(PHASE07C/"PHASE07C_INTEGRITY_AUDIT.json")["historical"]):
        raise ValueError("Phase 7C immutable acceptance or historical artifacts differ")
    for status,amount in ((status07b,366),(status07c,167)):
        _,rows,_=status()
        if len(rows)!=amount or any(t["state"]!="Completed" for t in rows):
            raise ValueError("Historical experimental ledger is incomplete")
    meta=read_json(PHASE07C/"MODEL_ARTIFACT_MANIFEST.json")
    for t in meta["tasks"]:
        path=ROOT/t["directory"]
        if sha256(path/"COMPLETE.json")!=t["manifest_sha256"] or any(sha256(path/f)!=h for f,h in t["files"].items()):
            raise ValueError("Phase 7C task artifacts differ")
    projected=projection(train)
    eligible=projected.gender.isin(c["association"]["gender_inference_levels"])
    excluded=projected.loc[~eligible,"gender"].value_counts().to_dict()
    if (~eligible).sum()!=2 or not projected[schema()["numeric"]].notna().all().all():
        raise ValueError("Phase 7C common sample discrepancy changed")
    s=projected.loc[eligible,"medical_specialty"]
    _,_,specialty=design_term(s,"medical_specialty",c["association"],adjusted=True)
    groups=pd.DataFrame({"recorded_specialty":s,"adjusted_level":specialty}).value_counts().rename("n").reset_index()
    resources=archive_identities(cfg,review)
    checked_preps=check_preprocessing(resources,projected)
    fitted=frozen_mappings(review)
    iso=fitted["models"][LR]["isotonic"]
    if (iso["final_base_model_sha256"]!=resources[LR]["model"]["sha256"] or fitted["training_scope"]!="train_oof"
            or fitted["partition_sha256"]!=sha256(SPLIT/"SPLIT_LOCK.json")
            or fitted["fold_manifest_sha256"]!=seal["files"][CV_FILE] or iso["train_records"]!=len(train)):
        raise ValueError("Frozen LR isotonic model and training scope differ")
    raw_mapping = fingerprint(MAPS/iso["filename"])
    if raw_mapping["sha256"]!=iso["artifact_sha256"]:
        raise ValueError("Isotonic payload differs")
    oof=pd.read_parquet(check_source(iso["train_oof"]))
    frame_check(oof,cv.assign(label=train[BINARY]),folds=True)
    iso_prediction = mapped(joblib.load(bound(raw_mapping)),oof.probability.to_numpy())
    if (not oof.model_id.eq(LR).all() or np.diff(iso_prediction[np.argsort(oof.probability)]).min()< -1e-12):
        raise ValueError("Isotonic estimator provenance or monotonicity differs")
    validation_projection=projection(validation)
    points=validation[[ID,GROUP]].assign(label=validation[BINARY].to_numpy())
    replay={}
    for mid,item in resources.items():
        saved=pd.read_parquet(check_source(item["historical_validation"]))
        frame_check(saved,points)
        if not saved.model_sha256.eq(item["model"]["sha256"]).all():
            raise ValueError("Archived Validation does not bind to final model")
        matrix=transform_only(item,validation_projection)
        p=predictor(load_estimator(mid,item,cfg["inference_threads"]),mid,matrix,cfg["inference_threads"])
        err=float(np.abs(p-saved.probability.to_numpy()).max())
        if err>cfg["development_replay_absolute_tolerance"]:
            raise ValueError("Archived-Validation technical replay exceeds tolerance")
        replay[mid]={"absolute_max":err,"comparisons":len(p),"device":item["inference_device"]}
    if (not (PHASE04/"01_PHASE04_AUTHORIZATION.md").is_file()
            or read_json(CURSOR/"AUDIT_SUMMARY.json")["verdict"]!="CONDITIONAL PASS"):
        raise ValueError("Discharge availability approval or Cursor review is missing")
    proof={"passed":True,"created_utc":now(),"lineage":lineage,"split_sha256":sha256(SPLIT/"SPLIT_LOCK.json"),
           "test_sha256":seal["files"][PATHS["test"]],"fold_sha256":seal["files"][CV_FILE],
           "feature_sha256":rule_hash(),"feature_count":projected.shape[1],"test_declared_counts":cfg["test_expected"],
           "patient_overlap":0,"encounter_overlap":0,"membership_verified":True,"test_decoded_by_phase08":False,
           "historical_count_audit":"Phase 3 used held-out identifiers and binary endpoint only for aggregate integrity checks",
           "audit_approval":fingerprint(PHASE04/"01_PHASE04_AUTHORIZATION.md"),
           "independent_cursor":fingerprint(CURSOR/"INDEPENDENT_AUDIT_REPORT.md"),
           "preprocessors":checked_preps,"development_replay":replay,"historical_hashes":historical_hashes(),
           "phase07c_excluded_gender":excluded,"phase07c_adjusted_n":int(eligible.sum()),
           "phase07c_coverage":plan07c["tests"],"phase07c_shap_spaces":{"lr":"log_odds","rf":"probability","xgb":"log_odds"},
           "phase07c_bootstrap_replicates":plan07c["bootstrap"]["replicates"],"phase07c_historical_verified":True}
    iso_identity={"artifact":raw_mapping,"base_model_sha256":iso["final_base_model_sha256"],
                  "training_scope":"Train patient-fold OOF only","train_oof":iso["train_oof"],
                  "calibration_method":"isotonic","selection_nested":False,
                  "development_validation_predictions_sha256":sha256(PHASE06/"VALIDATION_AGGREGATES.json")}
    return proof,{"models":resources,"secondary":{"LR_Isotonic":iso_identity}},groups


def freeze():
    if LOCK.exists():
        return checked_lock()
    evidence,model,groups=audit()
    OUT.mkdir(parents=True,exist_ok=True)
    write_json(AUDIT,evidence)
    groups.to_csv(OUT/"PHASE07C_SPECIALTY_MAPPING.csv",index=False)
    for source in (SAP,PROTOCOL):
        (OUT/source.name).write_bytes(source.read_bytes())
    model |= {"schema":fingerprint(ROOT/"configs/FEATURE_SCHEMA.yaml"),"split_sha256":evidence["split_sha256"],
              "preprocessing_lock":fingerprint(PREP/"PREPROCESSING_LOCK.json"),"feature_count":38}
    write_json(ARTIFACTS,model)
    model_seal={"status":"locked_before_holdout_access","utc":now(),"manifest_sha256":sha256(ARTIFACTS),
                "models":{k:v["model"]["sha256"] for k,v in model["models"].items()},
                "secondary_calibrator_sha256":model["secondary"]["LR_Isotonic"]["artifact"]["sha256"],
                "candidate":XGB,"primary_comparator":LR}
    write_json(MODEL_LOCK,model_seal)
    document={"status":"frozen_before_test_decode","created_utc":now(),"analysis":plan(),"code_and_plan":implementation(),
              "source_git":git_commit(),"software":versions(),"audit_sha256":sha256(AUDIT),
              "artifact_manifest_sha256":sha256(ARTIFACTS),"model_lock_sha256":sha256(MODEL_LOCK),
              "plan_publication_sha256":sha256(OUT/SAP.name),"access_protocol_sha256":sha256(OUT/PROTOCOL.name),
              "test_relative":PATHS["test"],"test_sha256":evidence["test_sha256"],"split_sha256":evidence["split_sha256"]}
    exclusive_json(LOCK,document)
    return checked_lock()


def checked_lock():
    if not all(p.exists() for p in (LOCK,MODEL_LOCK,ARTIFACTS,AUDIT,OUT/SAP.name,OUT/PROTOCOL.name)):
        raise PermissionError("The complete pre-unseal analysis and model seals are required")
    lock=read_json(LOCK)
    model=read_json(MODEL_LOCK)
    if (lock["status"]!="frozen_before_test_decode" or lock["analysis"]!=plan() or lock["code_and_plan"]!=implementation()
            or lock["software"]!=versions() or sha256(MODEL_LOCK)!=lock["model_lock_sha256"]
            or model["manifest_sha256"]!=sha256(ARTIFACTS) or sha256(ARTIFACTS)!=lock["artifact_manifest_sha256"]
            or sha256(AUDIT)!=lock["audit_sha256"] or not read_json(AUDIT)["passed"]
            or sha256(OUT/SAP.name)!=lock["plan_publication_sha256"]
            or sha256(OUT/PROTOCOL.name)!=lock["access_protocol_sha256"]
            or model["utc"]>lock["created_utc"] or lock["test_relative"]!=PATHS["test"]):
        raise PermissionError("Final model and holdout-analysis identity differs")
    current=verify_split(parent=verify_lineage())
    if (lock["split_sha256"]!=sha256(SPLIT/"SPLIT_LOCK.json") or current["files"][PATHS["test"]]!=lock["test_sha256"]):
        raise ValueError("The unopened holdout file changed")
    artifacts=read_json(ARTIFACTS)
    for key,row in artifacts["models"].items():
        if model["models"][key]!=row["model"]["sha256"]:
            raise ValueError("Final model lock is inconsistent")
        for item in (row["model"],row["preprocessor"],row["feature_mapping"]):
            if item:
                bound(item)
    bound(artifacts["secondary"]["LR_Isotonic"]["artifact"])
    return lock


def status_log():
    return [read_json(p) for p in sorted(EVENTS.glob("*.json"))]


def access_event(action, attempt, lock, **fields):
    record={"event":action,"attempt":attempt,"utc":now(),"phase":"Phase 8",
            "operator":getpass.getuser(),"authorization":"research lead Phase 8 written approval",
            "config_lock_sha256":sha256(LOCK),"model_lock_sha256":lock["model_lock_sha256"],
            "split_sha256":lock["split_sha256"],"test_sha256":lock["test_sha256"],
            "analysis_plan_sha256":lock["plan_publication_sha256"],**fields}
    exclusive_json(EVENTS/f"{datetime.now(UTC):%Y%m%dT%H%M%S%f}-{uuid4().hex[:8]}.json",record)
    return record


def holdout(operation,attempt):
    if operation!="transform":
        raise PermissionError("Only authorized immutable transformation may open the holdout")
    lock=checked_lock()
    if PREDICTIONS.exists():
        raise PermissionError("Formal predictions already exist; use their checkpoint")
    lease=PRIVATE/"inference.pid"
    if not lease.exists() or (read_json(lease)["attempt"],read_json(lease)["pid"])!=(attempt,os.getpid()):
        raise PermissionError("Holdout decode requires this process's registered inference lease")
    if any(x["attempt"]==attempt for x in status_log()):
        raise PermissionError("A holdout attempt cannot be opened twice")
    if (SPLIT/PATHS["test"]).resolve()!=SPLIT.resolve()/PATHS["test"]:
        raise PermissionError("The registered path resolves outside the holdout location")
    path=SPLIT/lock["test_relative"]
    if sha256(path)!=lock["test_sha256"]:
        raise ValueError("Holdout identity changed before decoding")
    access_event("authorized_decode_started",attempt,lock,scope="frozen clinical fields, governance keys, recorded label, approved fairness fields")
    fields=list(dict.fromkeys([ID,GROUP,TARGET,BINARY,"race",*schema()["numeric"],*schema()["categorical"]]))
    frame=pd.read_parquet(path,columns=fields)
    access_event("decoded",attempt,lock,records=len(frame))
    return frame


def checkpoint():
    meta=read_json(PREDICTIONS/"COMPLETE.json")
    bag=fingerprints(PREDICTIONS)
    bag.pop("COMPLETE.json")
    if meta["lock_sha256"]!=sha256(LOCK) or meta["files"]!=bag or not any(
            ev["event"]=="decoded" and ev["attempt"]==meta["attempt"] and ev["config_lock_sha256"]==sha256(LOCK)
            for ev in status_log()):
        raise ValueError("Prediction checkpoint provenance failed")
    return meta


def inference():
    lock=checked_lock()
    if PREDICTIONS.exists():
        meta=checkpoint()
        if not any(e["attempt"]==meta["attempt"] and e["event"].startswith("immutable_predictions_") for e in status_log()):
            access_event("immutable_predictions_verified_after_recovery",meta["attempt"],lock,
                         artifact_sha256=meta["files"][CHECKPOINT_FILE])
        return meta
    if historical_hashes()!=read_json(AUDIT)["historical_hashes"]:
        raise ValueError("Historical model or research artifacts changed before Test access")
    attempt=uuid4().hex
    PRIVATE.mkdir(parents=True,exist_ok=True)
    in_progress=PRIVATE/"inference.pid"
    if in_progress.exists():
        import psutil
        prior=read_json(in_progress)
        try:
            alive=abs(psutil.Process(prior["pid"]).create_time()-prior["process_started"])<.01
        except psutil.NoSuchProcess:
            alive=False
        if alive:
            raise PermissionError("An authorized inference attempt is already running")
        access_event("inactive_attempt_recovered",attempt,lock,previous_attempt=prior["attempt"])
        in_progress.unlink()
    import psutil
    exclusive_json(in_progress,{"pid":os.getpid(),"attempt":attempt,"process_started":psutil.Process().create_time()})
    try:
        raw=holdout("transform",attempt)
        expected=split_membership().query("partition=='test'")[[ID,GROUP]].reset_index(drop=True)
        pd.testing.assert_frame_equal(raw[[ID,GROUP]].reset_index(drop=True),expected,check_dtype=False)
        count=describe(raw)
        cc=load_config(COHORT_PARENT/"cohort_v1/cohort_config.yaml")
        if ({key:count[key] for key in lock["analysis"]["test_expected"]}!=lock["analysis"]["test_expected"]
                or not raw[ID].is_unique or not raw[TARGET].map(cc["outcome_mapping"]).eq(raw[BINARY]).all()):
            raise ValueError("Holdout identity or binary label alignment differs from the frozen manifest")
        projected=projection(raw)
        model=read_json(ARTIFACTS)
        prediction=raw[[ID,GROUP,BINARY,"age","gender","race","number_inpatient","A1Cresult","max_glu_serum"]].rename(columns={BINARY:"label"})
        detail={}
        for mid,item in model["models"].items():
            before=perf_counter()
            matrix=transform_only(item,projected)
            prep_runtime=perf_counter()-before
            estimator=load_estimator(mid,item,lock["analysis"]["inference_threads"])
            before=perf_counter()
            p=predictor(estimator,mid,matrix,lock["analysis"]["inference_threads"])
            pred_runtime=perf_counter()-before
            if len(p)!=len(raw):
                raise ValueError("Holdout probabilities differ in count")
            prediction[item["alias"]]=p
            detail[item["alias"]]={"transform_seconds":prep_runtime,"inference_seconds":pred_runtime,
                                    "positive_class":1,"device":item["inference_device"],"model_sha256":item["model"]["sha256"],
                                    "model_bytes":item["model_bytes"],"encoded_columns":matrix.shape[1]}
        iso=model["secondary"]["LR_Isotonic"]["artifact"]
        start=perf_counter()
        prediction["LR_Isotonic"]=mapped(joblib.load(bound(iso)),prediction.LR.to_numpy())
        detail["LR_Isotonic"]={"inference_seconds":perf_counter()-start,"artifact_sha256":iso["sha256"],
                               "model_bytes":bound(iso).stat().st_size,"device":"cpu","base":"LR"}
        with stage_directory(PREDICTIONS) as stage:
            prediction.to_parquet(stage/CHECKPOINT_FILE,index=False)
            pd.testing.assert_frame_equal(prediction.reset_index(drop=True),pd.read_parquet(stage/CHECKPOINT_FILE))
            write_json(stage/"THE_INFERENCE.json",{"counts":count,"models":detail,"created_utc":now(),"attempt":attempt})
            write_json(stage/"COMPLETE.json",{"lock_sha256":sha256(LOCK),"attempt":attempt,"files":fingerprints(stage)})
        access_event("immutable_predictions_published",attempt,lock,artifact_sha256=sha256(PREDICTIONS/CHECKPOINT_FILE))
        return checkpoint()
    except Exception as error:
        access_event("attempt_failed",attempt,lock,error_type=type(error).__name__)
        raise
    finally:
        in_progress.unlink(missing_ok=True)
