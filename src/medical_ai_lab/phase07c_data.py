"""Frozen Train scope, reference-model artifacts and shared patient samples."""
from importlib.metadata import version
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import yaml

from .clinical_features import PREP, SCHEMA_FILE, prepare, schema
from .cohort import BINARY, COHORT_PARENT
from .core import OUTPUTS, ROOT, canonical, digest, git_commit, write_json
from .experiments import now
from .partition import GROUP, ID, read_json
from .phase05_data import BASE
from .phase05_tasks import make_prediction, open_model
from .phase07b_data import MANIFEST as PRIOR_PLAN, OUT as PRIOR, checked_lock as prior_lock, membership_sha, train_frame
from .phase07b_metrics import align_outer
from .phase07b_publish import verify_history
from .phase07b_run import completed
from .publication import fingerprints, stage_directory
from .uci_audit import read_mapping
from .uci_source import MAPPING, RAW, sha256


OUT = OUTPUTS / "phase07c"
PRIVATE = COHORT_PARENT / "phase07c_explainability_v1_1"
LOCK = OUT / "PHASE07C_CONFIG_LOCK.json"
ASSOC = ROOT / "configs/clinical_association_plan.yaml"
EXPLAIN = ROOT / "configs/shap_analysis_plan.yaml"
PROTOCOL = ROOT / "docs/PHASE07C_ANALYSIS_PROTOCOL.md"
FAMILIES = {"lr": "logistic", "rf": "random_forest", "xgb": "xgboost"}
FOLDS = tuple(range(1, 6))
PUBLICATIONS = ("PHASE03_REPORT.md", "PHASE04_REPORT.md", "PHASE05_REPORT.md", "PHASE06_REPORT.md", "PHASE07B_REPORT.md")
SOURCE = Path(__file__).parent


def plans():
    assoc, explain = (yaml.safe_load(file.read_bytes()) for file in (ASSOC, EXPLAIN))
    definition = schema()
    names = definition["numeric"] + definition["categorical"]
    grouped = [v for group in assoc["groups"].values() for v in group]
    if (len(grouped) != 38 or set(grouped) != set(names)
            or assoc["scope"] != explain["scope"] or explain["scope"] != "frozen_train_only"
            or tuple(explain["families"]) != tuple(FAMILIES) or tuple(explain["folds"]) != FOLDS
            or assoc["bootstrap"]["replicates"] != 2000 or explain["permutation"]["repeat"] != 5):
        raise PermissionError("Clinical-analysis scope or budget differs")
    return assoc, explain


def software():
    return {"python": sys.version.split()[0], **{name:version(name) for name in
            ("shap", "xgboost", "statsmodels", "numpy", "pandas", "scipy", "scikit-learn", "joblib", "pyarrow")}}


def implementation():
    paths = [ASSOC, EXPLAIN, PROTOCOL, ROOT / "scripts/run_phase07c.py"]
    paths += [SOURCE / name for name in (
        "phase07c_data.py", "phase07c_association.py", "phase07c_models.py",
        "phase07c_engine.py", "resumable.py", "clinical_features.py", "phase07b_metrics.py")]
    return {p.relative_to(ROOT).as_posix():sha256(p) for p in paths}


def prior_files():
    verify_history()
    snapshots = {name:sha256(OUTPUTS/name) for name in PUBLICATIONS}
    for relative in ("phase03/FEATURE_REGISTRY.csv", "phase03/FEATURE_SCHEMA.yaml",
                     "phase05/MODEL_ARTIFACT_MANIFEST.json"):
        snapshots[relative] = sha256(OUTPUTS / relative)
    return {"reports": snapshots, "phase07b": fingerprints(PRIOR)}


def seed_for(seed, *keys):
    return np.random.default_rng(np.random.SeedSequence([seed, *keys]))


def fixed_sample(frame, outer, plan):
    parts, backgrounds = [], []
    for fold in FOLDS:
        hold = outer.fold.eq(fold)
        people = np.sort(frame.loc[hold,GROUP].unique())
        rng = seed_for(plan["seed"],fold,1)
        ids = rng.choice(people,size=plan["shared_patients_per_fold"],replace=False)
        batch = pd.Series(np.arange(len(ids))//plan["patients_per_fold_batch"]+1,index=ids)
        extract = outer.loc[hold & frame[GROUP].isin(ids)].copy()
        extract["batch"] = extract[GROUP].map(batch)
        if extract[GROUP].nunique()!=len(ids) or extract.groupby(GROUP).batch.nunique().max()!=1:
            raise ValueError("Shared sample patient design differs")
        parts.append(extract)
        fitting = outer.loc[~hold]
        idx = np.sort(seed_for(plan["seed"],fold,2).choice(fitting.index.to_numpy(),
                      size=plan["background_records"],replace=False))
        backgrounds.append(fitting.loc[idx].assign(background_for=fold))
    return pd.concat(parts).sort_index(),pd.concat(backgrounds,ignore_index=True)


def published_reference():
    accepted = read_json(PRIOR/"acceptance.json")
    source = read_json(PRIOR/"MODEL_ARTIFACT_MANIFEST.json")
    loc = read_json(PRIOR/"OUTER_OOF_PREDICTIONS.LOCATION.json")
    if (not accepted["complete"] or not accepted["test_sealed"] or not accepted["governance"]["private_artifacts_untracked"]
            or accepted["artifact_manifest_sha256"]!=sha256(PRIOR/"MODEL_ARTIFACT_MANIFEST.json")
            or loc["sha256"]!=accepted["oof_sha256"] or loc["local_parquet"]!=source["oof_artifact"]
            or sha256(ROOT/loc["local_parquet"])!=loc["sha256"]):
        raise ValueError("Phase 7B acceptance and outer-OOF identity differ")
    expected = read_json(PRIOR_PLAN)["reference_parameters"]
    references = {}
    for item in source["tasks"]:
        arm = item.get("arm","")
        if not arm.startswith("REF_"):
            continue
        family,fold = arm[4:].lower(),item["outer"]
        archived = completed(source["run"],arm,fold,0)
        params = expected[family]
        if (archived!=ROOT/item["directory"] or item["weight"]!=1 or item["feature_set"]!="F0"
                or item["parameters"]!=params or item["device"]!="cpu"
                or source["fold_preprocessors"][item["preprocessor"]]["preprocessor_sha256"]!=item["preprocessor_sha256"]):
            raise ValueError("Reference estimator identity differs")
        references[family,fold] = item
    if set(references)!={(m,f) for m in FAMILIES for f in FOLDS}:
        raise ValueError("Fifteen verified reference estimators are required")
    return references,loc


class StudyData:
    def __init__(self, plan, sample=None, backgrounds=None):
        self.plan = plan
        self.frame,self.outer = train_frame()
        self.schema = schema()
        self.features = self.schema["numeric"]+self.schema["categorical"]
        maps = read_mapping(RAW/MAPPING)
        self.base = prepare(self.frame,self.schema,{k:maps[k] for k in ("admission_source_id","admission_type_id")})
        self.reference,self.loc = published_reference()
        data = pd.read_parquet(ROOT/self.loc["local_parquet"],filters=[("arm","in",[f"REF_{f.upper()}" for f in FAMILIES])])
        self.oof = {f:align_outer(self.outer,data.loc[data.arm.eq(f"REF_{f.upper()}")],f"REF_{f.upper()}")
                    for f in FAMILIES}
        self.sample,self.backgrounds = fixed_sample(self.frame,self.outer,plan)
        if sample is not None:
            pd.testing.assert_frame_equal(self.sample,sample)
            pd.testing.assert_frame_equal(self.backgrounds,backgrounds)
        self.folds = self.outer.fold.to_numpy()
        self.y = self.frame[BINARY].to_numpy()

    def model(self, family, fold):
        item = self.reference[family,fold]
        model = ROOT/item["directory"]/item["model_file"]
        pre = ROOT/item["preprocessor"]
        binding = read_json(pre/"COMPLETE.json")
        mapping = pd.read_csv(pre/"FEATURE_MAPPING.csv")
        fit = self.folds!=fold
        if (sha256(model)!=item["model_sha256"] or sha256(pre/"preprocessor.joblib")!=item["preprocessor_sha256"]
                or sha256(pre/"FEATURE_MAPPING.csv")!=binding["files"]["FEATURE_MAPPING.csv"]
                or binding["fit_sha256"]!=membership_sha(self.frame.loc[fit])
                or binding["held_sha256"]!=membership_sha(self.frame.loc[~fit])
                or set(mapping.source_field)!=set(self.features)
                or not mapping.encoded_feature.is_unique):
            raise ValueError("Reference fold model, feature mapping or fit membership changed")
        estimator = (joblib.load(model) if family=="lr" else open_model(model,family,"cpu",6))
        preprocessor = joblib.load(pre/"preprocessor.joblib")
        if preprocessor.named_steps["columns"].get_feature_names_out().tolist()!=mapping.encoded_feature.tolist():
            raise ValueError("Actual feature order differs from saved mapping")
        if family!="xgb" and list(estimator.classes_)!=[0,1]:
            raise ValueError("Reference positive label orientation differs")
        return estimator,preprocessor,mapping,item

    def held(self, fold, batch=None):
        subset = self.sample.loc[self.sample.fold.eq(fold)]
        if batch is not None:
            subset = subset.loc[subset.batch.eq(batch)]
        return subset.index.to_numpy()

    def background(self, fold):
        members = self.backgrounds.loc[self.backgrounds.background_for.eq(fold)]
        take = self.frame[ID].isin(members[ID]).to_numpy()
        if (take & (self.folds==fold)).any() or set(self.frame.loc[take,GROUP]) & set(self.frame.loc[self.folds==fold,GROUP]):
            raise ValueError("Held patients entered the background")
        return take


def dense(matrix):
    return np.asarray(matrix.toarray() if hasattr(matrix,"toarray") else matrix,dtype=np.float32,order="C")


def predict(estimator, matrix, family):
    return estimator.predict_proba(matrix)[:,1] if family=="lr" else make_prediction(
        estimator,matrix if isinstance(matrix,np.ndarray) else dense(matrix),family,6)


def replay(data):
    rows = []
    for family,fold in data.reference:
        estimator,pipeline,mapping,record = data.model(family,fold)
        held = data.folds==fold
        x = pipeline.transform(data.base.loc[held])
        p = predict(estimator,x,family)
        original = data.oof[family].loc[held]
        error = float(np.max(np.abs(p-original.probability.to_numpy())))
        if (error>data.plan["tolerance"]["replay_probability"] or
                not original.model_sha256.eq(record["model_sha256"]).all() or
                not original.preprocessor_sha256.eq(record["preprocessor_sha256"]).all()):
            raise ValueError("Reference replay does not reproduce honest outer OOF")
        rows.append({"family":family,"fold":fold,"encounters":int(held.sum()),"encoded_columns":len(mapping),
            "replay_max_abs":error,"model_sha256":record["model_sha256"],"preprocessor_sha256":record["preprocessor_sha256"]})
    return rows


def freeze():
    if LOCK.exists():
        return checked_lock()
    assoc,explain = plans()
    OUT.mkdir(parents=True,exist_ok=True)
    prior = prior_lock()
    history = prior_files()
    for name in PUBLICATIONS:
        (OUTPUTS/name).read_text(encoding="utf-8")
    registry = pd.read_csv(OUTPUTS/"phase03/FEATURE_REGISTRY.csv")
    feature_size = len(pd.read_csv(PREP/"full_train/logistic/feature_names.csv"))
    if set(registry.loc[registry.primary,"field"])!=set(v for g in assoc["groups"].values() for v in g) or feature_size!=173:
        raise ValueError("Feature registry and 173-column original schema differ")
    data = StudyData(explain)
    evidence = replay(data)
    stamp = {"development_only":True,"schema_sha256":sha256(SCHEMA_FILE),"data":prior["prior_identity"],
             "historical":history,"reference":evidence,"original_encoded_columns":feature_size,
             "oof_sha256":data.loc["sha256"],"imaging_snapshot_sha256":sha256(BASE/"prior-after.json")}
    if not (PRIVATE/"design").exists():
        with stage_directory(PRIVATE/"design") as stage:
            data.sample.to_parquet(stage/"OUTER_SHARED_SAMPLE.parquet")
            data.backgrounds.to_parquet(stage/"OUTER_BACKGROUNDS.parquet",index=False)
    else:
        pd.testing.assert_frame_equal(data.sample,pd.read_parquet(PRIVATE/"design/OUTER_SHARED_SAMPLE.parquet"))
        pd.testing.assert_frame_equal(data.backgrounds,pd.read_parquet(PRIVATE/"design/OUTER_BACKGROUNDS.parquet"))
    write_json(OUT/"PHASE07C_INTEGRITY_AUDIT.json",stamp)
    lock = {"association":assoc,"explanation":explain,"implementation":implementation(),
            "software":software(),"data":prior["prior_identity"],"scope":"frozen_train_only",
            "protocol_sha256":sha256(PROTOCOL),"audit_sha256":sha256(OUT/"PHASE07C_INTEGRITY_AUDIT.json"),
            "private_design":fingerprints(PRIVATE/"design"),"frozen_utc":now(),"study_git":git_commit()}
    write_json(LOCK,lock)
    return lock


def checked_lock():
    lock = read_json(LOCK)
    a,e = plans()
    if ((lock["association"],lock["explanation"])!=(a,e) or lock["implementation"]!=implementation()
            or lock["software"]!=software() or lock["data"]!=prior_lock()["prior_identity"]
            or lock["private_design"]!=fingerprints(PRIVATE/"design")
            or lock["audit_sha256"]!=sha256(OUT/"PHASE07C_INTEGRITY_AUDIT.json")):
        raise PermissionError("Phase 7C lock or pinned input changed")
    return lock


def load_study(lock):
    return StudyData(lock["explanation"],pd.read_parquet(PRIVATE/"design/OUTER_SHARED_SAMPLE.parquet"),
                     pd.read_parquet(PRIVATE/"design/OUTER_BACKGROUNDS.parquet"))

