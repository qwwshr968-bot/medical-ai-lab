"""Frozen nested partitions, candidate design and fold-specific clinical transforms."""
import os
import random
from itertools import product
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import pandas as pd
import yaml
from scipy import sparse
from sklearn.model_selection import StratifiedGroupKFold

from .clinical_features import PREP, SCHEMA_FILE, feature_names, make_preprocessor, prepare, schema
from .cohort import BINARY
from .core import OUTPUTS, ROOT, canonical, digest, git_commit, write_json
from .experiments import now
from .partition import CV_FILE, GROUP, ID, SPLIT, describe, read_cv, read_development, read_json
from .phase04_data import DUMMY, LR
from .phase05_data import BASE, OUT as PHASE05, RF, XGB, checked_lock as phase05_lock
from .phase06_data import AUDIT as PHASE06_AUDIT, OUT as PHASE06, check_source, checked_lock as phase06_lock, frame_check
from .phase06_run import checked_evaluation
from .publication import fingerprints, stage_directory, sync_file
from .resumable import NESTED
from .uci_audit import read_mapping
from .uci_source import MAPPING, RAW, sha256

OUT = OUTPUTS / "phase07b"
LOCK = OUT / "PHASE07B_CONFIG_LOCK.json"
MANIFEST = OUT / "EXPERIMENT_MANIFEST.json"
PARTS = NESTED / "partitions"
CONFIG = ROOT / "configs/phase07b_nested.yaml"
FEATURES = ROOT / "configs/phase07b_feature_variants.yaml"
PROTOCOL = ROOT / "docs/PHASE07B_NESTED_PROTOCOL.md"
FAMILIES = {"lr":"logistic","rf":"random_forest","xgb":"xgboost"}
ARMS = {"A_XGB":"xgb","B_LR":"lr","B_XGB":"xgb","C_LR":"lr","C_XGB":"xgb",
        "REF_LR":"lr","REF_RF":"rf","REF_XGB":"xgb"}
MODEL_ID = {"lr":LR,"rf":RF,"xgb":XGB}


def effective_design():
    cfg = yaml.safe_load(CONFIG.read_bytes())
    if (cfg["seed"],cfg["outer_folds"],cfg["inner_folds"],cfg["weights"],cfg["xgb_local_count"],
            cfg["bootstrap_replicates"],cfg["outer_workers"],cfg["train_scope"],cfg["sampling"],cfg["test"]) != (
            42,5,3,[1.,1.5,2.,3.],6,2000,1,"frozen_train_only","natural","sealed"):
        raise PermissionError("Design differs from the authorized nested scope")
    if any(cfg[k] for k in ("early_stopping","formal_calibration","base_training_final")):
        raise PermissionError("Forbidden additional fitting or early stopping")
    return cfg


def feature_design():
    parent = schema()
    design = yaml.safe_load(FEATURES.read_bytes())
    numerical = set(parent["numeric"])
    categorical = set(parent["categorical"])
    if len(numerical | categorical)!=38 or not design["preserve_all_parent_fields"]:
        raise ValueError("Original clinical feature identity changed")
    if set(design["F1"]["numeric"]) != {"prior_inpatient_log1p","prior_emergency_log1p"}:
        raise ValueError("Unexpected nonlinear feature")
    for item in design["F1"]["numeric"].values():
        if item["source"] not in {"number_inpatient","number_emergency"} or item["transform"]!="log1p":
            raise ValueError("Only verified utilization counts admit this conversion")
    approved = {"age_prior_inpatient":("age_interval_by_prior_inpatient_any",["age","number_inpatient"]),
                "prior_ed_by_prior_inpatient":("previous_use_flags",["number_emergency","number_inpatient"]),
                "medication_prior_inpatient":("medication_by_prior_inpatient_any",["diabetesMed","number_inpatient"])}
    actual = {name:(item["transform"],item["sources"]) for name,item in design["F2"]["categorical"].items()}
    if actual!=approved or len(actual)>10 or set(actual) & (numerical | categorical):
        raise ValueError("Unapproved raw-semantics interaction")
    if (design["F0"]["numeric"] or design["F0"]["categorical"] or design["F1"]["categorical"]
            or design["F2"]["numeric"] or not design["missingness_indicator"].startswith("excluded as duplicate")):
        raise ValueError("Altered original input or duplicate measurement indicator")
    return parent,design


def checked_count(values):
    values = pd.to_numeric(values,errors="raise")
    observed = values.dropna()
    if not np.isfinite(observed).all() or observed.lt(0).any() or (observed%1!=0).any():
        raise ValueError("Utilization must be a nonnegative count")
    return values


def count_state(values):
    valid = checked_count(values)
    return pd.Series(np.select([valid.isna(),valid.gt(0)],["Unknown","Any"],default="None"),index=valid.index)


def project(base,design,variant):
    if variant not in ("F0","F1","F2"):
        raise PermissionError("Unsupported feature variant")
    selected = base.copy()
    row = design[variant]
    for name,definition in dict(row["numeric"]).items():
        selected[name] = np.log1p(checked_count(base[definition["source"]])).astype("float32")
    for name,definition in dict(row["categorical"]).items():
        left,right = definition["sources"]
        status = count_state(base[left]) if left=="number_emergency" else base[left].astype(str)
        second = count_state(base[right])
        selected[name] = status + " | prior inpatient " + second
    return selected


def train_frame():
    frame = read_development("train","fit")
    outer = read_cv()
    pd.testing.assert_frame_equal(outer[[ID,GROUP]],frame[[ID,GROUP]],check_dtype=False)
    actual = describe(frame)
    if (actual["records"],actual["patients"],actual["positive"]) != (63303,45249,7054):
        raise ValueError("Frozen Train counts differ")
    return frame,outer.assign(label=frame[BINARY].to_numpy())


def inner_labels(outer,seed):
    rows = []
    summary = []
    for number in range(1,6):
        training = outer.loc[outer.fold.ne(number)].reset_index(drop=True)
        labels = np.zeros(len(training),dtype=np.int8)
        for inner,(i,v) in enumerate(StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=seed).split(
                np.zeros(len(training)),training.label,training[GROUP]),1):
            fit,held = training.iloc[i],training.iloc[v]
            if set(fit[GROUP])&set(held[GROUP]) or labels[v].any():
                raise ValueError("Groups cross a nested inner fold")
            labels[v] = inner
            summary.append({"outer":number,"inner":inner,"fit":int(len(i)),"held":int(len(v)),
                            "fit_events":int(fit.label.sum()),"held_events":int(held.label.sum()),
                            "fit_patients":int(fit[GROUP].nunique()),"held_patients":int(held[GROUP].nunique())})
        if set(labels)!= {1,2,3} or set(training[GROUP])&set(outer.loc[outer.fold.eq(number),GROUP]):
            raise ValueError("Invalid inner or outer patient coverage")
        rows.append(training.assign(outer=number,inner=labels))
    return pd.concat(rows,ignore_index=True),summary


def load_partition(config,outer):
    file = PARTS/"INNER_FOLDS.parquet"
    if not file.exists() or sha256(file)!=config["inner_manifest_sha256"]:
        raise ValueError("Inner member manifest no longer matches its freeze")
    inner = pd.read_parquet(file)
    for fold,agg in inner.groupby("outer",sort=True):
        expected = outer.loc[outer.fold.ne(fold)]
        columns = [ID,GROUP,"label","fold"]
        pd.testing.assert_frame_equal(expected[columns].reset_index(drop=True),agg[columns].reset_index(drop=True),
                                      check_dtype=False)
        if (set(agg.inner)!={1,2,3} or agg.groupby(GROUP).inner.nunique().max()!=1
                or set(agg[GROUP]) & set(outer.loc[outer.fold.eq(fold),GROUP])):
            raise ValueError("Inner partition identity is not isolated")
    if set(inner.outer)!=set(range(1,6)):
        raise ValueError("Missing outer fold")
    return inner


def candidate_design(cfg,baseline):
    dims = cfg["xgb_local_space"]
    reference = {k:baseline["xgb"][k] for k in dims}
    grid = [dict(zip(dims,values,strict=True)) for values in product(*dims.values())]
    grid.remove(reference)
    sample = [reference,*random.Random(cfg["seed"]).sample(grid,5)]
    candidates = {
        "A_XGB":[{"id":f"A{i}","feature":"F0","weight":1.,"overrides":params}
                 for i,params in enumerate(sample)],
    }
    for arm in ("B_LR","B_XGB"):
        candidates[arm] = [{"id":f"W{i}","feature":"F0","weight":weight,"overrides":{}}
                           for i,weight in enumerate(cfg["weights"])]
    for arm in ("C_LR","C_XGB"):
        candidates[arm] = [{"id":name,"feature":name,"weight":1.,"overrides":{}}
                           for name in ("F0","F1","F2")]
    return candidates


def historical_files():
    return {path.name:fingerprints(path) for path in (BASE,PHASE05,PHASE06)} | {
        name:sha256(OUTPUTS/name) for name in ("PHASE04_REPORT.md","PHASE05_REPORT.md","PHASE06_REPORT.md")}


def prior_evidence():
    phase06_lock()
    checked_evaluation()
    previous = phase05_lock()
    old = read_json(PHASE06_AUDIT)
    for model in (DUMMY,LR,RF,XGB):
        check_source(old["selected_oof"][model])
        path = ROOT/old["models"][model]["model_path"]
        if sha256(path)!=old["models"][model]["model_sha256"]:
            raise ValueError("Frozen baseline model hash differs")
    source_files = [OUTPUTS/f"PHASE0{idx}_REPORT.md" for idx in (4,5,6)]
    source_files += [OUTPUTS/"phase03/FEATURE_REGISTRY.csv",SCHEMA_FILE,
        PHASE05/"FOUR_MODEL_COMPARISON.csv",PHASE05/"RF_MODEL_SELECTION.json",PHASE05/"XGB_MODEL_SELECTION.json",
        PHASE06/"02_CALIBRATION_REPORT.md",PHASE06/"03_DCA_REPORT.md",
        PHASE06/"04_MODEL_OPTIMIZATION_ASSESSMENT.md",PHASE06/"MODEL_OPTIMIZATION_ASSESSMENT.json"]
    for path in source_files:
        path.read_text(encoding="utf-8-sig")
    return previous,{p.relative_to(ROOT).as_posix():sha256(p) for p in source_files}


def checksum_files():
    files = [CONFIG,FEATURES,PROTOCOL,SCHEMA_FILE,ROOT/"scripts/run_phase07b.py"]
    modules = ("phase07b_data.py","phase07b_run.py","phase07b_tasks.py","phase07b_metrics.py","resumable.py",
               "clinical_features.py","phase05_tasks.py","phase05_probe.py","publication.py","partition.py",
               "phase04_metrics.py","phase06_metrics.py")
    files += [ROOT/"src/medical_ai_lab"/name for name in modules]
    return {p.relative_to(ROOT).as_posix():sha256(p) for p in files}


def freeze():
    if LOCK.exists():
        return checked_lock()
    cfg = effective_design()
    fields,variants = feature_design()
    prior,src = prior_evidence()
    frame,outer = train_frame()
    inner,counts = inner_labels(outer,cfg["seed"])
    archive = read_json(PHASE06_AUDIT)
    for mid in (DUMMY,LR,RF,XGB):
        predictions = pd.read_parquet(check_source(archive["selected_oof"][mid]))
        frame_check(predictions,outer,folds=True)
        if not predictions.model_id.eq(mid).all():
            raise ValueError("Historical OOF model differs")
    if not PARTS.exists():
        with stage_directory(PARTS) as stage:
            inner.to_parquet(stage/"INNER_FOLDS.parquet",index=False)
            pd.testing.assert_frame_equal(pd.read_parquet(stage/"INNER_FOLDS.parquet"),inner,check_dtype=False)
            write_json(stage/"SUMMARY.json",{"folds":counts})
    else:
        pd.testing.assert_frame_equal(pd.read_parquet(PARTS/"INNER_FOLDS.parquet"),inner,check_dtype=False)
        if read_json(PARTS/"SUMMARY.json")["folds"] != counts:
            raise ValueError("Existing freeze candidate differs from reconstructed memberships")
    p4 = read_json(BASE/"PHASE04_CONFIG_LOCK.json")
    lr = read_json(BASE/"LR_MODEL_SELECTION.json")
    baseline = {"lr":p4["config"]["logistic"] | {"C":lr["selected_c"]}}
    for family in ("rf","xgb"):
        choice = read_json(PHASE05/f"{family.upper()}_MODEL_SELECTION.json")
        baseline[family] = prior["config"][family]["fixed"] | choice["parameters"]
    probe = read_json(OUT/"DEVICE_PROBE.json")
    if not probe["synthetic_only"] or probe["selected"] not in {"cpu","cuda"}:
        raise ValueError("Missing fixed device evidence")
    cfg |= {"device":probe["selected"],"inner_manifest_sha256":sha256(PARTS/"INNER_FOLDS.parquet"),
            "outer_manifest_sha256":sha256(SPLIT/CV_FILE),"split_sha256":prior["identity"]["data"]["split_sha256"],
            "feature_variant_sha256":sha256(FEATURES)}
    candidates = candidate_design(cfg,baseline)
    write_json(MANIFEST,{"candidates":candidates, "reference_parameters":baseline,"arms":ARMS,
                         "nested":{"outer":5,"inner":3,"fit_tasks":340},"inner_membership":counts})
    write_json(OUT/"HISTORICAL_FINGERPRINTS.json",historical_files())
    registry = pd.read_csv(OUTPUTS/"phase03/FEATURE_REGISTRY.csv")
    locked = registry.loc[registry.primary].copy()
    original = fields["numeric"]+fields["categorical"]
    if set(locked.field)!=set(original):
        raise ValueError("Registry and original predictor allowlist differ")
    encoded = pd.read_csv(PREP/"full_train/logistic/feature_names.csv")
    if len(encoded)!=173 or set(encoded.source_field)!=set(original):
        raise ValueError("Original encoded feature registry differs")
    for family in ("random_forest","xgboost"):
        names = pd.read_csv(PREP/"full_train"/family/"feature_names.csv")
        if not names.equals(encoded):
            raise ValueError("Original encoded names differ across model pathways")
    locked["source_storage_type"] = locked.field.map(lambda key:str(frame[key].dtype))
    locked["approved_semantic_type"] = np.where(locked.field.isin(fields["numeric"]),"numeric","categorical")
    locked["encoded_columns"] = locked.field.map(encoded.groupby("source_field").size())
    locked.to_csv(OUT/"FEATURE_IDENTITY_AUDIT.csv",index=False)
    encoded.to_csv(OUT/"ORIGINAL_173_FEATURES.csv",index=False)
    write_json(OUT/"FEATURE_VARIANTS.json",variants)
    binding = {"config":cfg,"config_sha256":digest(canonical(cfg)),"study_git":git_commit(),"frozen_utc":now(),
               "historical_sha256":sha256(OUT/"HISTORICAL_FINGERPRINTS.json"),"prior_files":src,
               "prior_identity":prior["identity"]["data"],"prior_lock_sha256":sha256(PHASE05/"PHASE05_CONFIG_LOCK.json"),
               "manifest_sha256":sha256(MANIFEST),"device_probe_sha256":sha256(OUT/"DEVICE_PROBE.json"),
               "implementation":checksum_files(),"software":prior["identity"]["software"]}
    with NamedTemporaryFile(dir=OUT,suffix=".tmp",delete=False) as stream:
        temporary = OUT/os.path.basename(stream.name)
    try:
        write_json(temporary,binding)
        sync_file(temporary)
        os.link(temporary,LOCK)
    finally:
        temporary.unlink()
    return binding


def checked_lock():
    lock = read_json(LOCK)
    cfg = lock["config"]
    approved = effective_design()
    if ({k:cfg[k] for k in approved} != approved or lock["config_sha256"]!=digest(canonical(cfg))
            or lock["implementation"]!=checksum_files() or sha256(MANIFEST)!=lock["manifest_sha256"]
            or sha256(OUT/"DEVICE_PROBE.json")!=lock["device_probe_sha256"]
            or sha256(OUT/"HISTORICAL_FINGERPRINTS.json")!=lock["historical_sha256"]):
        raise PermissionError("Phase 7B immutable configuration, code or manifest drift")
    data = phase05_lock()["identity"]["data"]
    if data!=lock["prior_identity"] or sha256(PARTS/"INNER_FOLDS.parquet")!=cfg["inner_manifest_sha256"]:
        raise PermissionError("Frozen split or inner assignments changed")
    return lock


def membership_sha(rows):
    payload = rows[[ID,GROUP,BINARY]].to_csv(index=False,lineterminator="\n").encode("utf-8")
    return digest(payload)


class NestedData:
    def __init__(self,lock):
        self.frame,self.outer = train_frame()
        self.lock = lock
        self.inner = load_partition(lock["config"],self.outer)
        self.parent,self.design = feature_design()
        mapping = read_mapping(RAW/MAPPING)
        self.base = prepare(self.frame,self.parent,{k:mapping[k] for k in ("admission_source_id","admission_type_id")})
        self.cache = {}
        self.current_outer = None

    def masks(self,outer,inner):
        outer_held = self.outer.fold.eq(outer).to_numpy()
        if inner:
            held = self.frame[ID].isin(self.inner.loc[self.inner.outer.eq(outer)&self.inner.inner.eq(inner),ID]).to_numpy()
            fit = ~(outer_held | held)
            if (outer_held & held).any():
                raise ValueError("Outer evaluation entered an inner fold")
        else:
            held,fit = outer_held,~outer_held
        for key in (ID,GROUP):
            if set(self.frame.loc[fit,key])&set(self.frame.loc[held,key]):
                raise ValueError("Patient or encounter overlap across model fit and held rows")
        return fit,held

    def encode(self,outer,inner,family,variant):
        if self.current_outer!=outer:
            self.cache.clear()
            self.current_outer=outer
        key = (outer,inner,family,variant)
        if key in self.cache:
            return self.cache[key]
        fitted,held = self.masks(outer,inner)
        columns = self.parent | {"numeric":self.parent["numeric"]+list(self.design[variant]["numeric"]),
                                 "categorical":self.parent["categorical"]+list(self.design[variant]["categorical"])}
        values = project(self.base,self.design,variant)
        best = NESTED/"transforms"/f"o{outer}_i{inner}_{family}_{variant}"
        expected = {"outer":outer,"inner":inner,"family":family,"feature_set":variant,
                    "fit_sha256":membership_sha(self.frame.loc[fitted]),"held_sha256":membership_sha(self.frame.loc[held]),
                    "config_lock_sha256":sha256(LOCK),"fit_count":int(fitted.sum()),"held_count":int(held.sum())}
        if not best.exists():
            transformer = make_preprocessor(FAMILIES[family],columns)
            transformer.fit(values.loc[fitted])
            with stage_directory(best) as stage:
                joblib.dump(transformer,stage/"preprocessor.joblib")
                names = feature_names(transformer,columns)
                names.to_csv(stage/"FEATURE_MAPPING.csv",index=False)
                write_json(stage/"COMPLETE.json",expected | {"files":fingerprints(stage),
                                                           "encoded_features":len(names)})
        note = read_json(best/"COMPLETE.json")
        bag = fingerprints(best)
        del bag["COMPLETE.json"]
        if note["files"]!=bag or any(note[k]!=v for k,v in expected.items()):
            raise PermissionError("Transformer fit identity or payload changed")
        pipeline = joblib.load(best/"preprocessor.joblib")
        x,v = (pipeline.transform(values.loc[index]) for index in (fitted,held))
        if any(not sparse.issparse(m) or m.shape[1]!=note["encoded_features"] for m in (x,v)):
            raise ValueError("Unexpected feature encoding width or sparsity")
        if family!="lr":
            x,v = [np.asarray(item.toarray(),dtype=np.float32,order="C") for item in (x,v)]
        record = note | {"path":best.relative_to(ROOT).as_posix(),"preprocessor_sha256":bag["preprocessor.joblib"]}
        self.cache[key] = (x,v,record)
        return self.cache[key]
