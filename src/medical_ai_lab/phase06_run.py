"""Compute the six frozen mappings, then evaluate on aligned Validation predictions."""
from importlib import metadata

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .cohort import BINARY
from .core import ROOT,write_json
from .experiments import now
from .partition import GROUP,ID,describe,read_development,read_json
from .phase04_data import DUMMY,EXPECTED_COUNTS
from .phase05_data import OUT as PHASE05
from .phase06_data import AUDIT,KEYS,LOCK,MODELS,OUT,PRIVATE,check_source,checked_lock,frame_check,train_identity
from .phase06_metrics import diagnostics,fit_mapping,mapped,paired_losses,threshold_statistics
from .publication import fingerprints,stage_directory
from .uci_source import sha256

MAPS = PRIVATE/"calibrators"
EVAL = PRIVATE/"validation_evaluation"
METHODS = ("sigmoid","isotonic")


def frozen_mappings(review):
    fingerprint = read_json(MAPS/"COMPLETE.json")
    files = fingerprints(MAPS)
    files.pop("COMPLETE.json")
    if (fingerprint["lock_sha256"] != sha256(LOCK) or fingerprint["files"] != files
            or fingerprint["training_scope"] != "train_oof"):
        raise ValueError("Calibrator artifacts differ from their frozen publication")
    record = read_json(MAPS/"CALIBRATOR_MANIFEST.json")
    if set(record["models"]) != set(MODELS[1:]) or any(set(v) != set(METHODS) for v in record["models"].values()):
        raise ValueError("Unexpected saved mapping families")
    for mid, methods in record["models"].items():
        for method, row in methods.items():
            if (row["train_oof"] != review["selected_oof"][mid]
                    or row["artifact_sha256"] != files[row["filename"]] or row["method"] != method):
                raise ValueError("Calibrator training or model binding is invalid")
    return record


def fit_calibrators(review, config):
    if MAPS.exists():
        return frozen_mappings(review)
    train, expected = train_identity()
    counts = describe(train)
    record = {"training_scope":"train_oof","selection_nested":False,"fit_counts":counts,"models":{},
              "partition_sha256":review["cohort_and_split"]["split_sha256"],
              "fold_manifest_sha256":review["cohort_and_split"]["cv_manifest_sha256"],
              "tools":{name:metadata.version(name) for name in ("scikit-learn","numpy","scipy","joblib")}}
    with stage_directory(MAPS) as stage:
        for mid in MODELS[1:]:
            source = review["selected_oof"][mid]
            frame = pd.read_parquet(check_source(source))
            frame_check(frame,expected,folds=True)
            if not frame.model_id.eq(mid).all() or not frame[GROUP].isin(train[GROUP]).all():
                raise ValueError("Calibrator source contains records outside the registered Train model")
            record["models"][mid] = {}
            p,y = frame.probability.to_numpy(),frame.label.to_numpy()
            for method in METHODS:
                mapping, properties = fit_mapping(method,p,y,config)
                filename = f"{mid}_{method}.joblib"
                target = stage/filename
                joblib.dump(mapping,target,compress=3)
                before = mapped(mapping,p)
                np.testing.assert_array_equal(before,mapped(joblib.load(target),p))
                record["models"][mid][method] = properties | {
                    "method":method,"train_oof":source,"artifact_sha256":sha256(target),
                    "filename":filename,"train_records":len(frame),"reload_max_abs_difference":0.0,
                    "final_base_model_sha256":review["models"][mid]["model_sha256"]}
        record["frozen_utc"] = now()
        write_json(stage/"CALIBRATOR_MANIFEST.json",record)
        write_json(stage/"COMPLETE.json",{"files":fingerprints(stage),"lock_sha256":sha256(LOCK),
                                          "training_scope":"train_oof"})
    return frozen_mappings(review)


def read_validation(review):
    """Open Validation only after six fully published Train-only mappings exist."""
    record = frozen_mappings(review)
    validation = read_development("validation","transform")
    train, _ = train_identity()
    counts = describe(validation)
    if (tuple(counts[k] for k in ("records","patients","positive")) != EXPECTED_COUNTS["validation"]
            or any(set(train[k]) & set(validation[k]) for k in (ID,GROUP))):
        raise ValueError("Validation and Train are not isolated")
    expected = validation[[ID,GROUP]].assign(label=validation[BINARY].to_numpy())
    predictions = {}
    for mid in MODELS:
        saved = pd.read_parquet(check_source(review["validation"][mid]))
        frame_check(saved,expected)
        model = review["models"][mid]
        if (not saved.model_id.eq(mid).all() or not saved.model_sha256.eq(model["model_sha256"]).all()
                or not saved.fold.eq(0).all()):
            raise ValueError("Validation estimator identity differs")
        prep = model["preprocessor_sha256"]
        match = saved.preprocessor_sha256.isna() if prep is None else saved.preprocessor_sha256.eq(prep)
        if not match.all():
            raise ValueError("Validation preprocessing identity differs")
        predictions[mid] = saved
    return record, expected, predictions, counts


def checked_evaluation():
    checkpoint = read_json(EVAL/"COMPLETE.json")
    actual = fingerprints(EVAL)
    actual.pop("COMPLETE.json")
    if (actual != checkpoint["files"] or checkpoint["lock_sha256"] != sha256(LOCK)
            or checkpoint["mapping_sha256"] != sha256(MAPS/"COMPLETE.json")):
        raise ValueError("Phase 6 evaluation payload changed")
    return read_json(EVAL/"RESULTS.json")


def evaluate(review, config):
    if EVAL.exists():
        return checked_evaluation()
    mappings, expected, raw, counts = read_validation(review)
    phase5 = pd.read_csv(PHASE05/"FOUR_MODEL_COMPARISON.csv").set_index("model_id")
    y,groups = expected.label.to_numpy(),expected[GROUP].to_numpy()
    thresholds = np.arange(config["dca"]["start_percent"],config["dca"]["end_percent"]+1,
                           config["dca"]["step_percent"])/100
    rows,dca,technical,variants = [],[],[],{}
    with stage_directory(EVAL) as stage:
        for mid, frame in raw.items():
            p = frame.probability.to_numpy(dtype=float)
            methods = {"original":p}
            for method, spec in mappings["models"].get(mid,{}).items():
                methods[method] = mapped(joblib.load(MAPS/spec["filename"]),p)
            for method, values in methods.items():
                result = diagnostics(y,values,config["calibration_bins"])
                if method == "original":
                    for key in ("ap","auroc","brier","log_loss"):
                        np.testing.assert_allclose(result[key],phase5.loc[mid,f"validation_{key}"],atol=2e-15,rtol=0)
                record = {"model_id":mid,"method":method}
                hist,edges = np.histogram(values,bins=np.linspace(0,1,41))
                rows.append(record | result | {"hist_count":hist.tolist(),"hist_edges":edges.tolist()})
                if mid != DUMMY:
                    dca.extend(record | v for v in threshold_statistics(y,values,thresholds))
                technical.append(record | threshold_statistics(y,values,[config["reference_threshold"]])[0]
                                 | {"clinical_threshold":False})
            if mid != DUMMY:
                variants[mid] = methods
            public_identity = frame[[*KEYS,"model_sha256","preprocessor_sha256"]].copy()
            output = public_identity.assign(**methods)
            for method, spec in mappings["models"].get(mid,{}).items():
                output[f"{method}_artifact_sha256"] = spec["artifact_sha256"]
            path = stage/f"{mid}_VALIDATION_PROBABILITIES.parquet"
            output.to_parquet(path,index=False)
            pd.testing.assert_frame_equal(pd.read_parquet(path),output,check_dtype=False)
        boot = config["bootstrap"]
        estimates = paired_losses(y,groups,variants,boot["replicates"],boot["seed"])
        result = {"validation_counts":counts,"results":rows,"dca":dca,"technical":technical,
                  "paired_losses":estimates,"evaluated_utc":now(),
                  "mapping_manifest_sha256":sha256(MAPS/"CALIBRATOR_MANIFEST.json"),
                  "validation_source_hashes":{k:v["sha256"] for k,v in review["validation"].items()},
                  "test_decoded":False,"test_scored":False,"threshold_selected":False}
        write_json(stage/"RESULTS.json",result)
        write_json(stage/"COMPLETE.json",{"files":fingerprints(stage),"lock_sha256":sha256(LOCK),
                                          "mapping_sha256":sha256(MAPS/"COMPLETE.json")})
    return checked_evaluation()


def publish(result, review):
    OUT.mkdir(exist_ok=True)
    tables = OUT/"tables"
    tables.mkdir(exist_ok=True)
    summary = [{k:v for k,v in row.items() if k not in {"reliability","hist_count","hist_edges","risk_quantiles"}}
               for row in result["results"]]
    pd.DataFrame(summary).to_csv(OUT/"CALIBRATION_RESULTS.csv",index=False)
    points = pd.DataFrame(result["dca"])
    refs = points[["threshold","treat_all","treat_none"]].drop_duplicates()
    refs.to_csv(tables/"DCA_REFERENCES.csv",index=False)
    points.to_csv(OUT/"DCA_RESULTS.csv",index=False)
    pd.DataFrame(result["technical"]).to_csv(tables/"THRESHOLD_0_50_REFERENCE.csv",index=False)
    pd.DataFrame(result["paired_losses"]).to_csv(tables/"PAIRED_PATIENT_BOOTSTRAP.csv",index=False)
    pd.DataFrame([{"model_id":r["model_id"],"method":r["method"],**item}
                  for r in result["results"] for item in r["reliability"]]).to_csv(tables/"RELIABILITY.csv",index=False)
    pd.DataFrame([{"model_id":r["model_id"],"method":r["method"],"start":a,"end":b,"n":c}
                  for r in result["results"] for a,b,c in zip(r["hist_edges"],r["hist_edges"][1:],r["hist_count"])]
                 ).to_csv(tables/"RISK_DISTRIBUTION.csv",index=False)
    record = frozen_mappings(review)
    record["local_artifact_directory"] = MAPS.relative_to(ROOT).as_posix()
    record["validation_artifacts"] = {p.name:sha256(p) for p in EVAL.glob("*.parquet")}
    record["validation_directory"] = EVAL.relative_to(ROOT).as_posix()
    write_json(OUT/"CALIBRATOR_MANIFEST.json",record)
    write_json(OUT/"VALIDATION_AGGREGATES.json",result)


def run():
    lock = checked_lock()
    review = read_json(AUDIT)
    with threadpool_limits(4):
        fit_calibrators(review,lock["config"])
        result = evaluate(review,lock["config"])
    publish(result,review)
    return result
