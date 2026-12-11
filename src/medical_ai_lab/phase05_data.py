"""Frozen ensemble configuration, Phase 4 evidence and restricted predictors."""
import os
import random
import shutil
import subprocess
from importlib import metadata
from itertools import product
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import pandas as pd
import psutil
import yaml
from scipy import sparse

from .clinical_features import PREP, feature_names, prepare
from .cohort import BINARY
from .core import OUTPUTS, ROOT, canonical, digest, git_commit, write_json
from .experiments import now
from .partition import GROUP, ID, describe, read_development, read_json
from .phase04_data import DUMMY, LR, EXPECTED_COUNTS, Train, check_lock as baseline_lock
from .phase04_metrics import score
from .phase04_run import completed as baseline_checkpoint
from .publication import fingerprints, sync_file
from .uci_source import sha256

OUT = OUTPUTS / "phase05"
CONFIG = ROOT / "configs" / "phase05_ensemble.yaml"
APPROVED_DESIGN = "5410fe5097a7947245d2c4547e6885e1e0372db34b6b981a0b76707acec769d2"
PROTOCOL = ROOT / "docs" / "PHASE05_EXPERIMENT_PROTOCOL.md"
LOCK = OUT / "PHASE05_CONFIG_LOCK.json"
BASE = OUTPUTS / "phase04"
RF, XGB = "M02_RandomForest", "M03_XGBoost"
MODELS = {"rf": RF, "xgb": XGB}
PATHS = {"rf": "random_forest", "xgb": "xgboost"}


def design():
    if sha256(CONFIG) != APPROVED_DESIGN:
        raise PermissionError("Candidate search design differs from the approved configuration")
    config = yaml.safe_load(CONFIG.read_bytes())
    if (config["scope"], config["candidates"], config["seed"], config["folds"], config["sampling"],
            config["test"], config["early_stopping"], config["outer_workers"]) != (
            "phase05_ensembles", 24, 42, 5, "natural", "sealed", False, 1):
        raise PermissionError("Unsupported ensemble design")
    for key, forbidden in (("rf", {"class_weight": None, "warm_start": False, "bootstrap": True, "oob_score": False}),
                           ("xgb", {"scale_pos_weight": 1, "tree_method": "hist", "objective": "binary:logistic"})):
        family = config[key]
        if any(family["fixed"].get(k, object()) != value for k, value in forbidden.items()):
            raise PermissionError("Sampling or model protocol differs from the authorization")
        if set(family["space"]) & set(family["fixed"]) or set(family["space"]) != set(family["reference"]):
            raise PermissionError("Fixed parameters cannot also be searched")
    return config


def candidates(config, family):
    space = config[family]["space"]
    reference = config[family]["reference"]
    grid = [dict(zip(space, values, strict=True)) for values in product(*space.values())]
    grid.remove(reference)
    samples = random.Random(config["seed"]).sample(grid, config["candidates"]-1)
    return [{"trial": f"{family}_{i:02d}", "reference": i == 0, "parameters": params}
            for i, params in enumerate([reference, *samples])]


def checksum_files():
    files = [CONFIG, PROTOCOL, ROOT / "scripts/run_phase05.py"]
    files.extend(ROOT / "src/medical_ai_lab" / name for name in (
        "phase05_data.py", "phase05_probe.py", "phase05_run.py", "phase05_tasks.py"))
    files.extend(ROOT / "src/medical_ai_lab" / name for name in (
        "resumable.py", "phase04_metrics.py", "clinical_features.py", "partition.py", "publication.py"))
    return {file.relative_to(ROOT).as_posix(): sha256(file) for file in files}


def phase04_evidence(base, *, deep=False):
    accept = read_json(BASE / "acceptance.json")
    manifest = read_json(BASE / "MODEL_ARTIFACT_MANIFEST.json")
    selection = read_json(BASE / "LR_MODEL_SELECTION.json")
    inputs = [BASE / name for name in ("acceptance.json", "MODEL_ARTIFACT_MANIFEST.json", "LR_MODEL_SELECTION.json",
                                     "VALIDATION_MODEL_COMPARISON.csv", "PHASE04_CONFIG_LOCK.json")]
    inputs.append(OUTPUTS / "PHASE04_REPORT.md")
    if (not accept["complete"] or not accept["sealed_test"] or accept["test_transformed"] or accept["test_scored"]
            or accept["lr_cv_fits"] != 35 or accept["unconverged_models"] or accept["tests"]["passed"] != 110
            or accept["real_fit_count"] != 42 or accept["largest_reload_prediction_difference"]
            or accept["report_sha256"] != sha256(inputs[-1])
            or accept["model_manifest_sha256"] != sha256(inputs[1])
            or accept["config_lock_sha256"] != sha256(inputs[-2])
            or selection["selected_c"] != accept["selected_c"]):
        raise ValueError("Phase 4 result provenance or final model checks failed")
    for file in inputs[2:4]:
        if sha256(file) != accept["aggregate_files"][file.name]:
            raise ValueError("Phase 4 aggregates changed")
    run = manifest["run"]
    payload = {"files": {p.name: sha256(p) for p in inputs}, "run": run, "selected_lr_c": selection["selected_c"],
               "validation_ap": {k: v["validation"]["ap"] for k,v in accept["model_comparison"].items()}}
    if deep:
        selection_path = baseline_checkpoint(run, "selection")
        validation_path = baseline_checkpoint(run, "validation")
        train = Train(base["identity"])
        folds = read_json(selection_path / "folds.json")["folds"]
        lr_rows = [row for row in folds if row["model_id"] == LR]
        if len(lr_rows) != 35 or not all(row["converged"] for row in lr_rows):
            raise ValueError("Phase 4 fold results incomplete")
        for model, name in ((DUMMY, "dummy_prior"), (LR, f"lr_c_{selection['selected_c']:g}")):
            pred = pd.read_parquet(selection_path / f"oof_{name}.parquet")
            keys = [ID, GROUP, "fold", "label"]
            pd.testing.assert_frame_equal(pred[keys], train.expected[keys], check_dtype=False)
            val = pd.read_parquet(validation_path / f"{model}_validation.parquet")
            curr = accept["model_comparison"][model]["validation"]
            if not val[ID].is_unique or len(val) != 13557 or score(val.label, val.probability)["ap"] != curr["ap"]:
                raise ValueError("Saved Phase 4 prediction score or scope differs")
            m = next(row for row in manifest["final_models"] if row["model_id"] == model)
            path = ROOT / m["model_path"]
            if sha256(path) != m["model_sha256"] or m["max_reload_prediction_difference"] != 0:
                raise ValueError("Phase 4 model hash or reload agreement failed")
            estimator = joblib.load(path)
            x = np.zeros((len(train.frame), 1)) if model == DUMMY else train.encode(0)[0]
            loaded = estimator.predict_proba(x)[:, 1]
            if not np.isfinite(loaded).all() or estimator.get_params() != m["parameters"]:
                raise ValueError("Phase 4 model cannot be restored")
        for task in manifest["tasks"]:
            path = baseline_checkpoint(run, task["trial"], task["fold"])
            if sha256(path / "COMPLETE.json") != task["checkpoint_sha256"]:
                raise ValueError("Phase 4 checkpoint hash differs")
    return payload


def identity(config, *, deep=False):
    base = baseline_lock()
    previous = phase04_evidence(base, deep=deep)
    evidence = read_json(OUT / "DEVICE_PROBE.json")
    if not evidence["synthetic_only"] or evidence["selected"] not in {"cpu", "cuda"}:
        raise ValueError("Missing synthetic device evidence")
    rf_probe = OUT / "RF_REPRESENTATION_PROBE.json"
    evidence_rf = read_json(rf_probe)
    if not evidence_rf["synthetic_only"] or evidence_rf["max_probability_difference"] > config["reload_absolute_tolerance"]["rf"]:
        raise ValueError("Missing evidence for dense RF execution")
    return {"rf_representation_probe_sha256": sha256(rf_probe), "previous": previous, "data": {k:v for k,v in base["identity"].items() if k not in {
                "implementation", "software"}}, "probe_sha256": sha256(OUT / "DEVICE_PROBE.json"),
            "software": base["identity"]["software"] | {"xgboost": metadata.version("xgboost")},
            "implementation": checksum_files()}


def freeze():
    if LOCK.exists():
        return checked_lock()
    config = design()
    binds = identity(config, deep=True)
    device = read_json(OUT / "DEVICE_PROBE.json")["selected"]
    cfg = config | {"device": device}
    manifests = {}
    for family in MODELS:
        filename = f"{family.upper()}_TRIAL_MANIFEST.json"
        path = OUT / filename
        write_json(path, {"model_id": MODELS[family], "method": "Python random.Random(42).sample over ordered Cartesian grid excluding reference",
                          "trials": candidates(config, family)})
        manifests[family] = sha256(path)
    shutil.copyfile(CONFIG, OUT / CONFIG.name)
    for name in ("PHASE05_EXPERIMENT_PROTOCOL.md", "02_PHASE05_EXPERIMENT_PROTOCOL.md"):
        shutil.copyfile(PROTOCOL, OUT / name)
    write_json(OUT / "HISTORICAL_PHASE04_FINGERPRINTS.json", fingerprints(BASE))
    record = {"state": "frozen_before_first_fit", "created_utc": now(), "source_git": git_commit(), "config": cfg,
              "config_sha256": digest(canonical(cfg)), "trial_manifests": manifests, "identity": binds,
              "before_resources": {"logical_cpus": psutil.cpu_count(), "ram_available": psutil.virtual_memory().available,
                                   "disk_free": psutil.disk_usage(str(ROOT)).free}}
    with NamedTemporaryFile(dir=OUT, suffix=".tmp", delete=False) as stream:
        temp = OUT / os.path.basename(stream.name)
    try:
        write_json(temp, record)
        sync_file(temp)
        os.link(temp, LOCK)
    finally:
        temp.unlink()
    return record


def checked_lock():
    cfg = design()
    lock = read_json(LOCK)
    device = read_json(OUT / "DEVICE_PROBE.json")["selected"]
    evidence = identity(cfg)
    # The nested engine extends the shared router. Historical Phase 5
    # verification uses the exact original source for these two files.
    archived_source = "15c887d679c5098e28f97ca7ca816e3d13332eba"
    for name in ("phase05_data.py", "resumable.py"):
        path = f"src/medical_ai_lab/{name}"
        if evidence["implementation"][path] != lock["identity"]["implementation"][path]:
            accepted = read_json(OUT / "acceptance.json")
            if not accepted["complete"] or lock["source_git"] != archived_source:
                raise PermissionError("Unrecognized Phase 5 archival source")
            data = subprocess.check_output(["git", "show", f"{archived_source}:{path}"], cwd=ROOT)
            evidence["implementation"][path] = digest(data)
    if (lock["state"] != "frozen_before_first_fit" or lock["config"] != cfg | {"device": device}
            or lock["config_sha256"] != digest(canonical(lock["config"])) or lock["identity"] != evidence):
        raise PermissionError("Ensemble configuration, data, code or device drift")
    for family in MODELS:
        path = OUT / f"{family.upper()}_TRIAL_MANIFEST.json"
        if sha256(path) != lock["trial_manifests"][family] or read_json(path)["trials"] != candidates(cfg, family):
            raise PermissionError("Locked trial manifest differs")
    return lock


def representation(matrix, family):
    if family not in MODELS or not sparse.issparse(matrix):
        raise ValueError("Expected a frozen sparse transformer output for an authorized model")
    return np.ascontiguousarray(matrix.toarray(), dtype=np.float32)


class EnsembleTrain(Train):
    def tree_preprocessor(self, family, fold):
        relative = f"{'full_train' if fold == 0 else f'fold_{fold}'}/{PATHS[family]}/preprocessor.joblib"
        expected = self.identity["preprocessing_files"][relative]
        if sha256(PREP / relative) != expected:
            raise ValueError("Frozen tree transformer hash mismatch")
        return joblib.load(PREP / relative), relative, expected

    def matrix(self, family, fold):
        key = (family, fold)
        if key in self._encoded:
            return self._encoded[key]
        fitted, held = self.masks(fold)
        if self._projection is None:
            self._projection = prepare(self.frame, self.definition, self.maps)
        transformer, relative, checksum = self.tree_preprocessor(family, fold)
        sample = self._projection.loc[fitted]
        columns = transformer.named_steps["columns"]
        numeric = columns.named_transformers_["numeric"]
        encoder = columns.named_transformers_["categorical"]
        medians = sample[self.definition["numeric"]].median().fillna(0).to_numpy()
        np.testing.assert_allclose(numeric.named_steps["median"].statistics_, medians)
        if (numeric.named_steps["scaler"] != "passthrough" or encoder.drop is not None
                or encoder.handle_unknown != "ignore" or not encoder.sparse_output
                or not all(np.array_equal(categories, sorted(sample[name].unique()))
                           for name, categories in zip(self.definition["categorical"], encoder.categories_, strict=True))):
            raise ValueError("Frozen transformer does not match fitted-fold categories or numeric semantics")
        names = feature_names(transformer, self.definition)
        saved = pd.read_csv((PREP / relative).with_name("feature_names.csv"))
        x = transformer.transform(sample)
        v = transformer.transform(self._projection.loc[held]) if fold else None
        if not saved.equals(names) or x.shape != (int(fitted.sum()), len(names)):
            raise ValueError("Fold matrix shape or feature order differs from registry")
        if fold == 0 and (len(names) != 173 or (x != sparse.load_npz((PREP / relative).with_name("train.npz"))).nnz):
            raise ValueError("Full Train transformation differs from frozen artifact")
        if family == "xgb":
            np.testing.assert_allclose(x[:, :len(medians)].toarray(),
                sample[self.definition["numeric"]].fillna(dict(zip(self.definition["numeric"], medians))).to_numpy())
        result = (representation(x, family), representation(v, family) if fold else None, names, relative, checksum)
        self._encoded[key] = result
        return result

    def validation_matrices(self):
        frame = read_development("validation", "transform")
        counts = describe(frame)
        if (tuple(counts[k] for k in ("records","patients","positive")) != EXPECTED_COUNTS["validation"]
                or not frame[ID].is_unique or any(set(frame[k]) & set(self.frame[k]) for k in (ID,GROUP))):
            raise ValueError("Independent Validation membership changed")
        projection = prepare(frame, self.definition, self.maps)
        matrices = {}
        for family in MODELS:
            pipeline, relative, _ = self.tree_preprocessor(family, 0)
            x = pipeline.transform(projection)
            if (x != sparse.load_npz((PREP / relative).with_name("validation.npz"))).nnz:
                raise ValueError("Saved Validation matrix differs")
            matrices[family] = representation(x, family)
        return frame, matrices
