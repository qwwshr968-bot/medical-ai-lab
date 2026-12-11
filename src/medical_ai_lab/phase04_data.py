"""Formal baseline authorization, provenance and restricted development inputs."""
import os
import platform
import subprocess
from importlib import metadata
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import pandas as pd
import psutil
import yaml
from scipy import sparse

from .clinical_features import PREP, feature_names, prepare, rule_hash, schema
from .cohort import BINARY
from .core import OUTPUTS, ROOT, canonical, digest, git_commit, write_json
from .experiments import now
from .partition import CV_FILE, GROUP, ID, PHASE03, SPLIT, describe, read_cv, read_development
from .partition import read_json, verify_lineage, verify_split
from .publication import sync_file
from .uci_audit import read_mapping
from .uci_source import MAPPING, RAW, sha256

OUTPUT = OUTPUTS / "phase04"
AUDIT = OUTPUTS / "audit_phase03"
LOCK = OUTPUT / "PHASE04_CONFIG_LOCK.json"
CONFIG = ROOT / "configs" / "phase04_baseline.yaml"
APPROVED_CONFIG = "ca92e696eba8d7ddc0f49875382d4d801d231712b46f28e0a8ba06e66155feb3"
AUDITED_COMMIT = "5cb4fdf64aa0b67feeef2328efdba85e1d0afe03"
DUMMY, LR = "M00_Dummy_Prior", "M01_LR_L2"
EXPECTED_COUNTS = {"train": (63303, 45249, 7054), "validation": (13557, 9696, 1524),
                   "test": (13514, 9696, 1492)}
AUDIT_FILES = ("INDEPENDENT_AUDIT_REPORT.md", "AUDIT_FINDINGS.csv", "AUDIT_SUMMARY.json")
CODE = ("phase04_data.py", "phase04_metrics.py", "phase04_run.py", "resumable.py",
        "partition.py", "clinical_features.py", "publication.py", "cohort.py", "core.py",
        "uci_source.py", "uci_audit.py", "uci_schema.py")


def approved_config():
    if sha256(CONFIG) != APPROVED_CONFIG:
        raise PermissionError("Effective Phase 4 configuration differs from the approved bytes")
    return yaml.safe_load(CONFIG.read_bytes())


def preflight():
    config = approved_config()
    summary = read_json(AUDIT / "AUDIT_SUMMARY.json")
    counts = {"P0": 0, "P1": 1, "P2": 4, "P3": 3}
    if (summary["audited_commit"] != AUDITED_COMMIT or summary["verdict"] != "CONDITIONAL PASS"
            or summary["counts"] != counts or summary["formal_source_modified"]
            or summary["real_classifier_trained"] or summary["test_rows_scored"]):
        raise PermissionError("Independent audit does not authorize this baseline")
    findings = pd.read_csv(AUDIT / "AUDIT_FINDINGS.csv")
    if len(findings) != sum(counts.values()) or "AUD-TIME-001" not in findings.to_string(index=False):
        raise PermissionError("Audit finding inventory changed")
    subprocess.run(["git", "merge-base", "--is-ancestor", AUDITED_COMMIT, "HEAD"], cwd=ROOT, check=True)
    audited = [f"src/medical_ai_lab/{name}" for name in CODE if not name.startswith("phase04_")
               and name != "resumable.py"]
    subprocess.run(["git", "diff", "--quiet", AUDITED_COMMIT, "--", *audited,
                    "configs/FEATURE_SCHEMA.yaml", "configs/ICD_GROUPING_RULES.yaml"], cwd=ROOT, check=True)
    statement = config["predictor_availability"]
    if statement not in (ROOT / "docs" / "RESEARCH_PROTOCOL_DRAFT.md").read_text(encoding="utf-8"):
        raise PermissionError("Research protocol has no registered discharge-time assumption")

    prior = read_json(PHASE03 / "acceptance.json")
    lineage = verify_lineage()
    split = verify_split(parent=lineage)
    split_sha = sha256(SPLIT / "SPLIT_LOCK.json")
    prep_sha = sha256(PREP / "PREPROCESSING_LOCK.json")
    prep = read_json(PREP / "PREPROCESSING_LOCK.json")
    if (prior["git_commit"] != AUDITED_COMMIT or lineage != prior["cohort_lineage"]
            or split_sha != prior["split_lock_sha256"] or prep_sha != prior["preprocessing"]["sha256"]
            or prep["split_lock_sha256"] != split_sha or prep["feature_rules_sha256"] != rule_hash()
            or prep["test_transform"] or len(prep["pipelines"]) != 18
            or any(sha256(PREP / name) != value for name, value in prep["files"].items())):
        raise ValueError("Phase 3 data or preprocessing fingerprints differ")
    counts_json = read_json(SPLIT / "SPLIT_SUMMARY.json")
    for partition, counts in EXPECTED_COUNTS.items():
        if tuple(counts_json[partition][field] for field in ("records", "patients", "positive")) != counts:
            raise ValueError("Frozen partition counts differ")
    definition = schema()
    registry = pd.read_csv(PREP / "FEATURE_REGISTRY.csv")
    variables = definition["numeric"] + definition["categorical"]
    if (len(variables) != 38 or set(variables) != set(registry.loc[registry.primary, "field"])
            or counts_json["patient_overlap"] or counts_json["encounter_overlap"]):
        raise ValueError("Feature allowlist or patient isolation differs")
    software = {name: metadata.version(name) for name in (
        "numpy", "pandas", "pyarrow", "scipy", "scikit-learn", "joblib", "psutil", "threadpoolctl",
        "statsmodels")}
    if software["scikit-learn"] != "1.7.2":
        raise PermissionError("Phase 4 requires the audited sklearn version")
    paths = [*(ROOT / "src" / "medical_ai_lab" / name for name in CODE),
             ROOT / "scripts" / "run_phase04.py", ROOT / "docs" / "RESEARCH_PROTOCOL_DRAFT.md"]
    return {"audit_commit": AUDITED_COMMIT, "audit": {name: sha256(AUDIT / name) for name in AUDIT_FILES},
            "lineage": lineage, "split_sha256": split_sha, "cv_manifest_sha256": split["files"][CV_FILE],
            "split_files": split["files"], "partition_counts": counts_json,
            "preprocessing_sha256": prep_sha, "preprocessing_files": prep["files"],
            "feature_rules_sha256": rule_hash(), "variables": variables,
            "implementation": {path.relative_to(ROOT).as_posix(): sha256(path) for path in paths},
            "software": {"python": platform.python_version(), **software}}


def freeze():
    if LOCK.is_file():
        return check_lock()
    config, evidence = approved_config(), preflight()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    available = psutil.virtual_memory()
    result = {"status": "frozen_before_first_formal_fit", "created_utc": now(),
              "source_git": git_commit(), "config": config, "config_file_sha256": APPROVED_CONFIG,
              "effective_config_sha256": digest(canonical(config)), "identity": evidence,
              "resources_before_fitting": {"logical_cpus": psutil.cpu_count(), "total_ram_bytes": available.total,
                                          "available_ram_bytes": available.available,
                                          "free_disk_bytes": psutil.disk_usage(str(ROOT)).free}}
    authorization = OUTPUT / "01_PHASE04_AUTHORIZATION.md"
    authorization.write_text(
        "# Phase 4 研究负责人授权\n\n"
        f"日期 · {config['authorization_date']}（台北）\n\n"
        f"{config['predictor_availability']}\n\n"
        "研究负责人接受出院时点假设并批准锁定的 38 个预测变量。"
        "授权限于 Dummy prior、L2 Logistic Regression、患者级 Train CV 及独立 Validation 评价。"
        "Test 继续应用级封存。\n", encoding="utf-8")
    with NamedTemporaryFile(dir=OUTPUT, suffix=".tmp", delete=False) as stream:
        path = OUTPUT / os.path.basename(stream.name)
    try:
        write_json(path, result)
        sync_file(path)
        os.link(path, LOCK)
    finally:
        path.unlink()
    return result


def check_lock():
    config = approved_config()
    lock = read_json(LOCK)
    evidence = preflight()
    # Phase 5 extends the shared lease router and this archival verifier. Verify the
    # exact committed Phase 4 source for these two files and live bytes for all others.
    for name in ("phase04_data.py", "resumable.py"):
        path = f"src/medical_ai_lab/{name}"
        if evidence["implementation"][path] != lock["identity"]["implementation"][path]:
            if lock["source_git"] != "c43aa68dccbb30de779e0a3f4b60fc23eafce22b":
                raise PermissionError("Unrecognized archival source")
            archived = subprocess.check_output(["git", "show", f"{lock['source_git']}:{path}"], cwd=ROOT)
            evidence["implementation"][path] = digest(archived)
    if (lock["status"] != "frozen_before_first_formal_fit" or lock["config"] != config
            or lock["config_file_sha256"] != APPROVED_CONFIG
            or lock["effective_config_sha256"] != digest(canonical(config)) or lock["identity"] != evidence):
        raise PermissionError("Frozen Phase 4 authorization, data, software or code changed")
    return lock


class Train:
    def __init__(self, identity):
        self.identity = identity
        self.frame = read_development("train", "fit")
        self.cv = read_cv()
        if (not self.cv[[ID, GROUP]].equals(self.frame[[ID, GROUP]])
                or not self.frame[ID].is_unique or set(self.cv.fold) != set(range(1, 6))
                or self.cv.groupby(GROUP).fold.nunique().max() != 1
                or tuple(describe(self.frame)[key] for key in ("records", "patients", "positive"))
                != EXPECTED_COUNTS["train"]):
            raise ValueError("Train and patient-level CV manifest do not agree")
        self.expected = self.cv.assign(label=self.frame[BINARY])
        self.definition = schema()
        mapping = read_mapping(RAW / MAPPING)
        self.maps = {key: mapping[key] for key in ("admission_type_id", "admission_source_id")}
        self._projection = None
        self._encoded = {}

    def masks(self, fold):
        if fold not in range(6):
            raise ValueError("Unapproved fold")
        held = self.cv.fold.eq(fold).to_numpy()
        fitted = ~held
        return fitted, held

    def preprocessor(self, fold):
        folder = "full_train" if fold == 0 else f"fold_{fold}"
        relative = f"{folder}/logistic/preprocessor.joblib"
        hash_value = self.identity["preprocessing_files"][relative]
        if sha256(PREP / relative) != hash_value:
            raise ValueError("Logistic preprocessor fingerprint mismatch")
        return joblib.load(PREP / relative), relative, hash_value

    def encode(self, fold):
        if fold in self._encoded:
            return self._encoded[fold]
        fitted, held = self.masks(fold)
        if self._projection is None:
            self._projection = prepare(self.frame, self.definition, self.maps)
        sample = self._projection.loc[fitted]
        transformer, relative, sha = self.preprocessor(fold)
        columns = transformer.named_steps["columns"]
        numerical = columns.named_transformers_["numeric"]
        encoder = columns.named_transformers_["categorical"]
        median = numerical.named_steps["median"]
        scaler = numerical.named_steps["scaler"]
        numeric = self.definition["numeric"]
        medians = sample[numeric].median().fillna(0).to_numpy()
        filled = sample[numeric].fillna(dict(zip(numeric, medians, strict=True))).to_numpy(dtype=np.float64)
        np.testing.assert_allclose(median.statistics_, medians, rtol=1e-8)
        np.testing.assert_allclose(scaler.mean_, filled.mean(axis=0), rtol=1e-8)
        np.testing.assert_allclose(scaler.var_, filled.var(axis=0), rtol=1e-8)
        if (encoder.drop is not None or encoder.handle_unknown != "ignore" or not encoder.sparse_output
                or not all(np.array_equal(categories, sorted(sample[name].unique()))
                           for name, categories in zip(self.definition["categorical"], encoder.categories_, strict=True))):
            raise ValueError("Frozen encoder disagrees with fold-fit vocabulary or policy")
        names = feature_names(transformer, self.definition)
        stored = pd.read_csv((PREP / relative).with_name("feature_names.csv"))
        x = transformer.transform(sample)
        v = transformer.transform(self._projection.loc[held]) if fold else None
        if not names.equals(stored) or not sparse.issparse(x) or len(names) != x.shape[1]:
            raise ValueError("Frozen feature width or mapping differs")
        if fold == 0 and (len(names) != 173 or (x != sparse.load_npz(
                PREP / "full_train" / "logistic" / "train.npz")).nnz):
            raise ValueError("Full Train transformation differs from the locked sparse matrix")
        self._encoded[fold] = x, v, names, relative, sha
        return self._encoded[fold]

    def validation(self):
        frame = read_development("validation", "transform")
        actual = describe(frame)
        if (tuple(actual[key] for key in ("records", "patients", "positive")) != EXPECTED_COUNTS["validation"]
                or any(set(frame[key]) & set(self.frame[key]) for key in (ID, GROUP))
                or not frame[ID].is_unique):
            raise ValueError("Validation identity or patient-level independence failed")
        transformer, _, _ = self.preprocessor(0)
        matrix = transformer.transform(prepare(frame, self.definition, self.maps))
        if (matrix != sparse.load_npz(PREP / "full_train" / "logistic" / "validation.npz")).nnz:
            raise ValueError("Validation transformation differs from the locked sparse matrix")
        return frame, matrix
