"""Verified cohort partitioning and an allowlisted development reader."""
from datetime import UTC, datetime
import json

import pandas as pd
import yaml
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from .cohort import BINARY, COHORT_PARENT, construct, load_config, verify_cohort
from .core import OUTPUTS, ROOT, authorize, git_commit, write_json
from .publication import fingerprints, stage_directory
from .uci_audit import read_encounters, read_mapping
from .uci_schema import TARGET
from .uci_source import ENCOUNTERS, MAPPING, RAW, sha256, verify

PHASE03 = OUTPUTS / "phase03"
SPLIT = COHORT_PARENT / "split_v1"
DECISIONS = ROOT / "configs" / "phase03_decisions.yaml"
SEED = 42
GROUP, ID = "patient_nbr", "encounter_id"
PARTITIONS = ("train", "validation", "test")
PATHS = {"train": "train/encounters.parquet", "validation": "validation/encounters.parquet",
         "test": "test_sealed/encounters.parquet"}
CV_FILE = "manifests/TRAIN_CV_MANIFEST.parquet"
EXPECTED = {*PATHS.values(), CV_FILE, "manifests/PATIENT_SPLIT_MANIFEST.parquet",
            "manifests/ENCOUNTER_SPLIT_MANIFEST.parquet", "SPLIT_SUMMARY.json",
            "CV_SUMMARY.json", "phase03_decisions.yaml"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify_lineage():
    raw = verify()
    folder = COHORT_PARENT / "cohort_v1"
    cohort = verify_cohort(folder, require_frozen=True)
    prior = read_json(OUTPUTS / "phase02" / "acceptance.json")
    if raw["files"] != cohort["raw_files"] or prior["manifest"] != cohort or (
        sha256(folder / "COHORT_LOCK.json") != prior["cohort_lock_file_sha256"]
    ):
        raise ValueError("Frozen cohort/raw provenance differs from Phase 2 acceptance")
    return {"raw_files": raw["files"], "cohort_sha256": cohort["cohort_sha256"],
            "cohort_lock_sha256": prior["cohort_lock_file_sha256"],
            "cohort_config_sha256": cohort["config_sha256"], "mapping_sha256": cohort["mapping_sha256"]}


def checked_cohort():
    lineage = verify_lineage()
    folder = COHORT_PARENT / "cohort_v1"
    frame = pd.read_parquet(folder / "primary_cohort.parquet")
    if (len(frame), frame[GROUP].nunique(), int(frame[BINARY].sum())) != (90374, 64641, 10070):
        raise ValueError("Frozen cohort counts differ from Phase 2")
    if not frame[ID].is_unique or not all(frame[c].str.fullmatch("[1-9][0-9]*", na=False).all() for c in (ID, GROUP)):
        raise ValueError("Invalid encounter or patient key")
    config = load_config(folder / "cohort_config.yaml")
    if not frame[TARGET].map(config["outcome_mapping"]).eq(frame[BINARY]).all():
        raise ValueError("Frozen label inconsistency")
    source = read_encounters(RAW / ENCOUNTERS)
    replay = construct(source, read_mapping(RAW / MAPPING)["discharge_disposition_id"], config)
    if not replay["primary"].reset_index(drop=True).equals(frame):
        raise ValueError("Approved rules differ from frozen Parquet")
    if not replay["members"]["primary_included"].equals(replay["members"]["s1_included"]):
        raise ValueError("Unexpected S1 membership divergence")
    if verify_lineage() != lineage:
        raise ValueError("Source changed during cohort review")
    return frame, lineage


def make_assignments(frame, seed=SEED):
    counts = frame.groupby(GROUP, sort=True)[BINARY].agg(["size", "sum"])
    bins = pd.cut(counts["size"], [0, 1, 2, 4, float("inf")], labels=False)
    strata = counts["sum"].gt(0).astype(int) * 4 + bins
    if strata.value_counts().min() < 10:
        strata = counts["sum"].gt(0).astype(int)
    train, remainder = train_test_split(counts.index, train_size=round(len(counts) * .7),
                                        random_state=seed, stratify=strata)
    validation, test = train_test_split(remainder, train_size=len(remainder) // 2, random_state=seed,
                                       stratify=strata.loc[remainder])
    assignment = pd.Series({p: name for name, part in zip(PARTITIONS, (train, validation, test), strict=True)
                            for p in part}, name="partition")
    if len(assignment) != len(counts):
        raise ValueError("Patient coverage mismatch")
    return assignment.sort_index().rename_axis(GROUP)


def describe(frame):
    n, positive = len(frame), int(frame[BINARY].sum())
    return {"records": n, "patients": frame[GROUP].nunique(), "positive": positive, "negative": n-positive,
            "event_rate": positive / n, "ap_prevalence_reference": positive / n}


def cv_assignments(train):
    fold = pd.Series(-1, index=train.index, dtype="int8")
    summaries = []
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for index, (fit, valid) in enumerate(splitter.split(train, train[BINARY], train[GROUP]), 1):
        a, b = train.iloc[fit], train.iloc[valid]
        if any(set(a[key]) & set(b[key]) for key in (ID, GROUP)) or fold.iloc[valid].ne(-1).any():
            raise ValueError("Invalid grouped CV assignment")
        fold.iloc[valid] = index
        summaries.append({"fold": index, "fit": describe(a), "within_fold_validation": describe(b),
                          "patient_overlap": 0, "encounter_overlap": 0})
    if fold.le(0).any():
        raise ValueError("CV validation coverage gap")
    return train[[ID, GROUP]].assign(fold=fold), summaries


def verify_split(root=None, *, parent=None, full=True):
    root = SPLIT if root is None else root
    lock = read_json(root / "SPLIT_LOCK.json")
    hashes = read_json(root / "SPLIT_SHA256.json")
    if (lock.get("version") != "split_v1" or lock.get("status") != "frozen_test_sealed"
            or set(hashes) != EXPECTED or lock["files"] != hashes):
        raise ValueError("Unexpected split manifest")
    if parent is not None and parent != lock["lineage"]:
        raise ValueError("Split belongs to a different cohort")
    if full and any(sha256(root / name) != value for name, value in hashes.items()):
        raise ValueError("Split fingerprint mismatch")
    return lock


def build_split():
    authorize(scope="phase03_partition", operation="freeze")
    lineage = verify_lineage()
    if SPLIT.exists():
        return verify_split(parent=lineage)
    frame, lineage = checked_cohort()
    decisions = yaml.safe_load(DECISIONS.read_bytes())
    if (decisions["seed"], decisions["ratios"], decisions["cv"]) != (
        SEED, dict(zip(PARTITIONS, (.70, .15, .15), strict=True)),
        {"algorithm": "StratifiedGroupKFold", "folds": 5, "shuffle": True, "seed": SEED},
    ):
        raise ValueError("Split decisions differ from approved parameters")
    assignments = make_assignments(frame)
    if not assignments.equals(make_assignments(frame.iloc[::-1])):
        raise ValueError("Split changes under source row reversal")
    encounters = frame[[ID, GROUP]].assign(partition=frame[GROUP].map(assignments))
    subsets = {name: frame.loc[encounters.partition.eq(name)] for name in PARTITIONS}
    for field in (GROUP, ID):
        if sum(part[field].nunique() for part in subsets.values()) != frame[field].nunique():
            raise ValueError(f"Partition overlap in {field}")
    if sum(map(len, subsets.values())) != len(frame) or encounters.partition.isna().any():
        raise ValueError("Missing encounters in split")
    folds, cv_stats = cv_assignments(subsets["train"])
    if not folds.equals(cv_assignments(subsets["train"])[0]):
        raise ValueError("Cross-validation is not deterministic")
    stats = {name: describe(part) for name, part in subsets.items()}
    stats.update(patient_overlap=0, encounter_overlap=0, complete_coverage=True, seed=SEED,
                 stratification="any early event × encounter count bins 1,2,3–4,5+")
    with stage_directory(SPLIT) as stage:
        for name, relative in PATHS.items():
            path = stage / relative
            path.parent.mkdir()
            subsets[name].to_parquet(path, index=False)
        manifests = stage / "manifests"
        manifests.mkdir()
        assignments.reset_index().to_parquet(manifests / "PATIENT_SPLIT_MANIFEST.parquet", index=False)
        encounters.to_parquet(manifests / "ENCOUNTER_SPLIT_MANIFEST.parquet", index=False)
        folds.to_parquet(stage / CV_FILE, index=False)
        write_json(stage / "SPLIT_SUMMARY.json", stats)
        write_json(stage / "CV_SUMMARY.json", {"folds": cv_stats})
        (stage / DECISIONS.name).write_bytes(DECISIONS.read_bytes())
        payload = fingerprints(stage)
        write_json(stage / "SPLIT_SHA256.json", payload)
        write_json(stage / "SPLIT_LOCK.json", {"version": "split_v1", "status": "frozen_test_sealed",
                   "created_utc": datetime.now(UTC).isoformat(), "git_source": git_commit(),
                   "lineage": lineage, "files": payload})
        verify_split(stage, parent=lineage)
    return verify_split(parent=lineage)


def _read_verified(relative):
    if relative not in (PATHS["train"], PATHS["validation"], CV_FILE):
        raise PermissionError("Only development payloads may be decoded")
    lock = verify_split(full=False)
    path = SPLIT / relative
    if path.resolve() != SPLIT.resolve() / relative or sha256(path) != lock["files"][relative]:
        raise ValueError("Partition identity changed")
    return pd.read_parquet(path)


def read_development(partition, operation):
    authorize(scope="phase03_development", operation=operation)
    if (partition, operation) not in {("train", "fit"), ("train", "describe"),
                                      ("train", "transform"), ("validation", "transform")}:
        raise PermissionError("Sealed Test and validation fitting/descriptive access are unavailable")
    return _read_verified(PATHS[partition])


def read_cv():
    return _read_verified(CV_FILE)
