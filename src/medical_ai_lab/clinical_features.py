"""Locked feature allowlist, raw-state normalization and train-only transformers."""
from __future__ import annotations

import re

import joblib
import numpy as np
import pandas as pd
import yaml
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from .cohort import COHORT_PARENT
from .core import ROOT, canonical, digest, git_commit, write_json
from .partition import GROUP, ID, PHASE03, SPLIT, read_cv, read_development, read_json, verify_lineage, verify_split
from .publication import fingerprints, stage_directory
from .uci_audit import read_mapping
from .uci_schema import AGES, DIAGNOSES, ENUMS, MISSING, SPECIAL, field_metadata
from .uci_source import MAPPING, RAW, sha256

SCHEMA_FILE = ROOT / "configs" / "FEATURE_SCHEMA.yaml"
ICD_FILE = ROOT / "configs" / "ICD_GROUPING_RULES.yaml"
PREP = COHORT_PARENT / "preprocessing_v1"
MODELS = ("logistic", "random_forest", "xgboost")
ICD_FORMAT = re.compile(r"[0-9]{3}(?:\.[0-9]{1,2})?")


def schema():
    rules = yaml.safe_load(SCHEMA_FILE.read_bytes())
    selected = rules["numeric"] + rules["categorical"]
    excluded = sum((rules[key] for key in ("timing_review_excluded", "icd_candidate_columns",
                                           "governance_excluded", "comparison_only", "trace_only")), [])
    if len(set(selected)) != len(selected) or set(selected) & set(excluded):
        raise ValueError("Feature policy contains duplicates or prohibited fields")
    return rules


def rule_hash():
    return digest(canonical({"schema": sha256(SCHEMA_FILE), "icd": sha256(ICD_FILE)}))


def icd_group(value, rules):
    if value in MISSING:
        return rules["missing"]
    if not ICD_FORMAT.fullmatch(value):
        return rules["unresolved"]
    stem = int(value[:3])
    for group, intervals in rules["numeric_ranges"].items():
        if any(start <= stem <= end for start, end in intervals):
            return group
    return rules["unresolved"]


def derive_icd(frame):
    rules = yaml.safe_load(ICD_FILE.read_bytes())
    return pd.DataFrame({f"{name}_group": frame[name].map(lambda v: icd_group(v, rules))
                         for name in DIAGNOSES}, index=frame.index)


def prepare(frame, definition, maps):
    """Stateless projection. IDs, labels and companion metadata never enter the projection."""
    numeric, categorical = definition["numeric"], definition["categorical"]
    result = pd.DataFrame(index=frame.index)
    for field in numeric:
        result[field] = pd.to_numeric(frame[field], errors="coerce").astype("float32")
    for field in categorical:
        source = frame[field].astype(str)
        if field in maps:
            encoded = source.map(maps[field])
            category = source + " · " + encoded.fillna("")
            category = category.mask(encoded.isna() | encoded.isin(SPECIAL), "__UNKNOWN__")
        elif field == "medical_specialty":
            category = source.mask(source.isin(SPECIAL), "__UNKNOWN__")
        else:
            legal = AGES if field == "age" else ENUMS[field]
            category = source.where(source.isin(legal), "__UNKNOWN__")
        result[field] = category.mask(source.isin(MISSING), "__MISSING__")
    return result.loc[:, numeric + categorical]


def retain_numeric_zeros(matrix, *, width):
    """XGBoost treats an implicit CSR entry as missing. Keep every observed numeric zero explicit."""
    csr = sparse.csr_matrix(matrix, dtype=np.float32)
    block = csr[:, :width].toarray()
    fixed = sparse.csr_matrix((block.ravel(), np.tile(np.arange(width), block.shape[0]),
                               np.arange(block.shape[0] + 1) * width), shape=block.shape)
    return sparse.hstack((fixed, csr[:, width:]), format="csr")


def make_preprocessor(model, definition):
    if model not in MODELS:
        raise ValueError("Unsupported preprocessing pathway")
    numerical = Pipeline([("median", SimpleImputer(strategy="median", keep_empty_features=True)),
                          ("scaler", StandardScaler() if model == "logistic" else "passthrough")])
    columns = ColumnTransformer(
        [("numeric", numerical, definition["numeric"]),
         ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32),
          definition["categorical"])], sparse_threshold=1.0, remainder="drop")
    steps = [("columns", columns)]
    if model == "xgboost":
        steps.append(("numeric_zero_storage", FunctionTransformer(
            retain_numeric_zeros, kw_args={"width": len(definition["numeric"])})))
    return Pipeline(steps)


def feature_names(pipeline, definition):
    columns = pipeline.named_steps["columns"]
    names = columns.get_feature_names_out()
    encoder = columns.named_transformers_["categorical"]
    source = [*definition["numeric"], *(field for field, cats in zip(
        definition["categorical"], encoder.categories_, strict=True) for _ in cats)]
    return pd.DataFrame({"encoded_feature": names, "source_field": source})


def registry(columns, definition):
    selected = definition["numeric"] + definition["categorical"]
    extras = sum((definition[name] for name in ("icd_candidate_columns", "governance_excluded")), [])
    catalog = []
    for field in dict.fromkeys([*columns, *extras]):
        try:
            metadata = field_metadata(field)
        except (KeyError, StopIteration):
            metadata = {"definition_en": "Outcome, governance or documented ICD candidate",
                        "availability_at_discharge": "Unavailable or timing unverified",
                        "potential_leakage": "No predictor use", "source_reference": "Phase 2 or Phase 3 policy"}
        catalog.append({
            "original_field": field.removesuffix("_group"), "field": field,
            "derived_field": field if field in definition["icd_candidate_columns"] else "",
            "type": "numeric" if field in definition["numeric"] else "categorical/raw",
            "clinical_meaning": metadata["definition_en"],
            "availability": ("At discharge under documented index-encounter meaning" if field in selected
                             else metadata["availability_at_discharge"]),
            "missing_policy": ("Fit median" if field in definition["numeric"]
                               else "Explicit missing and unknown; laboratory None retained" if field in selected
                               else "Preserve raw; excluded from primary transformation"),
            "encoding": ("Scale for logistic only" if field in definition["numeric"]
                         else "Sparse one-hot; unseen all-zero block" if field in selected else "Excluded"),
            "primary": field in selected, "fairness": field in definition["fairness_metadata"],
            "comparison": field in definition["comparison_only"] + definition["icd_candidate_columns"],
            "leakage_risk": metadata["potential_leakage"],
            "evidence": metadata["source_reference"],
            "open_issue": ("Coding/release timestamp unverified; withheld" if field in
                           definition["timing_review_excluded"] + definition["icd_candidate_columns"] else
                           "Discharge-time availability to be independently audited" if field in selected else ""),
        })
    return pd.DataFrame(catalog)


def fit_development():
    lineage = verify_lineage()
    split_lock = verify_split(parent=lineage, full=False)
    split_sha = sha256(SPLIT / "SPLIT_LOCK.json")
    config = schema()
    identity = {"split_lock_sha256": split_sha, "feature_rules_sha256": rule_hash()}
    if PREP.exists():
        record = read_json(PREP / "PREPROCESSING_LOCK.json")
        if (any(record[key] != value for key, value in identity.items()) or
                any(sha256(PREP / name) != value for name, value in record["files"].items())):
            raise ValueError("Existing preprocessing version differs or was damaged")
        return record
    train = read_development("train", "fit")
    validation = read_development("validation", "transform")
    cv = read_cv()
    if not cv[[ID, GROUP]].equals(train[[ID, GROUP]]) or set(cv.fold) != set(range(1, 6)):
        raise ValueError("Training rows do not align with CV manifest")
    raw_maps = read_mapping(RAW / MAPPING)
    maps = {name: raw_maps[name] for name in ("admission_type_id", "admission_source_id")}
    x, xv = prepare(train, config, maps), prepare(validation, config, maps)
    produced = []
    with stage_directory(PREP) as stage, threadpool_limits(limits=2):
        for name in ("train", "validation"):
            frame = train if name == "train" else validation
            frame[[ID, GROUP, *config["fairness_metadata"]]].to_parquet(stage / f"{name}_fairness.parquet",
                                                                      index=False)
        for fold in range(6):
            fit = np.ones(len(train), dtype=bool) if fold == 0 else cv.fold.ne(fold).to_numpy()
            held = xv if fold == 0 else x.loc[~fit]
            for model in MODELS:
                folder = stage / ("full_train" if fold == 0 else f"fold_{fold}") / model
                folder.mkdir(parents=True)
                pipeline = make_preprocessor(model, config)
                pipeline.fit(x.loc[fit])
                fit_data, held_data = pipeline.transform(x.loc[fit]), pipeline.transform(held)
                if not all(sparse.issparse(matrix) for matrix in (fit_data, held_data)):
                    raise ValueError("Expected sparse encoded matrices")
                names = feature_names(pipeline, config)
                if len(names) != fit_data.shape[1] or held_data.shape[1] != len(names):
                    raise ValueError("Feature lineage and encoded dimensions differ")
                joblib.dump(pipeline, folder / "preprocessor.joblib")
                names.to_csv(folder / "feature_names.csv", index=False)
                if fold == 0:
                    sparse.save_npz(folder / "train.npz", fit_data)
                    sparse.save_npz(folder / "validation.npz", held_data)
                produced.append({"fold": fold, "model_path": model, "fit_rows": int(fit.sum()),
                                 "transform_rows": len(held), "input_features": x.shape[1],
                                 "output_features": len(names), "sparse": True,
                                 "fit_source": "train" if fold == 0 else f"train excluding fold {fold}",
                                 "transform_source": "validation" if fold == 0 else f"train fold {fold}"})
        PHASE03.mkdir(parents=True, exist_ok=True)
        icd = derive_icd(train)
        coverage = {key: {str(label): int(count) for label, count in icd[key].value_counts().items()}
                    for key in icd}
        write_json(stage / "ICD_MAPPING_COVERAGE.json", coverage)
        registry(train.columns, config).to_csv(stage / "FEATURE_REGISTRY.csv", index=False, encoding="utf-8-sig")
        for file in (SCHEMA_FILE, ICD_FILE):
            (stage / file.name).write_bytes(file.read_bytes())
        record = identity | {"git_source": git_commit(), "pipelines": produced, "scope": "transformers_only",
                             "test_transform": False, "files": fingerprints(stage)}
        if verify_lineage() != lineage or verify_split(parent=lineage, full=False) != split_lock:
            raise ValueError("Lineage changed while fitting transformers")
        write_json(stage / "PREPROCESSING_LOCK.json", record)
    return record
