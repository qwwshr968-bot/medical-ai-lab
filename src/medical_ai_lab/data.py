"""Reproducible fabricated encounters, schema checks and grouped splitting."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from .core import LABEL, SmokeConfig, authorize, write_json

GROUP, ENCOUNTER, TARGET, MARKER = "patient_nbr", "encounter_id", "readmitted_30d", "data_scope"
NUMERIC = ("age_years", "stay_days", "prior_visits", "lab_value")
CATEGORICAL = ("ward", "admission_type")
FEATURES = (*NUMERIC, *CATEGORICAL)
CATEGORIES = {"ward": ("A", "B", "C"), "admission_type": ("planned", "urgent")}
BOUNDS = {"age_years": (18, 100), "stay_days": (1, 21), "prior_visits": (0, 12),
          "lab_value": (40, 300)}


def generate(config: SmokeConfig) -> pd.DataFrame:
    authorize(scope=config.scope, operation="generate")
    rng = np.random.default_rng(config.seed)
    size = config.records
    group = rng.integers(0, size * 2 // 3, size)
    age = rng.integers(18, 91, size)
    stay = np.clip(rng.poisson(4, size) + 1, 1, 21)
    visits = np.clip(rng.poisson(1.2, size), 0, 12)
    lab = np.clip(rng.normal(123, 27, size), 40, 300).round(2)
    admission = rng.choice(CATEGORIES["admission_type"], size, p=[0.4, 0.6])
    logits = -3.7 + 0.33 * visits + 0.10 * stay + 0.40 * (admission == "urgent")
    logits += rng.normal(0, 0.55, size * 2 // 3)[group]
    frame = pd.DataFrame({
        GROUP: [f"SYN-P-{i:05d}" for i in group],
        ENCOUNTER: [f"SYN-E-{i:05d}" for i in range(size)],
        MARKER: LABEL, TARGET: (rng.random(size) < 1 / (1 + np.exp(-logits))).astype(int),
        "age_years": age, "stay_days": stay, "prior_visits": visits, "lab_value": lab,
        "ward": rng.choice(CATEGORIES["ward"], size),
        "admission_type": admission,
    })
    for name, probability in {"lab_value": 0.09, "ward": 0.05, "age_years": 0.03}.items():
        frame.loc[rng.random(size) < probability, name] = np.nan
    validate(frame)
    return frame


def validate(frame: pd.DataFrame) -> None:
    expected = {GROUP, ENCOUNTER, TARGET, MARKER, *FEATURES}
    if frame.empty or set(frame.columns) != expected or len(frame.columns) != len(expected):
        raise ValueError("Synthetic schema mismatch")
    if not frame[MARKER].eq(LABEL).fillna(False).all():
        raise ValueError("Synthetic provenance marker is missing")
    for name, pattern in ((GROUP, r"SYN-P-\d{5}"), (ENCOUNTER, r"SYN-E-\d{5}")):
        if not frame[name].astype("string").str.fullmatch(pattern, na=False).all():
            raise ValueError(f"Invalid identifier in {name}")
    if not frame[ENCOUNTER].is_unique or not frame[TARGET].isin([0, 1]).all():
        raise ValueError("Invalid encounter key or binary target")
    for name, (low, high) in BOUNDS.items():
        if not pd.api.types.is_numeric_dtype(frame[name]) or not (
            frame[name].dropna().between(low, high).all()
        ):
            raise ValueError(f"Invalid numeric values in {name}")
    for name, categories in CATEGORIES.items():
        if not frame[name].dropna().isin(categories).all():
            raise ValueError(f"Invalid category in {name}")


def invalid_examples(frame: pd.DataFrame) -> pd.DataFrame:
    examples = frame.head(3).copy()
    examples.iloc[0, examples.columns.get_loc("age_years")] = -5
    examples.iloc[1, examples.columns.get_loc("ward")] = "INVALID"
    examples.iloc[2, examples.columns.get_loc(TARGET)] = 9
    return examples


def save_dataset(frame: pd.DataFrame, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    frame.to_csv(directory / "synthetic_encounters.csv", index=False)
    frame.to_parquet(directory / "synthetic_encounters.parquet", index=False)
    invalid_examples(frame).to_csv(directory / "synthetic_invalid_examples.csv", index=False)
    write_json(directory / "manifest.json", {
        "label": LABEL, "encounters": len(frame), "patients": frame[GROUP].nunique(),
        "positive": int(frame[TARGET].sum()), "invalid_examples": 3,
    })


def split(frame: pd.DataFrame, config: SmokeConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    validate(frame)
    splitter = GroupShuffleSplit(n_splits=1, test_size=config.validation_fraction,
                                random_state=config.seed)
    train, validation = next(splitter.split(frame, frame[TARGET], groups=frame[GROUP]))
    return frame.iloc[train].copy(), frame.iloc[validation].copy()


def grouped_cv(frame: pd.DataFrame, folds: int = 3):
    """Return row indices for serial group CV within the supplied training partition."""
    return GroupKFold(n_splits=folds).split(frame, frame[TARGET], groups=frame[GROUP])
