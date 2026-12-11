"""Project locations, strict configuration and evidence helpers."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
SYNTHETIC = DATA / "synthetic"
OUTPUTS = ROOT / "outputs"
PHASE = OUTPUTS / "phase00"
RUNS = PHASE / "synthetic_smoke"
LOGS = OUTPUTS / "logs"
LABEL = "SYNTHETIC DATA — TECHNICAL VERIFICATION ONLY"
ModelName = Literal["dummy", "logistic", "forest", "xgboost"]


def initialize_paths() -> None:
    for path in (
        DATA / "raw", DATA / "interim", DATA / "processed", SYNTHETIC,
        OUTPUTS / "environment", LOGS, OUTPUTS / "experiments", OUTPUTS / "reports",
        OUTPUTS / "figures", RUNS, PHASE / "UI_PREVIEW",
    ):
        path.mkdir(parents=True, exist_ok=True)


def yaml_config(name: str) -> dict:
    if name not in {"project", "environment", "synthetic", "baseline_001_draft"}:
        raise ValueError("Unknown configuration")
    return yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text(encoding="utf-8"))


class SmokeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    scope: Literal["synthetic"]
    purpose: Literal["technical_verification"]
    seed: int = Field(ge=0, lt=2**32)
    records: int = Field(ge=1000, le=2000)
    validation_fraction: float = Field(gt=0.1, lt=0.4)
    device: Literal["cpu", "cuda"]
    cpu_threads: int = Field(ge=1, le=8)
    outer_jobs: Literal[1]
    models: tuple[ModelName, ...] = Field(min_length=1, max_length=4)
    missing_numeric: Literal["median"]
    missing_categorical: Literal["most_frequent"]
    categorical_encoding: Literal["one_hot_ignore_unknown"]
    scaling: Literal["standard"]
    xgb_trees: int = Field(ge=1, le=40)
    forest_trees: int = Field(ge=1, le=40)
    threshold: float = Field(gt=0, lt=1)
    dca_thresholds: tuple[float, ...] = Field(min_length=1, max_length=15)
    bootstrap_replicates: int = Field(ge=10, le=200)
    shap_rows: int = Field(ge=1, le=80)

    @field_validator("models", "dca_thresholds", mode="before")
    @classmethod
    def freeze_sequence(cls, value):
        return tuple(value) if isinstance(value, list) else value

    @model_validator(mode="after")
    def validate_budget(self):
        if self.cpu_threads > max(1, (os.cpu_count() or 2) // 2):
            raise ValueError("CPU budget must reserve at least half the logical CPUs")
        if len(set(self.models)) != len(self.models):
            raise ValueError("Model selection contains duplicates")
        if self.device == "cuda" and "xgboost" not in self.models:
            raise ValueError("CUDA mode requires XGBoost")
        if list(self.dca_thresholds) != sorted(set(self.dca_thresholds)) or not all(
            0 < point < 1 for point in self.dca_thresholds
        ):
            raise ValueError("DCA thresholds must increase strictly within (0,1)")
        return self


def default_config() -> SmokeConfig:
    values = yaml_config("synthetic")
    values["cpu_threads"] = min(values["cpu_threads"], max(1, (os.cpu_count() or 2) // 2))
    return SmokeConfig.model_validate(values)


def canonical(data: dict) -> bytes:
    return json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL, timeout=3,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        phase = yaml_config("project")["phase"]
        record = OUTPUTS / f"phase{phase:02d}" / "commit.txt"
        return record.read_text(encoding="ascii").strip() if record.is_file() else "Unavailable"


def authorize(*, scope: str, operation: str) -> None:
    if scope == "official_audit" and operation in {"acquire", "read", "describe"}:
        return
    if scope == "official_cohort" and operation in {"construct", "freeze", "describe"}:
        return
    if scope == "phase03_partition" and operation == "freeze":
        return
    if scope == "phase03_development" and operation in {"fit", "transform", "describe"}:
        return
    if scope == "synthetic" and operation in {"generate", "fit", "validate"}:
        return
    raise PermissionError("Operation is outside the authorized audit and cohort scope")
