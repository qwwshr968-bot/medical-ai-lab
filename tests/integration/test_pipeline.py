import json

import pandas as pd
import pytest
from PIL import Image

from medical_ai_lab.core import LABEL, digest
from medical_ai_lab.data import CATEGORICAL
from medical_ai_lab.experiments import list_runs, reserve
from medical_ai_lab.smoke import execute


def test_end_to_end_models_exports_shap_and_registry(config, tmp_path):
    run_id = reserve(config, tmp_path)
    root = tmp_path / run_id
    summary = execute(run_id, tmp_path)
    assert list(summary["models"]) == list(config.models)
    assert summary["label"] == LABEL
    assert summary["train_patients"] + summary["validation_patients"] == summary["patients"]
    for report in summary["models"].values():
        assert report["device"] == "cpu" and report["threads"] == config.cpu_threads
        assert 0 <= report["metrics"]["brier"] <= 1
    shap = summary["models"]["forest"]["shap"]
    assert shap["space"] == "Probability"
    assert shap["shape"] == [config.shap_rows, len(shap["features"])]
    assert shap["maximum_additivity_error"] < 1e-6
    assert all("None" not in name and "nan" not in name for name in shap["features"])
    for chart in ("bar", "beeswarm", "waterfall"):
        with Image.open(root / f"synthetic_shap_{chart}.png") as image:
            assert image.width > 200 and image.height > 200
            image.verify()
    manifest = json.loads((root / "hashes.json").read_text(encoding="utf-8"))
    for path, sha256 in manifest["sha256"].items():
        assert digest((root / path).read_bytes()) == sha256
    row, = list_runs(tmp_path)
    assert row["status"] == "passed" and row["ended_at"]
    assert row["config_sha256"] == summary["config_sha256"]
    assert row["config_sha256"] == digest((root / "request.json").read_bytes())
    assert reserve(config, tmp_path) != run_id


def test_tampering_fails_and_terminal_run_is_preserved(config, tmp_path):
    run_id = reserve(config, tmp_path)
    directory = tmp_path / run_id
    (directory / "request.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="configurations differ"):
        execute(run_id, tmp_path)
    row, = list_runs(tmp_path)
    assert row["status"] == "failed" and "configurations differ" in row["error"]
    assert not (directory / "result.json").exists()
    with pytest.raises(ValueError, match="queued"):
        execute(run_id, tmp_path)
    assert list_runs(tmp_path) == [row]


def test_parquet_and_csv_represent_same_synthetic_categories(config, tmp_path):
    run_id = reserve(config.model_copy(update={"models": ("dummy",)}), tmp_path)
    execute(run_id, tmp_path)
    folder = tmp_path / run_id / "dataset"
    csv = pd.read_csv(folder / "synthetic_encounters.csv")
    parquet = pd.read_parquet(folder / "synthetic_encounters.parquet")
    for field in CATEGORICAL:
        pd.testing.assert_series_equal(csv[field].astype("string"), parquet[field].astype("string"))
