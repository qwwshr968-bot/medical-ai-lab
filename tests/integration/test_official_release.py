import subprocess
import sys

import pandas as pd
import pytest
from PIL import Image

from medical_ai_lab.core import ROOT
from medical_ai_lab.partition import SPLIT, read_json
from medical_ai_lab.uci_audit import PHASE01, export_audit
from medical_ai_lab.uci_figures import render_figures
from medical_ai_lab.uci_reports import render_reports
from medical_ai_lab.uci_source import RAW, verify


@pytest.mark.skipif(not RAW.is_dir(), reason="Explicit Phase 1 acquisition required")
def test_real_read_only_audit_and_csv_exports(tmp_path):
    expected = verify()
    if (SPLIT / "SPLIT_LOCK.json").exists():
        with pytest.raises(PermissionError, match="historical"):
            export_audit(RAW, tmp_path)
        tmp_path = PHASE01
        summary = read_json(tmp_path / "AUDIT_SUMMARY.json")
    else:
        summary = export_audit(RAW, tmp_path)
        render_figures(tmp_path)
        render_reports(summary, tmp_path)
    assert verify() == expected
    pngs = list((tmp_path / "figures").glob("*.png"))
    assert len(pngs) == 13
    for path in pngs:
        with Image.open(path) as image:
            image.verify()
        assert path.with_suffix(".svg").stat().st_size > 1024
    assert all(len(list(tmp_path.glob(f"{number:02d}_*.md"))) == 1 for number in range(1, 13))
    assert (summary["records"], summary["fields"]) == (101766, 50)
    assert summary["patients"]["unique_patients"] == 71518
    assert summary["outcome"]["counts"] == {"<30": 11357, ">30": 35545, "NO": 54864}
    assert summary["duplicate_encounter_rows_after_first"] == 0
    catalog = pd.read_csv(tmp_path / "DATA_DICTIONARY.csv", dtype=str, keep_default_na=False)
    matrix = pd.read_csv(tmp_path / "FEATURE_ELIGIBILITY_MATRIX.csv", dtype=str, keep_default_na=False)
    assert list(catalog.field) == list(matrix.field) == summary["headers"]
    source_preview = pd.read_csv(tmp_path / "tables" / "preview.csv", dtype=str, keep_default_na=False)
    assert len(source_preview) == 25 and "patient_nbr" not in source_preview
    labs = pd.read_csv(tmp_path / "tables" / "field_frequencies.csv", dtype=str, keep_default_na=False)
    assert labs.query("field == 'A1Cresult' and value == 'None'").iloc[0]["count"] == "84748"


@pytest.mark.parametrize("argument", ["--formal", "--freeze-cohort", "--test", "--train-official", "--split"])
def test_cli_has_no_unapproved_operation(argument):
    result = subprocess.run([sys.executable, str(ROOT / "scripts" / "smoke_test.py"), argument],
                            cwd=ROOT, capture_output=True, check=False, encoding="utf-8")
    assert result.returncode == 2
    assert "run_id=" not in result.stdout


def test_worker_rejects_unregistered_run():
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "smoke_test.py"), "--run-id", "x" * 32],
        cwd=ROOT, capture_output=True, check=False, encoding="utf-8",
    )
    assert result.returncode != 0
    assert "Invalid run identifier" in result.stderr
