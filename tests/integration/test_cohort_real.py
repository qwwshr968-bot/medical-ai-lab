import json
import subprocess
import sys

import pandas as pd
import pytest

from medical_ai_lab.cohort import BINARY, COHORT_PARENT, PHASE02, verify_cohort
from medical_ai_lab.core import ROOT
from medical_ai_lab.uci_audit import read_encounters
from medical_ai_lab.uci_source import ENCOUNTERS, RAW, verify


@pytest.mark.skipif(not (COHORT_PARENT / "cohort_v1").exists(), reason="Approved cohort not yet published")
def test_published_membership_metadata_and_source_preservation():
    folder = COHORT_PARENT / "cohort_v1"
    manifest = verify_cohort(folder, require_frozen=True)
    assert manifest["raw_files"] == verify()["files"]
    members = pd.read_parquet(folder / "cohort_membership.parquet")
    primary = pd.read_parquet(folder / "primary_cohort.parquet")
    excluded = pd.read_parquet(folder / "excluded_encounters.parquet")
    raw = read_encounters(RAW / ENCOUNTERS)
    pd.testing.assert_frame_equal(primary.loc[:, raw.columns], raw.loc[members.primary_included].reset_index(drop=True))
    assert list(raw.encounter_id) == list(members.encounter_id)
    assert len(raw) == len(primary) + len(excluded)
    assert primary[BINARY].tolist() == primary.readmitted.eq("<30").astype(int).tolist()
    assert (len(primary), primary.patient_nbr.nunique(), primary[BINARY].sum()) == (90374, 64641, 10070)
    assert members.primary_included.equals(members.s1_included)
    summary = json.loads((PHASE02 / "COHORT_SUMMARY.json").read_text(encoding="utf-8"))
    assert summary["manifest"] == manifest
    assert not list(folder.glob("*split*"))


def test_cohort_cli_does_not_do_formal_split_or_training():
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "build_cohort.py"), "--fit"],
        cwd=ROOT, capture_output=True, encoding="utf-8", check=False,
    )
    assert result.returncode == 2 and "usage:" in result.stderr
