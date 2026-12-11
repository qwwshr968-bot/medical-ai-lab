import pandas as pd
import pytest
import yaml

from medical_ai_lab.cohort import BINARY, CONFIG, construct, load_config, publish, verify_cohort
from medical_ai_lab.cohort_stats import classify_icd, feature_matrix, lab_summary, table1
from medical_ai_lab.core import authorize, default_config
from medical_ai_lab.models import fit
from medical_ai_lab.uci_schema import DEFINITIONS
from medical_ai_lab.uci_source import ENCOUNTERS, MAPPING

MAP = {
    "1": "Discharged to home", "2": "Discharged to another short term hospital",
    "3": "Discharged/transferred to SNF", "5": "Discharged/transferred to another type of inpatient care institution",
    "11": "Expired", "13": "Hospice / home", "15": "Medicare approved swing bed",
    "18": "NULL", "19": "Expired at home. Medicaid only, hospice.",
    "22": "Discharged/transferred to another rehab fac", "23": "Long term care hospital",
    "25": "Not Mapped", "26": "Unknown/Invalid", "29": "Critical Access Hospital", "31": "Not Available",
}


@pytest.fixture
def encounters():
    def row(encounter, patient, age, disposition, outcome="NO", **extras):
        return dict.fromkeys(DEFINITIONS, "2") | {
            "encounter_id": str(encounter), "patient_nbr": str(patient), "age": age,
            "discharge_disposition_id": disposition, "readmitted": outcome,
            "A1Cresult": "None", "max_glu_serum": "Norm", "diag_1": "038.2",
            "diag_2": "38", "diag_3": "V45.9",
        } | extras

    return pd.DataFrame([
        row(8, 1, "[20-30)", "1", "<30"), row(2, 1, "[20-30)", "23", ">30"),
        row(18, 1, "[20-30)", "11"), row(4, 2, "[10-20)", "2"),
        row(3, 3, "[30-40)", "13"), row(1, 4, "[40-50)", "19"),
        row(11, 5, "[40-50)", "22"), row(10, 6, "[40-50)", "31"),
        row(7, 7, "[40-50)", "18"), row(6, 8, "[40-50)", "25"),
        row(5, 9, "[40-50)", "37"), row(9, 10, "[40-50)", "5"),
        row(12, 11, "[50-60)", "3", A1Cresult="?", max_glu_serum=">300"),
        row(13, 12, "[50-60)", "15", A1Cresult=">8", max_glu_serum="None"),
        row(14, 13, "[50-60)", "26"), row(15, 14, "[50-60)", "29"),
    ])


def test_rules_retain_encounters_independently_and_reconcile(encounters):
    result = construct(encounters, MAP, load_config())
    membership = result["members"].set_index("encounter_id")
    assert set(result["primary"].encounter_id) == {"8", "2", "11", "12", "13"}
    assert len(result["primary"].query("patient_nbr == '1'")) == 2
    assert membership.loc["18", "death_related"] and not membership.loc["18", "primary_included"]
    assert membership.loc["4", "first_exclusion_reason"] == "age_ineligible"
    assert membership.loc["4", "all_exclusion_reasons"] == "age_ineligible|acute_transfer"
    assert membership.loc["1", "all_exclusion_reasons"] == "death_related|hospice"
    assert membership.loc["9", "first_exclusion_reason"] == "disposition_review"
    assert result["summary"]["review_codes_otherwise_eligible"] == {"37": 1}
    assert result["summary"]["patients_with_both"] == 1
    assert result["flow"].sequential_excluded_records.sum() == len(encounters) - 5
    assert result["flow"].nonexclusive_excluded_records.sum() > len(encounters) - 5
    assert list(result["primary"][BINARY]) == [1, 0, 0, 0, 0]
    assert result["primary"].readmitted.tolist() == ["<30", ">30", "NO", "NO", "NO"]


def test_s1_only_explicit_unknown_or_not_available(encounters):
    result = construct(encounters, MAP, load_config())
    added = result["members"].query("s1_included and not primary_included")
    assert added.encounter_id.tolist() == ["10"]
    assert result["summary"]["s1_additional_patients"] == 1


def test_overall_tables_and_laboratory_states(encounters):
    frame = construct(encounters, MAP, load_config())["primary"]
    numeric = table1(frame, {"discharge_disposition_id": MAP})
    assert "readmitted" not in set(numeric.field)
    row = numeric.query("field == 'time_in_hospital'").iloc[0]
    assert (row.valid_records, row["median"], row.q1, row.q3, row.sd) == (5, 2, 2, 2, 0)
    categories = numeric.query("field == 'A1Cresult'").set_index("category")
    assert categories.loc["None", "percent"] == 60
    assert categories.loc["?", "percent"] == 20
    assert categories["n"].sum() == 5
    states = lab_summary(frame).set_index(["field", "state"])
    assert states.loc[("A1Cresult", "Unresolved"), "records"] == 1
    assert states.loc[("A1Cresult", "Unmeasured"), "records"] == 3
    assert states.loc[("max_glu_serum", "Measured abnormal"), "records"] == 1
    matrix = feature_matrix(frame).set_index("field")
    for field in ("patient_nbr", "encounter_id", "readmitted", BINARY, "discharge_disposition_id",
                  "full_source_patient_encounter_count"):
        assert matrix.loc[field, "blocked_from_predictors"]
    assert frame.diag_2.eq("38").all()
    with pytest.raises(ValueError, match="Synthetic schema mismatch"):
        fit("dummy", default_config(), frame)


@pytest.mark.parametrize(("value", "group"), [
    ("250.02", "Diabetes"), ("038.2", "Other shape-compatible"), ("38", "Unresolved"),
    ("428", "Circulatory"), ("162.1", "Neoplasms"), ("722", "Musculoskeletal"),
    ("585", "Genitourinary"), ("V45.9", "V-code"), ("E888.9", "E-code"), ("?", "Missing"),
])
def test_icd_keeps_short_code_unresolved(value, group):
    assert classify_icd(value)[1] == group


@pytest.mark.parametrize("operation", ["split", "fit", "impute", "test", "calibrate", "feature_select"])
def test_model_and_split_scope_not_authorized(operation):
    with pytest.raises(PermissionError):
        authorize(scope="official_cohort", operation=operation)


def test_lock_blocks_review_and_never_overwrites(encounters, tmp_path):
    config = load_config()
    source = {"files": {ENCOUNTERS: {"sha256": "0" * 64}, MAPPING: {"sha256": "1" * 64}}}
    with pytest.raises(PermissionError, match="disposition review"):
        publish(construct(encounters, MAP, config), source, CONFIG, config, freeze=True, parent=tmp_path)
    approved = construct(encounters[encounters.discharge_disposition_id.ne("37")], MAP, config)
    frozen = publish(approved, source, CONFIG, config, freeze=True, parent=tmp_path)
    manifest = verify_cohort(frozen, require_frozen=True)
    assert manifest["version"] == "cohort_v1" and manifest["records"] == 5
    assert manifest["config_sha256"] == manifest["files"]["cohort_config.yaml"]
    assert publish(approved, source, CONFIG, config, freeze=True, parent=tmp_path) == frozen
    modified = config | {"review_approval_source": "Different approval"}
    config_file = tmp_path / "different.yaml"
    config_file.write_text(yaml.safe_dump(modified), encoding="utf-8")
    with pytest.raises(FileExistsError):
        publish(approved, source, config_file, modified, freeze=True, parent=tmp_path)
    parquet = frozen / "primary_cohort.parquet"
    parquet.chmod(0o666)
    with parquet.open("ab") as stream:
        stream.write(b"modified")
    with pytest.raises(ValueError, match="SHA-256"):
        verify_cohort(frozen, require_frozen=True)
