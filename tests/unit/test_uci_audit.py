import csv
import io
from zipfile import ZipFile

import pandas as pd
import pytest

from medical_ai_lab import uci_source
from medical_ai_lab.core import SmokeConfig, authorize, default_config
from medical_ai_lab.models import fit
from medical_ai_lab.uci_audit import audit, diagnosis_group, read_encounters, read_mapping
from medical_ai_lab.uci_schema import DEFINITIONS, DISCHARGE, IDS, MAPPINGS, TARGET


def fixture_bytes():
    body = io.StringIO()
    writer = csv.DictWriter(body, fieldnames=list(DEFINITIONS))
    writer.writeheader()
    base = dict.fromkeys(DEFINITIONS, "No")
    base |= {
        "race": "?", "gender": "Female", "age": "[30-40)", "weight": "?",
        "admission_type_id": "1", "discharge_disposition_id": "1", "admission_source_id": "1",
        "time_in_hospital": "2", "payer_code": "?", "medical_specialty": "?",
        "num_lab_procedures": "4", "num_procedures": "0", "num_medications": "3",
        "number_outpatient": "2", "number_emergency": "0", "number_inpatient": "1",
        "diag_1": "008", "diag_2": "V45.9", "diag_3": "E888.9", "number_diagnoses": "3",
        "max_glu_serum": "None", "A1Cresult": "None", "diabetesMed": "Yes",
    }
    writer.writerows([
        base | {"encounter_id": "11", "patient_nbr": "1", TARGET: "<30"},
        base | {"encounter_id": "12", "patient_nbr": "1", "age": "[40-50)", TARGET: ">30",
                "A1Cresult": "Norm", "diag_1": "38", "discharge_disposition_id": "11"},
        base | {"encounter_id": "13", "patient_nbr": "2", TARGET: "NO", "num_medications": "-1",
                "diag_3": "?", "discharge_disposition_id": "13"},
    ])
    return body.getvalue().encode("utf-8")


@pytest.fixture
def official_mapping():
    return {
        "admission_type_id": {"1": "Emergency"},
        "admission_source_id": {"1": "Physician Referral"},
        "discharge_disposition_id": {
            "1": "Discharged to home", "11": "Expired", "13": "Hospice / home",
            "14": "Hospice / medical facility",
        },
    }


def mapping_bytes(mapping):
    csv_text = "\n,\n".join(
        "\n".join([f"{field},description", *[f"{code},{value}" for code, value in codes.items()]])
        for field, codes in mapping.items()
    )
    return csv_text.encode("ascii")


def zip_bytes(official_mapping):
    payload = io.BytesIO()
    with ZipFile(payload, "w") as package:
        package.writestr(uci_source.ENCOUNTERS, fixture_bytes())
        package.writestr(uci_source.MAPPING, mapping_bytes(official_mapping))
    return payload.getvalue()


def test_official_acquisition_and_read_only_manifest(tmp_path, monkeypatch, official_mapping):
    raw = tmp_path / "raw" / "uci_diabetes_130"
    payload = zip_bytes(official_mapping)

    class Response(io.BytesIO):
        headers = {"Content-Type": "application/zip"}

        def geturl(self):
            return uci_source.URL

    calls = []

    def download(request, timeout):
        calls.append(request.full_url)
        return Response(payload)

    monkeypatch.setattr(uci_source, "urlopen", download)
    manifest = uci_source.acquire(raw)
    assert calls == [uci_source.URL]
    assert manifest["files"][uci_source.ENCOUNTERS]["bytes"] == len(fixture_bytes())
    assert manifest["official_sha256"] is None and manifest["zip_crc_checked"]
    assert uci_source.verify(raw) == manifest == uci_source.acquire(raw)
    assert calls == [uci_source.URL]
    path = raw / uci_source.ENCOUNTERS
    path.chmod(0o666)
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="differs"):
        uci_source.acquire(raw)
    assert calls == [uci_source.URL]


def test_archive_missing_mapping_rejected(tmp_path):
    path = tmp_path / "source.zip"
    with ZipFile(path, "w") as package:
        package.writestr(uci_source.ENCOUNTERS, fixture_bytes())
    with pytest.raises(ValueError, match="both expected"):
        uci_source.unpack(path, tmp_path)
    assert not (tmp_path / uci_source.ENCOUNTERS).exists()
    assert not uci_source.official_archive("https://example.com/static/public/296/data.zip")


def test_csv_raw_forms_and_ragged_error(tmp_path):
    path = tmp_path / "encounters.csv"
    path.write_bytes(fixture_bytes())
    frame = read_encounters(path)
    assert frame.diag_1.tolist()[:2] == ["008", "38"]
    assert frame.A1Cresult.tolist()[:2] == ["None", "Norm"]
    assert frame.race.eq("?").all()
    path.write_bytes(path.read_bytes() + b"bad,row\n")
    with pytest.raises(ValueError, match="physical line"):
        read_encounters(path)


def test_mapping_categories_and_duplicate_codes(tmp_path, official_mapping):
    path = tmp_path / "map.csv"
    path.write_bytes(mapping_bytes(official_mapping))
    assert read_mapping(path) == official_mapping
    path.write_bytes(path.read_bytes() + b"\n14,duplicate")
    with pytest.raises(ValueError, match="Repeated mapping code"):
        read_mapping(path)
    assert DISCHARGE["In-hospital death (Expired)"] == ("11",)
    assert set(official_mapping) == set(MAPPINGS)


def test_full_source_summary_and_invalid_findings(tmp_path, official_mapping):
    path = tmp_path / "encounters.csv"
    path.write_bytes(fixture_bytes())
    frame = read_encounters(path)
    summary, tables = audit(frame, official_mapping)
    assert summary["records"] == 3 and summary["fields"] == 50
    assert summary["patients"]["unique_patients"] == 2
    assert summary["patients"]["repeat_patients"] == 1
    assert summary["patients"]["repeat_encounters"] == 2
    assert summary["patients"]["multiple_valid_age_bands"] == 1
    assert summary["outcome"]["positive"] == 1 and summary["outcome"]["negative"] == 2
    assert summary["outcome"]["ap_no_skill_reference"] == pytest.approx(1 / 3)
    assert summary["lab_states"]["A1Cresult"]["None"] == 2
    assert summary["icd"][0]["nonstandard"] == 1
    assert summary["discharge"]["In-hospital death (Expired)"] == 1
    assert all(not codes for codes in summary["unmapped"].values())
    dictionary = tables["DATA_DICTIONARY"].set_index("field")
    assert set(dictionary.index) == set(frame.columns)
    assert set(dictionary.loc[list(IDS), "proposed_role"]) == {"Grouping Only"}
    assert dictionary.loc[TARGET, "proposed_role"] == "Outcome Only"
    assert dictionary.loc["A1Cresult", "missing_count"] == 0
    assert dictionary.loc["A1Cresult", "unmeasured_count"] == 2
    assert dictionary.loc["race", "missing_count"] == 3
    issue = tables["quality_issues"].query("field == 'num_medications' and affected_count == 1")
    assert len(issue) == 1
    assert set(tables["preview"]).isdisjoint((*IDS, TARGET))
    assert set(tables["field_frequencies"].field).isdisjoint(IDS)
    assert path.read_bytes() == fixture_bytes()


@pytest.mark.parametrize(("code", "group"), [
    ("250.02", "Diabetes mellitus"), ("428", "Circulatory"), ("486", "Respiratory"),
    ("571", "Digestive"), ("585.6", "Genitourinary"), ("V45.9", "V code"),
    ("E888.9", "E code"), ("?", "Missing marker"), ("38", "Nonstandard shape"),
])
def test_icd_groups_preserve_source(code, group):
    assert diagnosis_group(code) == group


@pytest.mark.parametrize("operation", ["freeze_cohort", "split", "fit", "test", "calibrate", "select"])
def test_official_data_operations_locked(operation):
    with pytest.raises(PermissionError):
        authorize(scope="official_audit", operation=operation)


def test_model_backend_rejects_official_data(tmp_path):
    path = tmp_path / "encounters.csv"
    path.write_bytes(fixture_bytes())
    with pytest.raises(ValueError, match="Synthetic schema"):
        fit("dummy", default_config(), read_encounters(path))
    with pytest.raises(ValueError):
        SmokeConfig.model_validate(default_config().model_dump() | {"scope": "official_audit"})
    with pytest.raises(PermissionError):
        fit("dummy", default_config().model_copy(update={"scope": "official_audit"}), pd.DataFrame())
