"""Reproducible, full-source, non-modeling audit of the UCI diabetes release."""
from __future__ import annotations

import csv
import json
import re
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from .core import OUTPUTS, authorize, write_json
from .uci_schema import (
    AGES, DEFINITIONS, DIAGNOSES, DISCHARGE, DRUGS, ENUMS, IDS, LABS, MAPPINGS,
    MISSING, NUMBERS, OUTCOMES, SPECIAL, TARGET, field_metadata,
)
from .uci_source import ENCOUNTERS, MAPPING, RAW, verify

PHASE01 = OUTPUTS / "phase01"
SCOPE = "Full-source descriptive audit"
ICD = re.compile(r"(?:[0-9]{3}(?:\.[0-9]{1,2})?|V[0-9]{2}(?:\.[0-9]{1,2})?|E[0-9]{3}(?:\.[0-9])?)")
PREVIEW_FIELDS = ("age", "gender", "admission_type_id", "time_in_hospital",
                  "num_lab_procedures", "num_medications", "A1Cresult", "max_glu_serum")
FOCUS_MISSING = ("weight", "payer_code", "medical_specialty", "race", *DIAGNOSES, *LABS)


def read_encounters(path: Path) -> pd.DataFrame:
    authorize(scope="official_audit", operation="read")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        columns = next(reader, [])
        if set(columns) != set(DEFINITIONS) or len(columns) != len(DEFINITIONS):
            raise ValueError("UCI header has unexpected or duplicate fields")
        rows = []
        for row in reader:
            if len(row) != len(columns):
                raise ValueError(f"Unexpected number of columns near physical line {reader.line_num}")
            rows.append(row)
    if not rows:
        raise ValueError("UCI encounter file has no rows")
    return pd.DataFrame(rows, columns=columns)


def read_mapping(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        blocks = {}
        active = None
        for code, description in csv.reader(stream, strict=True):
            code, description = code.strip(), description.strip()
            if not code and not description:
                active = None
            elif code in MAPPINGS and description == "description":
                if code in blocks:
                    raise ValueError(f"Repeated mapping block: {code}")
                active = code
                blocks[code] = {}
            elif active is None or not code.isdecimal() or not description:
                raise ValueError("Unexpected row in official mapping file")
            elif code in blocks[active]:
                raise ValueError(f"Repeated mapping code: {active}/{code}")
            else:
                blocks[active][code] = description
    if set(blocks) != set(MAPPINGS):
        raise ValueError("Incomplete official mapping")
    return blocks


def missing(series: pd.Series) -> pd.Series:
    return series.isin(MISSING)


def frequencies(series: pd.Series) -> dict[str, int]:
    return {str(name): int(count) for name, count in series.value_counts().items()}


def distinct_valid(series: pd.Series) -> pd.Series:
    return series[~missing(series)]


def patient_audit(frame: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    available = frame[~missing(frame.patient_nbr)]
    groups = available.groupby("patient_nbr", sort=False)
    counts = groups.size()
    if counts.empty:
        raise ValueError("No patient identifiers available for patient-level audit")
    repeats = counts[counts >= 2]
    age = available[available.age.isin(AGES)].groupby("patient_nbr").age.nunique()
    gender = available[available.gender.isin(("Male", "Female"))].groupby("patient_nbr").gender.nunique()
    race = available[available.race.isin(ENUMS["race"])].groupby("patient_nbr").race.nunique()
    summary = {
        "unique_patients": int(counts.size), "encounters_with_patient_id": int(counts.sum()),
        "mean_encounters": float(counts.mean()), "median_encounters": float(counts.median()),
        "q1_encounters": float(counts.quantile(0.25)), "q3_encounters": float(counts.quantile(0.75)),
        "max_encounters": int(counts.max()), "one_encounter": int((counts == 1).sum()),
        "two_encounters": int((counts == 2).sum()), "three_or_more": int((counts >= 3).sum()),
        "repeat_patients": int(repeats.size), "repeat_patient_fraction": repeats.size / counts.size,
        "repeat_encounters": int(repeats.sum()),
        "repeat_encounter_fraction": float(repeats.sum() / len(frame)),
        "multiple_valid_age_bands": int((age > 1).sum()),
        "conflicting_known_gender": int((gender > 1).sum()),
        "multiple_known_race_categories": int((race > 1).sum()),
    }
    by_count = counts.value_counts().sort_index().rename_axis("encounters_per_patient")
    return summary, by_count.rename("patients").reset_index()


def outcome_audit(series: pd.Series) -> dict:
    counts = frequencies(series)
    positive = counts.get("<30", 0)
    negative = counts.get(">30", 0) + counts.get("NO", 0)
    valid = positive + negative
    return {"counts": counts, "positive": positive, "negative": negative,
            "missing": int(missing(series).sum()), "illegal": int((~series.isin((*OUTCOMES, *MISSING))).sum()),
            "positive_fraction_full_source": positive / len(series),
            "ap_no_skill_reference": positive / valid if valid else None,
            "negative_to_positive": negative / positive if positive else None}


def diagnosis_group(code: str) -> str:
    if code in MISSING:
        return "Missing marker"
    if ICD.fullmatch(code) is None:
        return "Nonstandard shape"
    if code.startswith(("V", "E")):
        return f"{code[0]} code"
    stem = int(code[:3])
    if stem == 250:
        return "Diabetes mellitus"
    if 390 <= stem <= 459 or stem == 785:
        return "Circulatory"
    if 460 <= stem <= 519 or stem == 786:
        return "Respiratory"
    if 520 <= stem <= 579 or stem == 787:
        return "Digestive"
    if 580 <= stem <= 629 or stem == 788:
        return "Genitourinary"
    if 800 <= stem <= 999:
        return "Injury and poisoning"
    return "Other numeric ICD-9 shape"


def diagnostic_audit(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    definitions, groups = [], []
    for field in DIAGNOSES:
        counts = frequencies(frame[field])
        categorized = {}
        for code, count in counts.items():
            group = diagnosis_group(code)
            categorized[group] = categorized.get(group, 0) + count
        groups.extend({"field": field, "category": category, "count": count}
                      for category, count in categorized.items())
        valid = {code: count for code, count in counts.items() if ICD.fullmatch(code)}
        definitions.append({
            "field": field, "shape_compatible_distinct": len(valid),
            "shape_compatible_rows": sum(valid.values()),
            "missing": categorized.get("Missing marker", 0),
            "nonstandard": categorized.get("Nonstandard shape", 0),
            "nonstandard_values": json.dumps({code: count for code, count in counts.items()
                                              if diagnosis_group(code) == "Nonstandard shape"}),
            "decimal_rows": sum(count for code, count in valid.items() if "." in code),
            "v_rows": categorized.get("V code", 0), "e_rows": categorized.get("E code", 0),
        })
    return pd.DataFrame(definitions), pd.DataFrame(groups)


def mapping_stats(frame: pd.DataFrame, maps: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for field, mapping in maps.items():
        observed = frequencies(frame[field])
        duplicate_labels = pd.Series(list(mapping.values())).str.casefold().value_counts()
        for code in dict.fromkeys([*mapping, *observed]):
            label = mapping.get(code)
            rows.append({
                "field": field, "code": code, "description": label or "Unmapped",
                "records": observed.get(code, 0), "mapped": label is not None,
                "special_category": label in SPECIAL if label else False,
                "repeated_description": bool(label and duplicate_labels[label.casefold()] > 1),
            })
    inverse = {code: group for group, codes in DISCHARGE.items() for code in codes}
    observed = frame.discharge_disposition_id.map(inverse).fillna("Other unmapped")
    discharge = observed.value_counts().rename_axis("candidate_category").reset_index(name="records")
    return pd.DataFrame(rows), discharge


def field_catalog(frame: pd.DataFrame, maps: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    catalog, category_rows, numeric_rows = [], [], []
    for field in frame:
        series = frame[field]
        observed = frequencies(series)
        absent = int(missing(series).sum())
        valid = ENUMS.get(field)
        if field in IDS:
            strings = "Opaque identifier; values withheld"
        elif field in NUMBERS:
            numbers = pd.to_numeric(distinct_valid(series), errors="coerce").dropna()
            numeric_rows.append({"field": field, "min": int(numbers.min()) if len(numbers) else None,
                                 "max": int(numbers.max()) if len(numbers) else None,
                                 "median": float(numbers.median()) if len(numbers) else None})
            strings = "Integer count; observed min/max in numeric_summary.csv"
        else:
            # Official domains stay separate from observed values.
            strings = (json.dumps(maps[field], ensure_ascii=False) if field in maps else
                       json.dumps(valid, ensure_ascii=False) if valid is not None else
                       "See category frequencies; exhaustive clinical domain unverified")
        meta = field_metadata(field)
        catalog.append(meta | {
            "missing_representation": "? | empty | NaN (lexical markers)",
            "missing_count": absent, "missing_percentage": 100 * absent / len(frame),
            "unmeasured_count": observed.get("None", 0) if field in LABS else 0,
            "unknown_token_count": sum(observed.get(token, 0) for token in SPECIAL),
            "unique_raw_values": len(observed), "valid_categories": strings,
            "observed_missing_tokens": json.dumps({token: observed[token] for token in MISSING if token in observed}),
        })
        if field not in IDS:
            for value, count in observed.items():
                kind = ("missing_marker" if value in MISSING else
                        "unmeasured" if field in LABS and value == "None" else
                        "unknown_token" if value in SPECIAL else "observed")
                category_rows.append({"field": field, "value": value, "count": count,
                                      "fraction": count / len(frame), "state": kind})
    return pd.DataFrame(catalog), pd.DataFrame(category_rows), pd.DataFrame(numeric_rows)


def quality(frame: pd.DataFrame, maps: dict, patients: dict, diagnostic: pd.DataFrame) -> pd.DataFrame:
    issues = []

    def issue(field, count, meaning, evidence, action, severity="review"):
        issues.append({"issue_id": f"Q{len(issues) + 1:03}", "field": field,
                       "affected_count": int(count), "clinical_interpretation": meaning,
                       "evidence": evidence, "proposed_action": action, "severity": severity,
                       "requires_researcher_approval": True})

    for field in frame:
        series = frame[field]
        issue(field, missing(series).sum(), "Lexical missing values", "?, empty, NaN",
              "Review field-dependent missingness strategy")
    for field, valid in ENUMS.items():
        issue(field, (~frame[field].isin((*valid, *MISSING))).sum(),
              "Value outside documented/release domain", "Exact string comparison",
              "Inspect values and retain source")
    for name in (*IDS, *NUMBERS):
        valid = distinct_valid(frame[name])
        non_integer = ~valid.str.fullmatch(r"-?[0-9]+")
        issue(name, non_integer.sum(), "Malformed numeric representation", "Integer syntax",
              "Review integrity and preserve source strings")
        numbers = pd.to_numeric(valid, errors="coerce")
        if name == "time_in_hospital":
            bad = (numbers < 1) | (numbers > 14)
            note = "Outside UCI source stay window of 1 to 14 days"
        else:
            bad = numbers <= 0 if name in (*IDS, "number_diagnoses", "num_lab_procedures", "num_medications") else numbers < 0
            note = "Zero or negative violates documented expectation" if name in (
                *IDS, "number_diagnoses", "num_lab_procedures", "num_medications") else "Negative count"
        issue(name, bad.sum(), note, "Published source criteria or count domain", "Review; no automatic deletion")
    for field, mapping in maps.items():
        issue(field, (~frame[field].isin((*mapping, *MISSING))).sum(), "Code absent from dictionary",
              "Official mapping", "Review coding and source documentation")
        special_codes = [code for code, desc in mapping.items() if desc in SPECIAL]
        issue(field, frame[field].isin(special_codes).sum(), "Administrative unknown or null code",
              "Separate from lexical missing", "Keep administrative status available for protocol review")
    for row in diagnostic.itertuples(index=False):
        issue(row.field, row.nonstandard, "Nonstandard ICD-9-CM string shape",
              row.nonstandard_values, "Check against versioned terminology before grouping")
    issue("encounter_id", distinct_valid(frame.encounter_id).duplicated(keep=False).sum(),
          "Records sharing an encounter identifier", "Duplicate ID among nonmissing values",
          "Adjudicate encounter provenance before counting unique encounters", "high")
    issue("all_fields", frame.duplicated(keep=False).sum(), "Rows involved in exact duplication",
          "Equality of all raw fields", "Review repeated rows with source metadata", "high")
    for field, key in (("age", "multiple_valid_age_bands"), ("gender", "conflicting_known_gender"),
                       ("race", "multiple_known_race_categories")):
        issue(field, patients[key], "Patient groups with more than one known value",
              "Count unit here is patients", "Age bands may change; inspect demographic inconsistencies")
    for field in DRUGS:
        if frame[field].nunique() == 1:
            issue(field, len(frame), "Constant observed medication status", "Raw cardinality is one",
                  "Retain raw values; review candidate before authorization")
    return pd.DataFrame(issues)


def cohort_impacts(frame: pd.DataFrame, maps: dict) -> pd.DataFrame:
    actual = maps["discharge_disposition_id"]
    expected = {"11": "Expired", "13": "Hospice / home", "14": "Hospice / medical facility"}
    if any(actual.get(code) != label for code, label in expected.items()):
        raise ValueError("Official death/hospice definitions differ from audit rule assumptions")
    disposition = frame.discharge_disposition_id
    ids_valid = frame.patient_nbr.str.fullmatch("[1-9][0-9]*")
    encounter_ok = frame.encounter_id.str.fullmatch("[1-9][0-9]*")
    suspect_key = frame.encounter_id.duplicated(keep=False) | ~encounter_ok
    deaths = disposition.isin(DISCHARGE["In-hospital death (Expired)"])
    hospice = disposition.isin(DISCHARGE["Hospice disposition"] + DISCHARGE["Other expired / hospice-coded death"])
    acute_transfer = disposition.isin(DISCHARGE["Acute hospital transfer"])
    unknown = disposition.isin(DISCHARGE["Unknown / unmapped"]) | ~disposition.isin(actual)
    pediatric_mixed = frame.age.isin(AGES[:2])
    invalid_age = ~frame.age.isin(AGES)
    invalid_label = ~frame[TARGET].isin(OUTCOMES)
    base = ~ids_valid | suspect_key | invalid_label
    adult_restriction = pediatric_mixed | invalid_age
    primary = base | deaths | hospice | acute_transfer | unknown | adult_restriction
    masks = {
        "Invalid or missing patient ID": ~ids_valid,
        "Invalid or shared encounter key": suspect_key,
        "Missing or illegal label": invalid_label,
        "In-hospital death": deaths, "Hospice or hospice-coded death": hospice,
        "Acute hospital transfer": acute_transfer, "Unknown disposition": unknown,
        "Age bands below 20 or invalid": adult_restriction,
        "Recommended draft exclusion union": primary,
        "Alternative union retaining coded transfers and unknown dispositions": base | deaths | hospice | adult_restriction,
        "Sensitivity union restricting to home/supported home": primary | ~disposition.isin(DISCHARGE["Home, including supported home"]),
        "Sensitivity union including all documented ages": base | deaths | hospice | acute_transfer | unknown | invalid_age,
    }
    return pd.DataFrame([{"candidate_rule": name, "affected_records": int(mask.sum()),
                          "affected_patients": distinct_valid(frame.loc[mask, "patient_nbr"]).nunique()}
                         for name, mask in masks.items()])


def audit(frame: pd.DataFrame, maps: dict) -> tuple[dict, dict[str, pd.DataFrame]]:
    authorize(scope="official_audit", operation="describe")
    patient, patient_counts = patient_audit(frame)
    outcome = outcome_audit(frame[TARGET])
    catalog, category, numeric = field_catalog(frame, maps)
    diagnostic, diagnostic_groups = diagnostic_audit(frame)
    mapping, discharge = mapping_stats(frame, maps)
    focus = pd.DataFrame({field: missing(frame[field]).astype("int64") for field in FOCUS_MISSING})
    co_missing = (focus.T @ focus / len(frame)).rename_axis("field").reset_index()
    tables = {
        "patient_frequency": patient_counts, "field_frequencies": category, "numeric_summary": numeric,
        "missingness": catalog[["field", "missing_count", "missing_percentage", "unmeasured_count",
                                "unknown_token_count", "observed_missing_tokens"]],
        "missingness_cooccurrence": co_missing, "icd_syntax": diagnostic,
        "icd_groups": diagnostic_groups, "official_mapping": mapping, "discharge_groups": discharge,
        "quality_issues": quality(frame, maps, patient, diagnostic),
        "cohort_rule_impacts": cohort_impacts(frame, maps),
        "outcome_distribution": pd.DataFrame([{"label": key, "records": count,
                                               "fraction": count / len(frame)}
                                              for key, count in outcome["counts"].items()]),
        "preview": frame.loc[:, list(PREVIEW_FIELDS)].head(25),
        "schema_by_group": catalog.groupby("group", sort=False).size().rename("fields").reset_index(),
    }
    summary = {
        "scope": SCOPE, "official_records": 101766, "records": len(frame), "official_features": 47,
        "fields": frame.shape[1], "headers": list(frame.columns), "encoding": "UTF-8 (strict decode)",
        "raw_value_storage": "string, including identifiers, labels, ICD and None",
        "duplicate_rows_after_first": int(frame.duplicated().sum()),
        "duplicate_encounter_rows_after_first": int(distinct_valid(frame.encounter_id).duplicated().sum()),
        "missing_encounter_ids": int(missing(frame.encounter_id).sum()),
        "missing_patient_ids": int(missing(frame.patient_nbr).sum()),
        "patients": patient, "outcome": outcome,
        "lab_states": {name: frequencies(frame[name]) for name in LABS},
        "unmapped": {field: frequencies(frame.loc[~frame[field].isin(maps[field]), field])
                     for field in MAPPINGS},
        "discharge": dict(zip(discharge.candidate_category, discharge.records, strict=True)),
        "missing_top": catalog.sort_values("missing_count", ascending=False).head(12)[
            ["field", "missing_count", "missing_percentage"]].to_dict(orient="records"),
        "cohort_impacts": tables["cohort_rule_impacts"].to_dict(orient="records"),
        "icd": diagnostic.to_dict(orient="records"),
    }
    tables["DATA_DICTIONARY"] = catalog
    tables["FEATURE_ELIGIBILITY_MATRIX"] = catalog[[
        "field", "group", "proposed_role", "availability_at_discharge", "potential_leakage",
        "proposed_missing_handling", "uncertainty_or_notes", "source_reference",
    ]]
    return summary, tables


def export_audit(raw: Path = RAW, output: Path = PHASE01) -> dict:
    from .partition import SPLIT

    if raw.resolve() == RAW.resolve() and (SPLIT / "SPLIT_LOCK.json").is_file():
        raise PermissionError("Use historical aggregates after Test sealing")
    manifest = verify(raw)
    frame = read_encounters(raw / ENCOUNTERS)
    summary, tables = audit(frame, read_mapping(raw / MAPPING))
    post = verify(raw)
    if post != manifest:
        raise ValueError("Source manifest changed during audit")
    summary.update(audited_at_utc=datetime.now(UTC).isoformat(), source=manifest, raw_sha256_verified=True)
    (output / "tables").mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        directory = output if name.isupper() else output / "tables"
        table.to_csv(directory / f"{name}.csv", index=False, encoding="utf-8-sig")
    write_json(output / "RAW_DATA_SHA256.json", manifest["files"])
    write_json(output / "AUDIT_SUMMARY.json", summary)
    return summary
