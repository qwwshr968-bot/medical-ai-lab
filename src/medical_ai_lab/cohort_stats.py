"""Overall encounter-level statistics and conservative ICD-9-CM candidate groups."""
from __future__ import annotations

import pandas as pd

from .cohort import BINARY, PHASE02
from .core import authorize, write_json
from .uci_audit import FOCUS_MISSING, ICD, PREVIEW_FIELDS, frequencies, missing, patient_audit
from .uci_schema import DIAGNOSES, ENUMS, GROUPS, IDS, LABS, NUMBERS, TARGET, field_metadata
from .uci_source import PAPER

CDC_TABULAR = "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Publications/ICD9-CM/2008/"
CDC_README = CDC_TABULAR + "Readme09.txt"
CMS_V26 = "https://www.cms.gov/medicare/coding-billing/icd-10-codes/icd-9-cm-diagnosis-procedure-codes-abbreviated-and-full-code-titles"
GROUP_RANGES = {
    "Diabetes": (250, 250, ()),
    "Circulatory": (390, 459, (785,)),
    "Respiratory": (460, 519, (786,)),
    "Digestive": (520, 579, (787,)),
    "Genitourinary": (580, 629, (788,)),
    "Neoplasms": (140, 239, ()),
    "Musculoskeletal": (710, 739, ()),
    "Injury and poisoning": (800, 999, ()),
}
TABLE1_NUMBERS = NUMBERS
TABLE1_CATEGORIES = (
    "age", "gender", "race", *LABS, "insulin", "diabetesMed", "change", "admission_type_id",
    "admission_source_id", "medical_specialty", "payer_code", "discharge_disposition_id",
)
ADMIN_FIELDS = ("cohort_membership", "primary_included", "s1_included", "first_exclusion_reason",
                "all_exclusion_reasons", "full_source_patient_encounter_count")


def classify_icd(raw: str) -> tuple[str, str, str]:
    if raw in ("", "?", "NaN"):
        return "missing", "Missing", "Missing marker"
    if raw.isascii() and raw.isdecimal() and len(raw) < 3:
        return "short_numeric", "Unresolved", "Possible lost leading zero; no automatic assignment"
    if not ICD.fullmatch(raw):
        return "other_nonstandard", "Unresolved", "Nonstandard shape; no automatic assignment"
    if raw.startswith(("V", "E")):
        return "supplemental_shape", f"{raw[0]}-code", "Supplemental code by syntax, individual meaning unverified"
    stem = int(raw[:3])
    if not 1 <= stem <= 999:
        return "other_nonstandard", "Unresolved", "Numeric category 000 outside candidate ranges"
    for name, (start, stop, extras) in GROUP_RANGES.items():
        if start <= stem <= stop or stem in extras:
            return "range_candidate", name, "Table 2 range; individual code meaning unverified"
    return "other_numeric_shape", "Other shape-compatible", "Numeric shape only; not individually validated"


def icd_tables(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = []
    for field in DIAGNOSES:
        for raw, count in frequencies(frame[field]).items():
            status, group, detail = classify_icd(raw)
            rows.append({
                "field": field, "raw_code": raw, "records": count, "status": status,
                "candidate_group": group, "notes": detail,
                "source": f"{PAPER}#tab2 | {CDC_README}",
            })
    proposal = pd.DataFrame(rows)
    unresolved = proposal[proposal.candidate_group.eq("Unresolved")].copy()
    totals = proposal.groupby(["field", "candidate_group"], as_index=False).records.sum()
    return proposal, unresolved, totals


def table1(frame: pd.DataFrame, mappings: dict) -> pd.DataFrame:
    authorize(scope="official_cohort", operation="describe")
    group_for = {field: group for group, fields in GROUPS.items() for field in fields}
    rows = []
    n = len(frame)
    if not n:
        raise ValueError("Descriptive statistics require an eligible encounter")
    for field in TABLE1_NUMBERS:
        raw = frame[field]
        numeric = pd.to_numeric(raw, errors="coerce")
        valid = numeric.dropna()
        absent = int(missing(raw).sum())
        unparsable = int(numeric.isna().sum()) - absent
        rows.append({
            "domain": group_for[field], "field": field, "type": "numeric",
            "category": "", "encounter_denominator": n, "valid_records": len(valid),
            "missing_records": absent, "unparseable_records": unparsable,
            "mean": valid.mean(), "sd": valid.std(ddof=1), "median": valid.median(),
            "q1": valid.quantile(0.25), "q3": valid.quantile(0.75),
            "minimum": valid.min(), "maximum": valid.max(),
        })
    for field in TABLE1_CATEGORIES:
        series = frame[field]
        absent = int(missing(series).sum())
        for value, count in frequencies(series).items():
            label = mappings.get(field, {}).get(value, "")
            rows.append({
                "domain": group_for[field], "field": field, "type": "categorical",
                "category": value, "official_description": label, "n": count,
                "percent": 100 * count / n, "encounter_denominator": n,
                "valid_records": n - absent, "missing_records": absent,
            })
    return pd.DataFrame(rows)


def lab_summary(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for field in LABS:
        counts = {"Unmeasured": 0, "Measured normal": 0, "Measured abnormal": 0, "Unresolved": 0}
        for raw, number in frequencies(frame[field]).items():
            if raw == "None":
                category = "Unmeasured"
            elif raw == "Norm":
                category = "Measured normal"
            elif raw in ENUMS[field]:
                category = "Measured abnormal"
            else:
                category = "Unresolved"
            counts[category] += number
        rows.extend({"field": field, "state": name, "records": count,
                     "percent": 100 * count / len(frame)} for name, count in counts.items())
    return pd.DataFrame(rows)


def feature_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name in frame:
        if name == BINARY:
            row = {"field": name, "proposed_role": "Outcome Only",
                   "availability_at_discharge": "After discharge", "potential_leakage": "Future outcome",
                   "proposed_missing_handling": "Defined from legal source labels"}
        else:
            row = field_metadata(name)
            if name == "weight":
                row["proposed_missing_handling"] = "Propose exclusion; subject to Phase 3"
            elif name == "medical_specialty":
                row["proposed_missing_handling"] = "Review missing category and institutional portability"
            elif name == "payer_code":
                row["proposed_missing_handling"] = "Review administrative proxy; consider exclusion"
        rows.append(row | {"blocked_from_predictors": name in (*IDS, TARGET, BINARY, "discharge_disposition_id")})
    rows.extend({"field": field, "proposed_role": "Prohibited Feature", "blocked_from_predictors": True,
                 "potential_leakage": "Cohort administrative flag or full-source future information"}
                for field in ADMIN_FIELDS)
    return pd.DataFrame(rows)


def missingness(frame, source_missing):
    source = source_missing.set_index("field").missing_percentage
    rows = []
    for name in frame:
        absent = int(missing(frame[name]).sum())
        cohort_pct = 100 * absent / len(frame)
        raw_pct = source.get(name)
        rows.append({"field": name, "source_missing_percentage": raw_pct,
                     "cohort_missing_records": absent, "cohort_missing_percentage": cohort_pct,
                     "change_percentage_points": cohort_pct - raw_pct if raw_pct is not None else None,
                     "cohort_unmeasured_records": int(frame[name].eq("None").sum()) if name in LABS else 0,
                     "focus": name in FOCUS_MISSING})
    return pd.DataFrame(rows)


def statistics(result: dict, mappings: dict, source_missing: pd.DataFrame) -> dict[str, pd.DataFrame]:
    frame = result["primary"]
    icd, unresolved, diagnoses = icd_tables(frame)
    _, patient_distribution = patient_audit(frame)
    return {
        "TABLE_1_OVERALL": table1(frame, mappings), "FEATURE_ELIGIBILITY_MATRIX": feature_matrix(frame),
        "ICD_MAPPING_PROPOSAL": icd, "ICD_UNRESOLVED_SUMMARY": unresolved,
        "DISCHARGE_DISPOSITION_POLICY": result["policy"], "COHORT_FLOW_COUNTS": result["flow"],
        "diagnosis_groups": diagnoses, "lab_states": lab_summary(frame),
        "missingness_comparison": missingness(frame, source_missing),
        "patient_encounter_frequency": patient_distribution,
        "age_flow": pd.DataFrame.from_dict(result["summary"]["age_counts"], orient="index")
        .rename_axis("age_band").reset_index(),
        "preview_primary": frame.loc[:, list(PREVIEW_FIELDS)].head(25),
        "preview_s1": result["sensitivity"].loc[:, list(PREVIEW_FIELDS)].head(25),
        "frequency": pd.DataFrame(
            {"field": name, "value": val, "records": number}
            for name in dict.fromkeys([*TABLE1_NUMBERS, *TABLE1_CATEGORIES])
            for val, number in frequencies(frame[name]).items()
        ),
    }


def export(path, result, tables, manifest, output=PHASE02):
    (output / "tables").mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        directory = output if name.isupper() else output / "tables"
        table.to_csv(directory / f"{name}.csv", index=False, encoding="utf-8-sig")
    write_json(output / "COHORT_SUMMARY.json", result["summary"] | {
        "manifest": manifest, "relative_cohort_path": path.as_posix(),
        "icd_unresolved_slots": int(tables["ICD_UNRESOLVED_SUMMARY"].records.sum()),
    })
