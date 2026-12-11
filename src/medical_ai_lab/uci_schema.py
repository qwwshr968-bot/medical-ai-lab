"""Column semantics and candidate research roles for the UCI release."""
from .uci_source import PAGE, PAPER

IDS = ("encounter_id", "patient_nbr")
TARGET = "readmitted"
OUTCOMES = ("<30", ">30", "NO")
MAPPINGS = ("admission_type_id", "admission_source_id", "discharge_disposition_id")
DIAGNOSES = ("diag_1", "diag_2", "diag_3")
LABS = ("A1Cresult", "max_glu_serum")
AGES = tuple(f"[{age}-{age + 10})" for age in range(0, 100, 10))
DRUG_STATES = ("No", "Steady", "Up", "Down")
DRUGS = (
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
    "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
    "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide",
    "examide", "citoglipton", "insulin", "glyburide-metformin", "glipizide-metformin",
    "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone",
)
COUNTS = (
    "num_lab_procedures", "num_procedures", "num_medications", "number_outpatient",
    "number_emergency", "number_inpatient", "number_diagnoses",
)
NUMBERS = ("time_in_hospital", *COUNTS)
ENUMS = {
    "age": AGES, "gender": ("Female", "Male", "Unknown/Invalid"),
    "race": ("Caucasian", "AfricanAmerican", "Asian", "Hispanic", "Other"),
    "A1Cresult": ("None", "Norm", ">7", ">8"),
    "max_glu_serum": ("None", "Norm", ">200", ">300"),
    "change": ("Ch", "No"), "diabetesMed": ("Yes", "No"),
    TARGET: OUTCOMES, **dict.fromkeys(DRUGS, DRUG_STATES),
}
MISSING = ("?", "", "NaN")
SPECIAL = ("Unknown", "Unknown/Invalid", "Not Available", "Not Mapped", "NULL")
# These candidate audit categories are derived from the names in IDS_mapping.csv.
DISCHARGE = {
    "Home, including supported home": ("1", "6", "8"),
    "Acute hospital transfer": ("2", "10", "29"),
    "Long-term, skilled nursing or rehabilitation": ("3", "4", "22", "23", "24"),
    "Other facility or institutional transition": ("5", "15", "27", "28", "30"),
    "In-hospital death (Expired)": ("11",),
    "Other expired / hospice-coded death": ("19", "20", "21"),
    "Hospice disposition": ("13", "14"),
    "Unknown / unmapped": ("18", "25", "26"),
    "Other disposition": ("7", "9", "12", "16", "17"),
}
GROUPS = {
    "Identifier Variables": IDS,
    "Demographic Variables": ("race", "gender", "age", "weight"),
    "Historical Healthcare Utilization": ("number_outpatient", "number_emergency", "number_inpatient"),
    "Current Hospitalization Information": ("time_in_hospital", *COUNTS[:3]),
    "Diagnostic Information": (*DIAGNOSES, "number_diagnoses"),
    "Medication Information": (*DRUGS, "change", "diabetesMed"),
    "Laboratory Information": LABS,
    "Admission and Discharge Information": MAPPINGS,
    "Outcome": (TARGET,),
    "Administrative or Other Information": ("payer_code", "medical_specialty"),
}

# Bilingual summaries paraphrase UCI metadata and Strack et al., Table 1.
DEFINITIONS = {
    "encounter_id": ("Unique inpatient encounter identifier", "单次住院记录标识符", "ID"),
    "patient_nbr": ("Identifier shared by a patient's records", "跨记录关联同一患者的标识符", "ID"),
    "race": ("Recorded race or ethnicity category", "数据集记录的种族或族裔类别", "category"),
    "gender": ("Recorded gender category", "数据集记录的性别类别", "category"),
    "age": ("Age in ten-year intervals", "以十岁为跨度的年龄区间", "years (band)"),
    "weight": ("Recorded weight bracket in pounds", "以磅表示的记录体重区间", "lb (band)"),
    "admission_type_id": ("Administrative category of current admission", "本次入院类别代码", "code"),
    "admission_source_id": ("Source or referral pathway of admission", "入院来源或转诊途径代码", "code"),
    "discharge_disposition_id": ("Disposition at the end of the encounter", "本次住院结束时记录的出院去向代码", "code"),
    "time_in_hospital": ("Elapsed inpatient stay", "从入院至出院的住院时长", "days"),
    "payer_code": ("Recorded administrative payer group", "记录的行政支付方类别", "code"),
    "medical_specialty": ("Recorded specialty of admitting physician", "接诊医师的记录专科", "category"),
    "num_lab_procedures": ("Laboratory procedures during this encounter", "本次住院实验室检查次数", "count"),
    "num_procedures": ("Nonlaboratory procedures during this encounter", "本次住院非实验室操作次数", "count"),
    "num_medications": ("Distinct generic medications during this encounter", "本次住院用药通用名数量", "count"),
    "number_outpatient": ("Outpatient visits in the preceding year", "本次住院前一年门诊次数", "count"),
    "number_emergency": ("Emergency visits in the preceding year", "本次住院前一年急诊次数", "count"),
    "number_inpatient": ("Inpatient visits in the preceding year", "本次住院前一年住院次数", "count"),
    "diag_1": ("Primary recorded diagnosis in ICD-9-CM form", "记录的主要诊断，ICD-9-CM 表达", "code"),
    "diag_2": ("Secondary recorded diagnosis in ICD-9-CM form", "记录的次要诊断，ICD-9-CM 表达", "code"),
    "diag_3": ("Additional recorded diagnosis in ICD-9-CM form", "记录的另一项次要诊断，ICD-9-CM 表达", "code"),
    "number_diagnoses": ("Number of diagnoses entered", "录入诊断数量", "count"),
    "max_glu_serum": ("Serum glucose result band or not measured", "血清血糖结果分档或未检测", "reported band"),
    "A1Cresult": ("HbA1c result band or not measured", "糖化血红蛋白结果分档或未检测", "% (band)"),
    "change": ("Change of diabetes medication or dose", "降糖用药品种或剂量是否调整", "category"),
    "diabetesMed": ("Presence of diabetes medication", "是否记录降糖用药", "category"),
    TARGET: ("First subsequent inpatient readmission recorded in the source", "来源库记录的首次后续住院", "days (band)"),
    **{name: (f"During-encounter status of {name}", f"本次住院期间 {name} 的用药状态",
              "category") for name in DRUGS},
}


def field_metadata(name: str) -> dict:
    group = next(group for group, fields in GROUPS.items() if name in fields)
    definition, definition_cn, unit = DEFINITIONS[name]
    role, availability, risk, notes = (
        "Conditional Candidate", "Expected by discharge; verify extraction time",
        "Verify timestamp and deployment availability", "Final use awaits Phase 2/3 review",
    )
    if name in IDS:
        role, availability, risk, notes = (
            "Grouping Only", "Administrative source field", "Prohibited as a predictor",
            "Patient grouping only" if name == "patient_nbr" else "Encounter traceability only",
        )
    elif name == TARGET:
        role, availability, risk, notes = (
            "Outcome Only", "After discharge", "Direct future outcome", "Unavailable at prediction",
        )
    elif name in ("age", "admission_type_id", "admission_source_id", *NUMBERS):
        role = "Eligible Candidate"
    if name in ("number_inpatient", "number_outpatient", "number_emergency"):
        availability = "Historical, one year before index encounter per Table 1"
        risk = "Verify index-date anchoring and exclusion of current/future visits"
    elif name == "time_in_hospital":
        availability = "Known at completed discharge; verify scoring timestamp"
        risk = "Timing mismatch if score is requested before discharge"
    elif name == "discharge_disposition_id":
        role, availability, risk, notes = (
            "Prohibited Feature", "Operational finalization timestamp unverified",
            "Proxy for death, hospice, transfer and discharge decisions",
            "Proposed use as cohort evidence only pending clinical review",
        )
    elif name in DIAGNOSES or name == "number_diagnoses":
        risk = "Retrospective coding may finalize after discharge"
        notes = "Raw ICD text retained; clinical code validation and grouper pending"
    elif name in LABS:
        risk = "Verify measurement/release timing and selective ordering"
        notes = "None means unmeasured; Norm is measured normal. Exact source thresholds may be coarsened."
    elif name in DRUGS or name in ("change", "diabetesMed"):
        risk = "Treatment and documentation timing; verify availability at intended score"
        notes = "In-encounter records; not a verified discharge or outpatient prescription list"
        if name == "citoglipton":
            notes += "; this is the released header, though the Table 1 drug list differs"
    elif name in ("payer_code", "medical_specialty"):
        role = "Uncertain"
        risk = "Administrative proxy for access, site or case mix"
    elif name in ("race", "gender"):
        risk = "Sensitive attribute; intended use and fairness policy require clinical review"
    dtype = ("integer (audited lexical form)" if name in NUMBERS else
             "categorical code (string)" if name in (*MAPPINGS, *DIAGNOSES) else
             "identifier (string)" if name in IDS else "categorical string")
    proposal = ("Keep identifier isolated" if name in IDS else
                "Keep separate outcome field" if name == TARGET else
                "Preserve distinct unmeasured category" if name in LABS else
                "Review high missingness before inclusion" if name in ("weight", "payer_code", "medical_specialty")
                else "Consider explicit unknown level or missing indicator after approval")
    return {
        "field": name, "group": group, "definition_en": definition, "definition_cn": definition_cn,
        "logical_type": dtype, "unit": unit, "availability_at_discharge": availability,
        "potential_leakage": risk, "proposed_role": role, "proposed_missing_handling": proposal,
        "source_reference": f"{PAGE} | {PAPER}#tab1" + (
            " | official IDS_mapping.csv" if name in MAPPINGS else ""),
        "uncertainty_or_notes": notes,
    }
