"""Deterministic cohort adjudication and immutable local publication."""
from __future__ import annotations

import json
import platform
import re
import stat
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep

import pandas as pd
import yaml

from .core import DATA, OUTPUTS, ROOT, authorize, digest, git_commit, write_json
from .uci_audit import outcome_audit, patient_audit, read_encounters, read_mapping
from .uci_schema import AGES, IDS, OUTCOMES, TARGET
from .uci_source import ENCOUNTERS, MAPPING, RAW, sha256, verify

PHASE02 = OUTPUTS / "phase02"
CONFIG = ROOT / "configs" / "cohort_decisions.yaml"
COHORT_PARENT = DATA / "processed" / "baseline_001"
CANDIDATE_PARENT = DATA / "interim" / "baseline_001"
BINARY = "readmission_early_binary"
SWING_REFERENCE = "https://www.cms.gov/medicare/payment/prospective-payment-systems/skilled-nursing-facility-snf/swing-bed-providers"
STEPS = ("invalid_key", "age_ineligible", "death_related", "hospice", "acute_transfer",
         "unknown_disposition", "disposition_review", "invalid_outcome")
FILES = ("primary_cohort.parquet", "cohort_membership.parquet", "excluded_encounters.parquet",
         "sensitivity_s1_membership.parquet", "cohort_summary.json", "cohort_config.yaml",
         "discharge_disposition_policy.csv", "cohort_decisions.yaml")

# The public release codes are specific to the UCI mapping. Do not substitute UB-04 status codes.
DISPOSITIONS = {
    "1": ("eligible", "回家", "明确结束本次住院"),
    "2": ("acute_transfer", "转往短期急性医院", "持续急性治疗"),
    "3": ("eligible", "转入专业护理机构（SNF）", "明确护理去向"),
    "4": ("eligible", "转入中级护理机构（ICF）", "明确护理去向"),
    "5": ("review", "其他住院照护机构，照护层级未说明", "急性和非急性目的地无法区分"),
    "6": ("eligible", "回家并接受家庭医疗服务", "明确结束本次住院"),
    "7": ("eligible", "违背医疗建议离院", "离院已发生，保留该临床场景"),
    "8": ("eligible", "回家并接受居家静脉治疗", "明确结束本次住院"),
    "9": ("review", "在同院转入住院", "无法确认索引急性治疗结束"),
    "10": ("acute_transfer", "转往其他医院接受新生儿后续照护", "医院间转院；另有年龄排除"),
    "11": ("death_related", "院内死亡", "死亡相关"),
    "12": ("review", "仍是患者或预计返院接受门诊服务", "组合释义无法区分是否已出院"),
    "13": ("hospice", "居家临终关怀", "临终关怀"),
    "14": ("hospice", "医疗机构临终关怀", "临终关怀"),
    "15": ("eligible", "同一机构内转入 Medicare 批准的多用途护理床", "明确为出院后专业护理层级"),
    "16": ("eligible", "转介其他机构接受门诊服务", "门诊转介符合出院后场景"),
    "17": ("eligible", "转介本机构接受门诊服务", "门诊转介符合出院后场景"),
    "18": ("unknown_disposition", "NULL 行政类别", "无法将 NULL 确认为普通 Unknown 或 Not Available"),
    "19": ("death_related", "居家死亡，带 Medicaid 临终关怀注记", "死亡相关，与临终规则重叠"),
    "20": ("death_related", "医疗机构内死亡，带 Medicaid 临终关怀注记", "死亡相关，与临终规则重叠"),
    "21": ("death_related", "死亡地点未知，带 Medicaid 临终关怀注记", "死亡相关，与临终规则重叠"),
    "22": ("eligible", "转入康复机构或医院康复单元", "明确康复去向"),
    "23": ("eligible", "转入长期照护医院", "明确长期照护去向"),
    "24": ("eligible", "转入 Medicaid 认证护理机构", "明确护理去向"),
    "25": ("unknown_disposition", "Not Mapped，无对应明确出院去向", "未映射语义不能当作普通 Unknown"),
    "26": ("unknown_disposition", "Unknown/Invalid 混合类别", "不能区分真正未知与无效"),
    "27": ("review", "转往联邦医疗机构", "目的机构的急性状态未说明"),
    "28": ("review", "精神科医院或医院精神科单元", "无法可靠确定是否为持续急性住院"),
    "29": ("acute_transfer", "转往关键通道医院（CAH）", "医院间转院"),
    "30": ("review", "其他未分类的医疗照护机构", "无法确认照护层级；本来源无观测记录"),
}
REVIEW_CODES = {code for code, row in DISPOSITIONS.items() if row[0] == "review"}


def load_config(path: Path = CONFIG) -> dict:
    config = yaml.safe_load(path.read_bytes())
    expected = {
        "minimum_age_band_lower_years": 20, "raw_target": TARGET, "binary_target": BINARY,
        "outcome_mapping": {"<30": 1, ">30": 0, "NO": 0}, "grouping_unit": "patient_nbr",
        "prediction_unit": "encounter_id", "prediction_time": "At discharge",
        "retain_all_eligible_encounters": True, "sensitivity_s1": "explicit_unknown_or_not_available_only",
        "disposition_as_predictor": "prohibited_including_derived_and_proxy_forms",
    }
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("Configuration differs from researcher-approved cohort decisions")
    if not re.fullmatch(r"cohort_v[1-9][0-9]*", config.get("version", "")):
        raise ValueError("Invalid cohort version")
    if set(config["decisions"]) != {f"D{i:02}" for i in range(1, 9)}:
        raise ValueError("All eight approved decisions are required")
    resolutions = config["review_resolution"]
    if set(resolutions) - REVIEW_CODES or set(resolutions.values()) - {"exclude", "include"}:
        raise ValueError("Invalid specific disposition resolution")
    if resolutions and not config["review_approval_source"]:
        raise ValueError("Specific disposition decisions require a documented researcher approval")
    return config


def disposition_policy(frame: pd.DataFrame, mapping: dict, config: dict) -> pd.DataFrame:
    codes = frame.discharge_disposition_id.value_counts()
    rows = []
    for code in dict.fromkeys([*mapping, *codes.index]):
        description = mapping.get(code, "Absent from official mapping")
        explicit_unknown = code in mapping and description.strip().casefold() in {"unknown", "not available"}
        if code not in mapping:
            status, meaning, why = "review", "官方映射缺失", "无法核实去向"
        elif explicit_unknown:
            status, meaning, why = "unknown_disposition", "明确未知或不可获得", "仅 S1 保留"
        else:
            status, meaning, why = DISPOSITIONS.get(code, ("review", "需核实", "未审议官方编码"))
        if status == "review" and code in mapping and code in config["review_resolution"]:
            resolution = config["review_resolution"][code]
            status = "eligible" if resolution == "include" else "review_excluded"
            decision = f"{config['review_approval_source']} ({resolution})"
        else:
            decision = "Requires Review" if status == "review" else config["approval_source"]
        rows.append({
            "code": code, "official_english_description": description,
            "chinese_clinical_interpretation": meaning, "observed_records": int(codes.get(code, 0)),
            "rule": status, "primary_eligible": status == "eligible",
            "exclusion_reason": "" if status == "eligible" else why,
            "s1_eligible": status == "eligible" or explicit_unknown,
            "mapping_evidence": f"Official IDS_mapping.csv, discharge_disposition_id/{code}"
            + (f" | {SWING_REFERENCE}" if code == "15" else ""),
            "researcher_decision": decision,
            "uncertainty_flag": (status in {"review", "review_excluded"}
                                 or (status == "unknown_disposition" and not explicit_unknown)),
            "s1_explicit_unknown": explicit_unknown,
        })
    return pd.DataFrame(rows)


def construct(frame: pd.DataFrame, mapping: dict, config: dict) -> dict:
    authorize(scope="official_cohort", operation="construct")
    if not frame.index.is_unique:
        raise ValueError("Distinct source row indices are required")
    policy = disposition_policy(frame, mapping, config)
    rules = frame.discharge_disposition_id.map(policy.set_index("code").rule)
    masks = pd.DataFrame({
        "invalid_key": ~frame.encounter_id.str.fullmatch(r"[1-9][0-9]*")
        | frame.encounter_id.duplicated(keep=False) | ~frame.patient_nbr.str.fullmatch(r"[1-9][0-9]*"),
        "age_ineligible": ~frame.age.isin(AGES[2:]),
        "death_related": rules.eq("death_related"),
        "hospice": rules.eq("hospice") | frame.discharge_disposition_id.isin(("19", "20", "21")),
        "acute_transfer": rules.eq("acute_transfer"),
        "unknown_disposition": rules.eq("unknown_disposition"),
        "disposition_review": rules.isin(("review", "review_excluded")),
        "invalid_outcome": ~frame[TARGET].isin(OUTCOMES),
    }, index=frame.index)
    first = pd.Series("", index=frame.index, dtype=str)
    remaining = pd.Series(True, index=frame.index)
    flow = []
    for key in STEPS:
        mask = masks[key]
        step = remaining & mask
        first.loc[step] = key
        over = mask & masks.sum(axis=1).gt(1)
        remaining &= ~mask
        flow.append({
            "step": key, "sequential_excluded_records": int(step.sum()),
            "nonexclusive_excluded_records": int(mask.sum()), "overlapping_records": int(over.sum()),
            "sequential_affected_patients": frame.loc[step, "patient_nbr"].nunique(),
            "remaining_records": int(remaining.sum()),
            "remaining_patients": frame.loc[remaining, "patient_nbr"].nunique(),
        })
    explicit_s1 = frame.discharge_disposition_id.isin(policy.loc[policy.s1_explicit_unknown, "code"])
    other_pass = ~masks.drop(columns="unknown_disposition").any(axis=1)
    s1 = remaining | (explicit_s1 & other_pass)
    review_only = rules.eq("review") & ~masks.drop(columns="disposition_review").any(axis=1)
    review_counts = {str(code): int(v) for code, v in
                     frame.loc[review_only, "discharge_disposition_id"].value_counts().items()}
    members = frame.loc[:, list(IDS)].join(masks).assign(
        primary_included=remaining, first_exclusion_reason=first,
        all_exclusion_reasons=["|".join(key for key, flag in zip(STEPS, row, strict=True) if flag)
                               for row in masks.itertuples(index=False, name=None)],
        s1_included=s1,
    )
    primary = frame.loc[remaining].copy()
    primary[BINARY] = primary[TARGET].map(config["outcome_mapping"]).astype("int8")
    sensitivity = frame.loc[s1].copy()
    if len(primary) + (~remaining).sum() != len(frame) or sum(
        row["sequential_excluded_records"] for row in flow
    ) != (~remaining).sum():
        raise ValueError("Cohort flow does not reconcile")
    return {
        "summary": {
            "source_records": len(frame), "source_patients": frame.patient_nbr.nunique(),
            "source_outcome": outcome_audit(frame[TARGET]), "records": len(primary),
            "patients": patient_audit(primary)[0], "outcome": outcome_audit(primary[TARGET]),
            "age_counts": {band: {"source": int(frame.age.eq(band).sum()),
                                  "excluded": int((frame.age.eq(band) & ~remaining).sum()),
                                  "retained": int((frame.age.eq(band) & remaining).sum())}
                           for band in sorted(frame.age.unique())},
            "unique_excluded_records": int((~remaining).sum()),
            "patients_with_excluded_records": frame.loc[~remaining, "patient_nbr"].nunique(),
            "patients_with_both": len(set(primary.patient_nbr) & set(frame.loc[~remaining, "patient_nbr"])),
            "review_codes_otherwise_eligible": review_counts,
            "s1_records": len(sensitivity), "s1_patients": sensitivity.patient_nbr.nunique(),
            "s1_additional_records": int((s1 & ~remaining).sum()),
            "s1_additional_patients": len(set(sensitivity.patient_nbr) - set(primary.patient_nbr)),
            "s1_outcome": outcome_audit(sensitivity[TARGET]),
        },
        "primary": primary, "members": members, "flow": pd.DataFrame(flow),
        "policy": policy, "sensitivity": sensitivity,
    }


def verify_cohort(path: Path, *, require_frozen: bool = False) -> dict:
    manifest = json.loads((path / "cohort_manifest.json").read_text(encoding="utf-8"))
    hashes = json.loads((path / "COHORT_SHA256.json").read_text(encoding="utf-8"))
    if Path(path.name).name != manifest["version"] or hashes != manifest["files"] or set(hashes) != set(FILES):
        raise ValueError("Cohort identity or file inventory mismatch")
    if any(sha256(path / name) != value for name, value in hashes.items()):
        raise ValueError("Cohort payload SHA-256 mismatch")
    frozen = manifest["status"] == "frozen"
    if require_frozen and not frozen:
        raise ValueError("Cohort has not been frozen")
    if frozen:
        lock = json.loads((path / "COHORT_LOCK.json").read_text(encoding="utf-8"))
        if lock != manifest | {"manifest_sha256": sha256(path / "cohort_manifest.json")}:
            raise ValueError("Cohort lock does not match the immutable manifest")
    elif (path / "COHORT_LOCK.json").exists():
        raise ValueError("Draft candidates cannot carry a formal lock")
    return manifest


def publish(result: dict, source: dict, config_path: Path, config: dict, *,
            freeze: bool, parent: Path) -> Path:
    operation = "freeze" if freeze else "construct"
    authorize(scope="official_cohort", operation=operation)
    summary = result["summary"]
    if freeze and summary["review_codes_otherwise_eligible"]:
        raise PermissionError("Formal freeze blocked by otherwise eligible records requiring disposition review")
    config_bytes = config_path.read_bytes()
    if yaml.safe_load(config_bytes) != config:
        raise ValueError("The cohort configuration changed during execution")
    version = config["version"]
    if not freeze:
        key = digest(config_bytes + bytes.fromhex(source["files"][ENCOUNTERS]["sha256"])
                     + git_commit().encode("ascii"))[:12]
        version += f"_candidate_{key}"
    path = parent / version
    if path.exists():
        existing = verify_cohort(path, require_frozen=freeze)
        if existing["raw_files"] != source["files"] or existing["config_sha256"] != digest(config_bytes):
            raise FileExistsError("A different cohort version already occupies this path")
        if (not pd.read_parquet(path / "primary_cohort.parquet").equals(
                result["primary"].reset_index(drop=True))
                or not pd.read_parquet(path / "cohort_membership.parquet").equals(
                    result["members"].reset_index(drop=True))
                or json.loads((path / "cohort_summary.json").read_text(encoding="utf-8")) != summary):
            raise FileExistsError("Rebuilt data differs from the existing cohort; use a new version")
        return path
    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".cohort-", dir=parent) as scratch:
        stage = Path(scratch) / "complete"
        stage.mkdir()
        result["primary"].to_parquet(stage / "primary_cohort.parquet", index=False)
        members = result["members"]
        members.to_parquet(stage / "cohort_membership.parquet", index=False)
        members.loc[~members.primary_included].to_parquet(stage / "excluded_encounters.parquet", index=False)
        members[[*IDS, "primary_included", "s1_included"]].to_parquet(
            stage / "sensitivity_s1_membership.parquet", index=False)
        write_json(stage / "cohort_summary.json", summary)
        (stage / "cohort_config.yaml").write_bytes(config_bytes)
        (stage / "cohort_decisions.yaml").write_bytes(config_bytes)
        result["policy"].to_csv(stage / "discharge_disposition_policy.csv", index=False, encoding="utf-8-sig")
        hashes = {name: sha256(stage / name) for name in FILES}
        manifest = {
            "version": version, "status": "frozen" if freeze else "candidate_requires_review",
            "created_utc": datetime.now(UTC).isoformat(), "raw_files": source["files"],
            "config_sha256": hashes["cohort_config.yaml"],
            "mapping_sha256": source["files"][MAPPING]["sha256"],
            "cohort_sha256": hashes["primary_cohort.parquet"],
            "records": summary["records"], "patients": summary["patients"]["unique_patients"],
            "decision_record_path": "outputs/phase02/01_COHORT_DECISION_RECORD.md",
            "software": {"python": platform.python_version(),
                         **{name: metadata.version(name) for name in ("pandas", "pyarrow", "pyyaml")}},
            "git_source_version": git_commit(), "files": hashes,
        }
        if freeze:
            manifest["lock_timestamp_utc"] = manifest["created_utc"]
        write_json(stage / "cohort_manifest.json", manifest)
        write_json(stage / "COHORT_SHA256.json", hashes)
        if freeze:
            write_json(stage / "COHORT_LOCK.json",
                       manifest | {"manifest_sha256": sha256(stage / "cohort_manifest.json")})
        # Windows scanning can briefly keep a freshly written Parquet directory open.
        for attempt in range(12):
            try:
                stage.rename(path)
                break
            except PermissionError:
                if path.exists() or attempt == 11:
                    raise
                sleep(0.25)
    for file in path.iterdir():
        file.chmod(stat.S_IREAD)
    verify_cohort(path, require_frozen=freeze)
    return path


def build(*, freeze: bool = False) -> tuple[Path, dict]:
    if (COHORT_PARENT / "split_v1" / "SPLIT_LOCK.json").is_file():
        raise PermissionError("Verify the existing cohort without rebuilding Phase 2 after Test sealing")
    source = verify()
    config = load_config()
    frame = read_encounters(RAW / ENCOUNTERS)
    mapping = read_mapping(RAW / MAPPING)["discharge_disposition_id"]
    result = construct(frame, mapping, config)
    if verify() != source:
        raise ValueError("UCI source changed during cohort construction")
    path = publish(result, source, CONFIG, config, freeze=freeze,
                   parent=COHORT_PARENT if freeze else CANDIDATE_PARENT)
    return path, result
