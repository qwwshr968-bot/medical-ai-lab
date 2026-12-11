"""Read-only Phase 2 cohort pages; no write or fitting controls."""
import json

import pandas as pd
import plotly.express as px
import streamlit as st

from .cohort import PHASE02
from .partition import SPLIT
from .uci_ui import cards, read_table


def summary():
    path = PHASE02 / "COHORT_SUMMARY.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def table(name):
    if name.startswith("tables/preview_") and (SPLIT / "SPLIT_LOCK.json").is_file():
        raise PermissionError("Historical cohort rows are hidden after Test sealing")
    path = PHASE02 / f"{name}.csv"
    return read_table(str(path), path.stat().st_mtime_ns)


def label(t, item):
    return t("cohort_frozen") if item["manifest"]["status"] == "frozen" else t("cohort_candidate")


def overview(t, item):
    st.subheader(label(t, item))
    cards([(t("cohort_version"), item["manifest"]["version"]),
           (t("records"), f"{item['records']:,}"),
           (t("patients"), f"{item['patients']['unique_patients']:,}"),
           (t("event"), f"{item['outcome']['positive_fraction_full_source']:.2%}")])


def figures(t, *, key, allowed=None):
    choices = sorted((PHASE02 / "figures").glob("*.png"))
    if allowed:
        choices = [path for path in choices if path.name[:2] in allowed]
    if choices:
        selected = st.selectbox(t("figures"), choices,
                                format_func=lambda path: path.stem.replace("_", " "), key=key)
        st.image(str(selected))


def builder(t, item):
    st.info(f"{label(t, item)} · {item['manifest']['version']}")
    overview(t, item)
    decisions, mapping, flows, identity = st.tabs([
        t("cohort_decisions"), t("discharge_mapping"), t("cohort_flow"), t("cohort_version")])
    with decisions:
        st.markdown((PHASE02 / "01_COHORT_DECISION_RECORD.md").read_text(encoding="utf-8"))
    with mapping:
        st.dataframe(table("DISCHARGE_DISPOSITION_POLICY"), hide_index=True)
    with flows:
        st.caption(t("cohort_flow_help"))
        st.dataframe(table("COHORT_FLOW_COUNTS"), hide_index=True)
        st.dataframe(table("tables/age_flow"), hide_index=True)
        figures(t, key="p2_flow_chart", allowed={"01"})
    with identity:
        st.code(item["relative_cohort_path"])
        registration(t, item)
    st.button(t("apply"), disabled=True)


def explorer(t, item, *, s1=False):
    prefix = "s1" if s1 else "primary"
    patients = item["s1_patients"] if s1 else item["patients"]["unique_patients"]
    n = item["s1_records"] if s1 else item["records"]
    outcome = item["s1_outcome"] if s1 else item["outcome"]
    cards([(t("records"), f"{n:,}"), (t("patients"), f"{patients:,}"),
           (t("event"), f"{outcome['positive_fraction_full_source']:.2%}"),
           (t("cohort_version"), "S1" if s1 else item["manifest"]["version"])])
    if s1:
        st.caption(t("s1_distinct") if item["s1_additional_records"] else t("s1_identical"))
    aggregate, preview = st.tabs([t("outcome"), t("source_preview")])
    with aggregate:
        st.dataframe(pd.DataFrame({"label": list(outcome["counts"]),
                                   "records": list(outcome["counts"].values())}), hide_index=True)
    with preview:
        st.caption(t("cohort_preview_scope"))
        if (SPLIT / "SPLIT_LOCK.json").is_file():
            st.info(t("sealed_preview"))
        else:
            st.dataframe(table(f"tables/preview_{prefix}"), hide_index=True)


def statistics(t):
    main, missing, patients, laboratory = st.tabs([
        t("table1_overall"), t("missing"), t("patients"), t("labs")])
    with main:
        st.subheader(t("table1_overall"))
        st.dataframe(table("TABLE_1_OVERALL"), hide_index=True)
        frequencies = table("tables/frequency")
        field = st.selectbox(t("field"), frequencies.field.unique(), key="phase02_distribution")
        selected = frequencies[frequencies.field.eq(field)].copy()
        selected["records"] = pd.to_numeric(selected.records)
        st.plotly_chart(px.bar(selected.sort_values("records", ascending=False).head(30),
                              x="value", y="records"), key="phase02_frequency")
        st.dataframe(selected, hide_index=True)
    with missing:
        st.dataframe(table("tables/missingness_comparison"), hide_index=True)
    with patients:
        st.dataframe(table("tables/patient_encounter_frequency"), hide_index=True)
    with laboratory:
        st.dataframe(table("tables/lab_states"), hide_index=True)


def registration(t, item):
    manifest = item["manifest"]
    st.caption(f"{label(t, item)} · {manifest['version']} · {manifest['created_utc']}")
    st.json({name: manifest[name] for name in ("status", "records", "patients", "cohort_sha256",
                                               "config_sha256", "git_source_version")})


def report_assets(t):
    choices = ("COHORT_FLOW_COUNTS", "TABLE_1_OVERALL", "FEATURE_ELIGIBILITY_MATRIX",
               "DISCHARGE_DISPOSITION_POLICY", "ICD_MAPPING_PROPOSAL", "ICD_UNRESOLVED_SUMMARY")
    name = st.selectbox(t("cohort_tables"), choices)
    st.dataframe(table(name), hide_index=True)
    figures(t, key="p2_report_figure")
