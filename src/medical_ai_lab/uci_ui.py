"""Read-only Phase 1 views composed into the existing Streamlit pages."""
import json
from html import escape

import pandas as pd
import plotly.express as px
import streamlit as st

from .uci_audit import PHASE01, PREVIEW_FIELDS
from .uci_schema import IDS, NUMBERS, TARGET
from .partition import SPLIT
from .uci_source import DATASET, PAGE, RAW, verify

CARDS_CSS = """
<style>
.audit-card-region {container: audit-cards / inline-size; width: 100%;}
.audit-card-grid {display: grid; grid-template-columns: repeat(4,minmax(0,1fr)); gap: .75rem;}
.audit-card { min-width: 0; padding: .85rem 1rem; border: 1px solid rgba(125,140,152,.3);
  border-radius: 9px; background: rgba(42,144,149,.035); }
.audit-card-label {font-size: .8rem; line-height: 1.35; overflow-wrap: break-word;}
.audit-card-value {font-size: clamp(.95rem,1.6vw,1.35rem); font-weight: 650; line-height: 1.4;
  margin-top: .25rem; white-space: normal; word-break: normal; overflow-wrap: normal;}
@container audit-cards (max-width: 760px) {
  .audit-card-grid {grid-template-columns: repeat(2,minmax(0,1fr));}
}
@container audit-cards (max-width: 335px) {
  .audit-card-grid {grid-template-columns: minmax(0,1fr);}
}
</style>
"""


def summary():
    path = PHASE01 / "AUDIT_SUMMARY.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


@st.cache_data(show_spinner=False)
def read_table(path: str, modified: int):
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def table(name):
    if name == "tables/preview" and (SPLIT / "SPLIT_LOCK.json").is_file():
        raise PermissionError("Historical source rows are hidden after Test sealing")
    path = PHASE01 / f"{name}.csv"
    return read_table(str(path), path.stat().st_mtime_ns)


def cards(values):
    blocks = "".join(
        f'<div class="audit-card"><div class="audit-card-label">{escape(label)}</div>'
        f'<div class="audit-card-value">{escape(str(value))}</div></div>'
        for label, value in values
    )
    st.markdown(f'{CARDS_CSS}<div class="audit-card-region"><div class="audit-card-grid">'
                f'{blocks}</div></div>', unsafe_allow_html=True)


def status(t, audit, python, runs):
    values = [(t("environment"), f"Python {python}"),
              (t("data_state"), t("downloaded") if audit else t("no_official")),
              (t("run_state"), runs), (t("formal"), t("locked"))]
    if audit:
        values.extend([(t("records"), f"{audit['records']:,}"),
                       (t("patients"), f"{audit['patients']['unique_patients']:,}"),
                       (t("raw_fields"), audit["fields"]),
                       (t("integrity"), t("verified") if audit["raw_sha256_verified"] else t("planned"))])
    cards(values)
    if audit:
        st.caption(f"{t('audit_phase')} · {t('audit_complete')} · [{DATASET}]({PAGE})")


def field_chart(t, fields, key):
    field = st.selectbox(t("field"), fields, key=key)
    freq = table("tables/field_frequencies")
    values = freq[freq.field.eq(field)].copy()
    values["count"] = pd.to_numeric(values["count"])
    if field in NUMBERS:
        values["value"] = pd.to_numeric(values["value"], errors="coerce")
        chart = px.bar(values.dropna(subset=["value"]).sort_values("value"), x="value", y="count")
    else:
        chart = px.bar(values.head(24), x="value", y="count")
    chart.update_layout(xaxis_title=field, yaxis_title=t("count"), height=340)
    st.plotly_chart(chart, key=f"{key}_chart")
    st.dataframe(values, hide_index=True, width="stretch")


def explorer(t, audit):
    st.caption(f"{t('full_audit')} · [{DATASET}]({PAGE})")
    tabs = st.tabs([t("schema"), t("frequency"), t("missing"), t("patients"), t("outcome"),
                    t("source_preview")])
    with tabs[0]:
        dictionary(t)
    with tabs[1]:
        field_chart(t, [name for name in audit["headers"] if name not in (*IDS, TARGET)],
                    "uci_explorer_field")
    with tabs[2]:
        st.dataframe(table("tables/missingness"), hide_index=True)
        st.caption(t("lab_none"))
    with tabs[3]:
        p = audit["patients"]
        cards([(t("patients"), f"{p['unique_patients']:,}"),
               (t("repeat_patients"), f"{p['repeat_patients']:,} ({p['repeat_patient_fraction']:.1%})"),
               (t("max_encounters"), p["max_encounters"]), (t("records"), f"{audit['records']:,}")])
        st.dataframe(table("tables/patient_frequency"), hide_index=True)
    with tabs[4]:
        st.dataframe(table("tables/outcome_distribution"), hide_index=True)
    with tabs[5]:
        st.caption(t("preview_scope"))
        if (SPLIT / "SPLIT_LOCK.json").is_file():
            st.info(t("sealed_preview"))
        else:
            st.dataframe(table("tables/preview").loc[:, list(PREVIEW_FIELDS)], hide_index=True)


def dictionary(t):
    data = table("DATA_DICTIONARY")
    query = st.text_input(t("field_search"), key="uci_field_search").strip()
    if query:
        data = data[data[["field", "definition_en", "definition_cn", "group"]]
                    .apply(lambda col: col.str.contains(query, case=False, regex=False)).any(axis=1)]
    st.dataframe(data, hide_index=True, width="stretch")


def cohort(t):
    st.caption(t("full_audit"))
    st.dataframe(table("tables/cohort_rule_impacts"), hide_index=True)
    st.subheader(t("discharge_mapping"))
    codes = table("tables/official_mapping")
    st.dataframe(codes[codes.field.eq("discharge_disposition_id")], hide_index=True)
    draft = PHASE01 / "11_COHORT_CRITERIA_DRAFT.md"
    if draft.is_file():
        with st.expander(t("cohort_draft")):
            st.markdown(draft.read_text(encoding="utf-8"))


def statistics(t, audit):
    st.caption(t("full_audit"))
    tabs = st.tabs([t("distribution"), t("quality")])
    with tabs[0]:
        st.dataframe(table("tables/numeric_summary"), hide_index=True)
        field_chart(t, [name for name in audit["headers"] if name not in (*IDS, TARGET)],
                    "uci_statistics_field")
    with tabs[1]:
        st.dataframe(table("tables/quality_issues"), hide_index=True)
        figures(t, only=("06", "13"))


def preprocessing(t):
    st.caption(t("full_audit"))
    tabs = st.tabs([t("schema"), t("feature_matrix")])
    with tabs[0]:
        dictionary(t)
    with tabs[1]:
        st.dataframe(table("FEATURE_ELIGIBILITY_MATRIX"), hide_index=True)


def figures(t, only=()):
    paths = sorted((PHASE01 / "figures").glob("*.png"))
    if only:
        paths = [path for path in paths if path.name[:2] in only]
    if paths:
        path = st.selectbox(t("figures"), paths, format_func=lambda p: p.stem.replace("_", " "),
                            key=f"audit_figures_{''.join(only)}")
        st.image(str(path))


def settings(t, audit):
    st.subheader(t("audit_phase"))
    st.caption(f"[{DATASET}]({PAGE}) · {audit['source']['license']}")
    st.code(str(RAW))
    st.write(f"{t('last_audit')} · {audit['audited_at_utc']}")
    st.dataframe([{"file": name, **file} for name, file in audit["source"]["files"].items()],
                 hide_index=True)
    try:
        manifest = verify()
        if manifest["files"] != audit["source"]["files"]:
            raise ValueError("Audit results refer to a different raw manifest")
    except (OSError, KeyError, ValueError) as error:
        st.error(f"SHA-256 · {error}")
    else:
        st.success(f"SHA-256 · {t('verified')}")
