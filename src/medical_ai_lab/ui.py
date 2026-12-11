"""Streamlit navigation, display and authorization controls."""
from __future__ import annotations

import json
import os
from functools import partial

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from . import cohort_ui, phase03_ui, phase04_ui, phase05_ui, phase06_ui, phase07b_ui, phase07c_ui, phase08_ui, uci_ui
from .core import (
    DATA, LABEL, LOGS, OUTPUTS, PHASE, ROOT, RUNS, SYNTHETIC, SmokeConfig, canonical,
    default_config, digest, git_commit, initialize_paths, yaml_config,
)
from .data import BOUNDS, CATEGORICAL, ENCOUNTER, FEATURES, GROUP, MARKER, NUMERIC, TARGET, generate
from .experiments import launch, list_runs
from .i18n import LOCALES, ROADMAP, translate
from .models import make_model
from .system import diagnostics, packages

PAGES = ("overview", "data", "cohort", "stats", "pre", "train", "eval", "xai",
         "fair", "risk", "experiments", "reports", "settings")
MODEL_LABELS = {"dummy": "Dummy Classifier", "logistic": "Logistic Regression",
                "forest": "Random Forest", "xgboost": "XGBoost"}
STATUS = {"passed": "done", "failed": "failed", "running": "running", "queued": "queued"}
CSS = """
<style>
[data-testid="stSidebar"] {border-right: 1px solid rgba(125,140,152,.23);}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap: .55rem;}
[data-testid="stMainBlockContainer"] {padding-top: 2.5rem;}
.lab-hero {border: 1px solid rgba(58,142,147,.4); border-radius: 12px;
    padding: 1.25rem 1.5rem; background: rgba(42,144,149,.09); margin: .15rem 0 .5rem;}
.lab-hero p {margin: 0 0 .4rem; font-size: .83rem; font-weight: 650;}
.lab-hero h2 {font-size: 1.55rem; line-height: 1.35; padding: 0;}
[data-testid="stMetric"] {padding: .85rem 1rem; border: 1px solid rgba(125,140,152,.22);
    border-radius: 9px;}
[data-testid="stMetricValue"] {font-size: 1.35rem;}
[data-testid="stMetricValue"] > div {white-space: normal; overflow: visible;}
[data-testid="stAppDeployButton"] {display: none;}
</style>
"""


@st.cache_data(show_spinner=False)
def synthetic_data(payload: str) -> pd.DataFrame:
    return generate(SmokeConfig.model_validate(json.loads(payload)))


@st.cache_data(ttl=20, show_spinner=False)
def system_info() -> dict:
    return diagnostics()


def config_view(config, t):
    data = config.model_dump(mode="json")
    defaults = default_config().model_dump(mode="json")
    st.subheader(t("effective"))
    st.code(canonical(data).decode(), language="json", wrap_lines=True)
    st.caption(f"SHA-256 · {digest(canonical(data))}")
    differences = {key: {"default": defaults[key], "effective": value}
                   for key, value in data.items() if defaults[key] != value}
    with st.expander(t("differences")):
        st.json(differences)


def current_config():
    defaults = default_config()
    saved = st.session_state.get("synthetic_config")
    return SmokeConfig.model_validate(saved) if saved else defaults


def banner(t):
    st.warning(LABEL)
    st.caption(t("synthetic"))


def overview(t, locale):
    st.markdown(f'<div class="lab-hero"><p>{t("study")}</p><h2>{t("title")}</h2></div>',
                unsafe_allow_html=True)
    st.caption(t("phase_scope"))
    env = system_info()
    rows = list_runs()
    audit = uci_ui.summary()
    if phase08_ui.active():
        phase08_ui.overview()
    if phase07b_ui.active():
        phase07b_ui.overview(t)
    if phase06_ui.active():
        phase06_ui.overview(t)
    if phase05_ui.active():
        phase05_ui.overview(t)
    else:
        phase04_ui.overview(t)
    uci_ui.status(t, audit, env["python"], len(rows))
    active_cohort = cohort_ui.summary()
    if active_cohort:
        cohort_ui.overview(t, active_cohort)
    phase03_ui.partition_status(t)
    st.caption(f"{t('git')} · `{git_commit()}`")
    st.subheader(t("route"))
    lang = tuple(LOCALES).index(locale)
    st.table(pd.DataFrame({
        t("stage"): range(11), t("route"): [row[lang] for row in ROADMAP],
        t("state"): [t("phase"), t("audit_complete") if audit else t("planned"),
                     cohort_ui.label(t, active_cohort) if active_cohort else t("planned"),
                     t("p3_sealed") if phase03_ui.active() else t("planned")]
        + [t("p4_phase") if phase04_ui.active() else t("planned"),
           t("p5_phase") if phase05_ui.active() else t("planned"),
           t("p6_phase") if phase06_ui.active() else t("planned"),
           t("p7c_phase") if phase07c_ui.active() else t("planned"),
           t("p8_phase") if phase08_ui.active() else t("planned")] + [t("planned")] * 2,
    }).set_index(t("stage")), border="horizontal")


def explorer(t, frame):
    audit = uci_ui.summary()
    if audit:
        active_cohort = cohort_ui.summary()
        if active_cohort:
            official, primary, sensitivity, synthetic = st.tabs([
                t("official_data"), cohort_ui.label(t, active_cohort), t("cohort_s1"), t("synthetic")])
            with primary:
                cohort_ui.explorer(t, active_cohort)
            with sensitivity:
                cohort_ui.explorer(t, active_cohort, s1=True)
        else:
            official, synthetic = st.tabs([t("official_data"), t("synthetic")])
        with official:
            uci_ui.explorer(t, audit)
        with synthetic:
            synthetic_explorer(t, frame)
    else:
        synthetic_explorer(t, frame)


def synthetic_explorer(t, frame):
    banner(t)
    cols = st.columns(3)
    cols[0].metric(t("records"), len(frame))
    cols[1].metric(t("patients"), frame[GROUP].nunique())
    cols[2].metric(t("event"), f"{frame[TARGET].mean():.1%}")
    st.subheader(t("files"))
    files = sorted(SYNTHETIC.glob("synthetic_*"))
    if files:
        st.dataframe([{"File": file.name, "Bytes": file.stat().st_size} for file in files],
                     hide_index=True)
    st.subheader(t("schema"))
    tabs = st.tabs([t("data"), t("schema"), t("distribution")])
    with tabs[0]:
        st.dataframe(frame.drop(columns=[MARKER]), hide_index=True, width="stretch")
    with tabs[1]:
        st.dataframe(pd.DataFrame({t("type"): frame.dtypes.astype(str),
                                   t("missing"): frame.isna().mean()}))
    with tabs[2]:
        field = st.selectbox(t("field"), [*FEATURES, TARGET])
        distribution(t, frame, field)


def distribution(t, frame, field):
    if field in NUMERIC:
        chart = px.histogram(frame, x=field)
    else:
        counts = frame[field].value_counts(dropna=False).rename(t("count")).reset_index()
        counts[field] = counts[field].astype("string").fillna(t("missing"))
        chart = px.bar(counts, x=field, y=t("count"))
    st.plotly_chart(chart)


def cohort(t):
    active_cohort = cohort_ui.summary()
    if active_cohort:
        cohort_ui.builder(t, active_cohort)
        phase03_ui.partition_status(t)
        return
    st.info(t("cohort_lock"))
    st.markdown(t("eligibility"))
    st.text_area(t("eligibility"), disabled=True, key="cohort_rules")
    st.caption(t("cohort_counts"))
    if uci_ui.summary():
        uci_ui.cohort(t)
    else:
        st.dataframe(pd.DataFrame(columns=[t("stage"), t("records"), t("patients"), t("count")]))
    st.button(t("apply"), disabled=True)


def statistics(t, frame):
    if phase07c_ui.active():
        phase07c_ui.statistics()
    if phase03_ui.active():
        phase03_ui.statistics(t)
    audit = uci_ui.summary()
    if audit:
        active_cohort = cohort_ui.summary()
        if active_cohort:
            primary, official, synthetic = st.tabs([
                cohort_ui.label(t, active_cohort), t("official_data"), t("synthetic")])
            with primary:
                cohort_ui.statistics(t)
        else:
            official, synthetic = st.tabs([t("official_data"), t("synthetic")])
        with official:
            uci_ui.statistics(t, audit)
        with synthetic:
            synthetic_statistics(t, frame)
    else:
        synthetic_statistics(t, frame)


def synthetic_statistics(t, frame):
    banner(t)
    continuous, categorical = st.tabs([t("table1"), t("frequency")])
    with continuous:
        st.dataframe(frame.groupby(TARGET)[list(NUMERIC)].agg(["count", "mean", "std", "median"])
                     .T.round(2))
        distribution(t, frame, st.selectbox(t("field"), NUMERIC, key="stats_num"))
    with categorical:
        distribution(t, frame, st.selectbox(t("field"), CATEGORICAL, key="stats_cat"))
    st.info(f"{t('planned_stats')} · {t('pending_protocol')}")


def preprocessing(t):
    if phase03_ui.active():
        phase03_ui.preprocessing(t)
    if uci_ui.summary():
        if cohort_ui.summary():
            primary, official, synthetic = st.tabs([t("cohort_phase"), t("official_data"), t("synthetic")])
            with primary:
                st.caption(t("pending_protocol"))
                st.dataframe(cohort_ui.table("FEATURE_ELIGIBILITY_MATRIX"), hide_index=True)
        else:
            official, synthetic = st.tabs([t("official_data"), t("synthetic")])
        with official:
            uci_ui.preprocessing(t)
        with synthetic:
            synthetic_preprocessing(t)
    else:
        synthetic_preprocessing(t)


def synthetic_preprocessing(t):
    banner(t)
    config_view(current_config(), t)
    st.markdown(t("fit_rule"))
    st.caption(f"{t('exclusions')} · {', '.join((GROUP, ENCOUNTER, TARGET, MARKER))}")
    st.dataframe({t("field"): FEATURES, t("type"): ["float"] * 4 + ["category"] * 2})
    st.button(t("test_lock"), disabled=True)


def training(t):
    if phase05_ui.active():
        phase05_ui.training(t)
    elif phase04_ui.active():
        phase04_ui.training(t)
    banner(t)
    defaults = current_config()
    model_names = st.multiselect(t("models"), MODEL_LABELS, default=defaults.models,
                                 format_func=MODEL_LABELS.get, key="models")
    device = st.radio(t("device"), ["cpu", "cuda"], index=("cpu", "cuda").index(defaults.device),
                      horizontal=True, key="device")
    max_threads = min(8, max(1, (os.cpu_count() or 2) // 2))
    threads = st.number_input(t("threads"), 1, max_threads, defaults.cpu_threads,
                              key="threads")
    config = None
    if model_names:
        try:
            config = SmokeConfig.model_validate(default_config().model_dump() | {
                "models": model_names, "device": device, "cpu_threads": threads,
            })
        except ValueError as error:
            st.error(str(error))
    else:
        st.warning(t("no_selection"))
    if config:
        st.session_state["synthetic_config"] = config.model_dump(mode="json")
        config_view(config, t)
        with st.expander(t("parameters")):
            st.json({MODEL_LABELS[name]: make_model(name, config).named_steps["estimator"].get_params()
                     for name in config.models})
        # The confirmation is tied to the exact configuration digest.
        approved = st.checkbox(t("consent"), key=f"approve_{digest(canonical(config.model_dump(mode='json')))}")
        if st.button(t("start"), disabled=not approved, type="primary") and approved:
            try:
                st.session_state["active_run"] = launch(config)
                st.toast(t("queued"))
            except (OSError, RuntimeError) as error:
                st.error(str(error))
    col1, col2 = st.columns(2)
    if phase06_ui.active():
        col1.button(t("p6_optimization_lock"), disabled=True)
    elif phase05_ui.active():
        col1.button(t("p5_calibrator_lock"), disabled=True)
    else:
        col1.button(t("p4_reserved") if phase04_ui.active() else t("train_lock"), disabled=True)
    col2.button(t("test_lock"), disabled=True)
    active = st.session_state.get("active_run")
    if active:
        st.button(t("refresh"))
        item = next((row for row in list_runs() if row["id"] == active), None)
        if item:
            st.write(f"{t('run')} · `{active}` · {t(STATUS[item['status']])}")
            if item["error"]:
                st.error(item["error"])
            log = RUNS / active / "worker.log"
            if log.exists():
                with st.expander(t("workerlog")):
                    st.code(log.read_text(encoding="utf-8", errors="replace")[-8000:])


def select_result(t, key, require_shap=False):
    available = {}
    for row in list_runs():
        path = RUNS / row["id"] / "result.json"
        if row["status"] == "passed" and path.is_file():
            result = json.loads(path.read_text(encoding="utf-8"))
            if not require_shap or "shap" in result["models"].get("forest", {}):
                available[row["id"]] = result
    if not available:
        return None, None
    selected = st.selectbox(t("run"), list(available), key=key)
    return available[selected], RUNS / selected


def xy(x, y, x_label, y_label):
    return go.Figure(go.Scatter(x=x, y=y, mode="lines+markers")).update_layout(
        xaxis_title=x_label, yaxis_title=y_label, height=340)


def evaluation(t):
    if phase06_ui.active():
        phase06_ui.evaluation(t)
    if phase05_ui.active():
        phase05_ui.evaluation(t)
    elif phase04_ui.active():
        phase04_ui.evaluation(t)
    else:
        st.info(f"{t('formal')} · {t('awaiting')}")
    banner(t)
    run, _ = select_result(t, "eval_run")
    if run is None:
        return
    models = run["models"]
    st.subheader(t("compare"))
    st.dataframe(pd.DataFrame({MODEL_LABELS[name]: item["metrics"]
                                for name, item in models.items()}).T)
    name = st.selectbox(t("model"), list(models), format_func=MODEL_LABELS.get)
    detail = models[name]
    summary = detail["metrics"]
    names = ("roc", "pr", "confusion", "calibration", "dca", "bootstrap")
    tabs = st.tabs([t(name) for name in names])
    for key, tab, x, y in (
        ("roc", tabs[0], "fpr", "tpr"), ("pr", tabs[1], "recall", "precision"),
        ("calibration", tabs[3], "predicted", "observed"),
    ):
        with tab:
            if key in detail["curves"]:
                curve = detail["curves"][key]
                st.plotly_chart(xy(curve[x], curve[y], x, y), key=key)
            else:
                st.info(t("awaiting"))
    with tabs[2]:
        st.table(pd.DataFrame([[summary["tn"], summary["fp"]], [summary["fn"], summary["tp"]]],
                              index=["Actual 0", "Actual 1"], columns=["Predicted 0", "Predicted 1"]))
    with tabs[4]:
        st.plotly_chart(px.line(pd.DataFrame(detail["dca"]), x="threshold",
                                y=["model", "treat_all", "treat_none"], markers=True))
    with tabs[5]:
        st.json(detail["bootstrap_auc"])


def explanations(t):
    if phase07c_ui.active():
        phase07c_ui.explanations()
        return
    if phase05_ui.active():
        phase05_ui.explanations(t)
        phase04_ui.explanations(t)
    elif phase04_ui.active():
        phase04_ui.explanations(t)
    else:
        st.info(f"{t('formal')} · {t('awaiting')}")
    banner(t)
    run, directory = select_result(t, "shap_run", require_shap=True)
    if run:
        report = run["models"]["forest"]["shap"]
        st.caption(f"SHAP · {t('probability')} · Δ ≤ {report['maximum_additivity_error']:.2g}")
        tabs = st.tabs([t("global"), "SHAP Beeswarm", t("individual")])
        for tab, plot in zip(tabs, ("bar", "beeswarm", "waterfall"), strict=True):
            with tab:
                st.image(str(directory / f"synthetic_shap_{plot}.png"))
        st.json({"base_probability": report["example_base"],
                 "predicted_probability": report["example_prediction"]})
    st.caption(f"{t('permutation')} · {t('planned')}")


def fairness(t, frame):
    if phase08_ui.active():
        phase08_ui.fairness()
        return
    banner(t)
    field = st.selectbox(t("subgroup"), CATEGORICAL)
    summary = frame.groupby(field, dropna=False)[TARGET].agg(["size", "mean"])
    st.dataframe(summary.rename(columns={"size": t("records"), "mean": t("event")}))
    st.info(t("fair_pending"))


def risk(t):
    if phase04_ui.active():
        st.info(t("p4_clinical_lock"))
    st.subheader(t("prototype"))
    st.info(t("risk_wait"))
    for field in NUMERIC:
        low, high = BOUNDS[field]
        st.number_input(field, float(low), float(high), float(low))
    st.caption(t("model_version"))
    st.button(t("predict"), disabled=True)
    st.info(t("awaiting"))


def registry(t):
    if phase08_ui.active():
        phase08_ui.experiment()
    if phase07c_ui.active():
        phase07c_ui.experiment()
    if phase05_ui.active():
        phase05_ui.registry(t)
    elif phase04_ui.active():
        phase04_ui.registry(t)
    if phase03_ui.active():
        phase03_ui.engine(t)
    active_cohort = cohort_ui.summary()
    if active_cohort:
        st.subheader(t("cohort_version"))
        cohort_ui.registration(t, active_cohort)
    banner(t)
    rows = list_runs()
    if not rows:
        st.info(t("awaiting"))
        return
    st.dataframe([{t("run"): row["id"], t("state"): t(STATUS[row["status"]]),
                   "started_at": row["started_at"], "ended_at": row["ended_at"],
                   "git_commit": row["git_commit"], "sha256": row["config_sha256"],
                   "error": row["error"]} for row in rows], hide_index=True)
    selected = st.selectbox(t("run"), [row["id"] for row in rows], key="registry_run")
    row = next(row for row in rows if row["id"] == selected)
    directory = RUNS / selected
    st.caption(f"phase00-synthetic-smoke · {directory.relative_to(ROOT).as_posix()}")
    with st.expander(t("registry_config")):
        st.json(json.loads(row["config"]))
    for filename in ("hashes.json", "result.json"):
        path = directory / filename
        if path.is_file():
            with st.expander(filename):
                st.json(json.loads(path.read_text(encoding="utf-8")))
    path = directory / "worker.log"
    if path.is_file():
        with st.expander(t("workerlog")):
            st.code(path.read_text(encoding="utf-8", errors="replace")[-8000:])


def reports(t):
    files = [OUTPUTS / "PHASE08_REPORT.md", *sorted(phase08_ui.OUT.glob("[01][0-9]_*.md")),
             OUTPUTS / "PHASE07C_REPORT.md", *sorted(phase07c_ui.OUT.glob("[01][0-9]_*.md")),
             OUTPUTS / "PHASE07B_REPORT.md", *sorted(phase07b_ui.OUT.glob("[01][0-9]_*.md")),
             OUTPUTS / "PHASE06_REPORT.md", *sorted(phase06_ui.OUT.glob("0[1-6]_*.md")),
             OUTPUTS / "PHASE05_REPORT.md", *sorted(phase05_ui.OUT.glob("[01][0-9]_*.md")),
             OUTPUTS / "PHASE04_REPORT.md", *sorted(phase04_ui.OUTPUT.glob("[01][0-9]_*.md")),
             OUTPUTS / "PHASE03_REPORT.md", *sorted(phase03_ui.PHASE03.glob("[01][0-9]_*.md")),
             phase03_ui.PHASE03 / "INDEPENDENT_AUDIT_HANDOFF.md", OUTPUTS / "PHASE02_REPORT.md", *sorted(cohort_ui.PHASE02.glob("[01][0-9]_*.md")),
             cohort_ui.PHASE02 / "TABLE_1_OVERALL.md",
             OUTPUTS / "PHASE01_REPORT.md", *sorted(uci_ui.PHASE01.glob("[01][0-9]_*.md")),
             OUTPUTS / "PHASE00_REPORT.md", *(PHASE / filename for filename in (
        "ENVIRONMENT_REPORT.md", "SMOKE_TEST_REPORT.md", "TEST_REPORT.md"))]
    files = [file for file in files if file.is_file()]
    if files:
        choice = st.selectbox(t("report_select"), files, format_func=lambda path: path.name)
        st.markdown(choice.read_text(encoding="utf-8"))
    else:
        st.info(t("awaiting"))
    if phase08_ui.active():
        phase08_ui.reports()
    if phase07c_ui.active():
        phase07c_ui.reports()
    if phase07b_ui.active():
        phase07b_ui.reports(t)
    if phase06_ui.active():
        phase06_ui.reports(t)
    if phase05_ui.active():
        phase05_ui.reports(t)
    if phase04_ui.active():
        phase04_ui.reports(t)
    if cohort_ui.summary():
        cohort_ui.report_assets(t)
    if uci_ui.summary():
        uci_ui.figures(t)
    banner(t)
    st.subheader(t("downloads"))
    run, directory = select_result(t, "report_run")
    if run:
        prefix = f"synthetic_{run['run_id'][:8]}"
        csv = pd.DataFrame([{"scope": LABEL, "model": model, **item["metrics"]}
                            for model, item in run["models"].items()]).to_csv(index=False)
        cols = st.columns(2)
        cols[0].download_button("CSV", csv, f"{prefix}.csv", mime="text/csv")
        cols[1].download_button("JSON", json.dumps(run, ensure_ascii=False, indent=2),
                                f"{prefix}.json", mime="application/json")
        plot = directory / "synthetic_shap_bar.png"
        if plot.exists():
            st.image(str(plot))
    st.caption(f"{t('portfolio')} · {t('planned')}")


def settings(t, locale):
    if phase03_ui.active():
        phase03_ui.engine(t, diagnostics=True)
    audit = uci_ui.summary()
    if audit:
        uci_ui.settings(t, audit)
    env = system_info()
    st.subheader(t("health"))
    st.json({key: val for key, val in env.items() if key != "gpu"})
    st.code(env["gpu"] or t("gpu_unavailable"))
    st.subheader(t("paths"))
    st.code(f"{DATA}\n{OUTPUTS}\n{LOGS}")
    st.caption(f"{t('language')} · {LOCALES[locale]} · {t('theme')}")
    st.json(yaml_config("environment"))
    with st.expander(t("versions")):
        st.dataframe(packages(), hide_index=True)


def main():
    st.set_page_config(page_title="Medical AI Lab", layout="wide", initial_sidebar_state="expanded")
    initialize_paths()
    st.markdown(CSS, unsafe_allow_html=True)
    with st.sidebar:
        st.header("Medical AI Lab")
        before = st.session_state.get("locale", "en")
        locale = st.selectbox(translate("language", before), LOCALES, format_func=LOCALES.get,
                              key="locale")
        translate_locale = partial(translate, locale=locale)
        unsealed = phase08_ui.accessed()
        def t(key):
            return translate_locale("p8_accessed" if unsealed and key in {"p3_sealed","p6_sealed"} else key)
        phase_key = "cohort_phase" if cohort_ui.summary() else "audit_phase" if uci_ui.summary() else "phase"
        stage = "p6_phase" if phase06_ui.active() else "p5_phase" if phase05_ui.active() else (
            "p4_phase" if phase04_ui.active() else "p3_phase")
        pages = PAGES
        if phase07b_ui.active():
            stage = "p7b_phase"
            pages = (*PAGES,"p7b_experiment","p7b_compare")
        if phase07c_ui.active():
            stage = "p7c_phase"
            pages = (*pages,"p7c_association")
        if phase08_ui.active():
            stage = "p8_phase"
            pages = (*pages,"p8_evaluation")
        st.caption(t(stage if phase03_ui.active() else phase_key))
        page = st.radio(t("navigation"), pages, format_func=t, key="page")
        st.divider()
        st.caption("Independent Research Project 002 · Baseline 001")
    if page == "overview":
        st.title("Medical AI Lab")
        st.caption(t("identity"))
    else:
        st.title(t(page))
    if phase08_ui.active():
        st.caption(phase08_ui.SCOPE)
    elif phase07c_ui.active():
        st.caption(phase07c_ui.SCOPE)
    frame = synthetic_data(canonical(default_config().model_dump(mode="json")).decode())
    handlers = {
        "overview": (overview, (t, locale)), "data": (explorer, (t, frame)),
        "cohort": (cohort, (t,)), "stats": (statistics, (t, frame)),
        "pre": (preprocessing, (t,)), "train": (training, (t,)),
        "eval": (evaluation, (t,)), "xai": (explanations, (t,)),
        "fair": (fairness, (t, frame)), "risk": (risk, (t,)),
        "experiments": (registry, (t,)), "reports": (reports, (t,)),
        "settings": (settings, (t, locale)),
        "p7b_experiment": (phase07b_ui.experiment, (t,)), "p7b_compare": (phase07b_ui.comparison, (t,)),
        "p7c_association": (phase07c_ui.association, ()),
        "p8_evaluation": (phase08_ui.evaluation, ()),
    }
    handler, args = handlers[page]
    handler(*args)
