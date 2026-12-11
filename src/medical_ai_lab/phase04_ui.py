"""Formal baseline dashboard backed by verified aggregate checkpoints."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import phase04_run as baseline
from .partition import read_json
from .phase04_data import LOCK, LR, OUTPUT
from .resumable import FORMAL, inventory
from .uci_source import sha256

STATES = ("Pending", "Running", "Completed", "Failed", "Interrupted", "Invalidated", "Cancelled")


def active():
    return LOCK.is_file()


def aggregate(name):
    row = baseline.registered()
    if row:
        try:
            return baseline.completed(row["id"], "phase04_aggregates") / name
        except (ValueError, PermissionError, OSError):
            pass
    return None


def status():
    row = baseline.registered()
    if row is None:
        return None, [], []
    tasks, attempts = inventory(FORMAL, row["id"])
    return row, tasks, attempts


def overview(t):
    if not active():
        return
    st.subheader(t("p4_phase"))
    _, tasks, _ = status()
    fits = sum(task["kind"] == "fit" and task["state"] == "Completed" for task in tasks)
    models = sum(task["kind"] == "fit" and task["fold"] == 0 and task["state"] == "Completed" for task in tasks)
    selection = aggregate("LR_MODEL_SELECTION.json")
    if not selection and tasks and any(task["kind"] == "select" and task["state"] == "Completed" for task in tasks):
        selection = baseline.completed(tasks[0]["run"], "selection") / "LR_MODEL_SELECTION.json"
    fit, final, c = st.columns(3)
    fit.metric(t("p4_fits"), f"{fits}/42")
    final.metric(t("p4_final_models"), models)
    c.metric(t("p4_selected"), f"{read_json(selection)['selected_c']:g}" if selection else "—")


def training(t):
    st.subheader(t("p4_training"))
    st.caption("M00_Dummy_Prior · M01_LR_L2 · cohort_v1 · split_v1")
    lock = read_json(LOCK)
    config = lock["config"]
    row, tasks, _ = status()
    st.write(f"**C** · {', '.join(f'{c:g}' for c in config['search_C'])}")
    st.caption(t("p4_budget"))
    st.caption(f"SHA-256 · {lock['effective_config_sha256']}")
    with st.expander(t("effective")):
        st.json(config, expanded=False)
        st.caption(f"PHASE04_CONFIG_LOCK.json · {sha256(LOCK)}")
    st.button(t("p4_start"), key="p4_start", type="primary", disabled=row is not None,
              on_click=start_callback)
    st.caption(t("p4_other_locks"))
    if "p4_status_message" in st.session_state:
        st.info(st.session_state.pop("p4_status_message"))
    if not row:
        return
    st.progress(sum(task["kind"] == "fit" and task["state"] == "Completed" for task in tasks) / 42,
                text=f"{sum(task['kind'] == 'fit' and task['state'] == 'Completed' for task in tasks)}/42")
    current = next((task for task in tasks if task["state"] == "Running"), None)
    if current:
        st.write(f"Running · {current['trial']} · Fold {current['fold']}")
    if path := aggregate("VALIDATION_MODEL_COMPARISON.csv"):
        table = pd.read_csv(path)
        st.dataframe(table[["model_id", "selected_c", "all_cv_fit_seconds", "final_train_fit_seconds",
                            "final_converged"]], hide_index=True)
    st.button(t("refresh"), key="p4_train_refresh")
    logs = sorted(FORMAL.glob(f"{row['id']}-*.log"), key=lambda path: path.stat().st_mtime)
    if logs:
        with st.expander(t("workerlog")):
            st.code(logs[-1].read_text(encoding="utf-8", errors="replace")[-9000:], wrap_lines=True)


def start_callback():
    try:
        run, _ = baseline.start()
        st.session_state.p4_status_message = f"Run · {run}"
    except (OSError, ValueError, RuntimeError) as error:
        st.session_state.p4_status_message = str(error)


def change_callback(run, action):
    try:
        baseline.change_run(run, action)
    except (OSError, ValueError, RuntimeError) as error:
        st.session_state.p4_status_message = str(error)


def registry(t):
    st.subheader(t("p4_training"))
    row, tasks, attempts = status()
    if not row:
        st.info(t("awaiting"))
        return
    fits = sum(task["kind"] == "fit" and task["state"] == "Completed" for task in tasks)
    st.write(f"**{fits}/42** · {t('p4_fits')}")
    st.caption(f"Run · {row['id']} · {row['control']} · SHA-256 {row['config_hash']}")
    st.caption(" · ".join(f"{state} {sum(task['state'] == state for task in tasks)}" for state in STATES))
    current = next((task for task in tasks if task["state"] == "Running"), None)
    if current:
        st.write(f"Running · {current['trial']} · Fold {current['fold']}")
    lookup = {attempt["id"]: attempt for attempt in attempts}
    rows = [{"Trial": task["trial"], "Fold": task["fold"], "Task": task["kind"], "State": task["state"],
             "Checkpoint SHA-256": lookup.get(task["current_attempt"], {}).get("manifest_sha256"),
             "Status detail": task["reason"]} for task in tasks]
    st.dataframe(rows, hide_index=True, height=280)
    integrity_failures = any(task["state"] == "Invalidated" for task in tasks)
    st.caption(t("p4_integrity_fail") if integrity_failures else t("p4_integrity"))
    unfinished = any(task["state"] != "Completed" for task in tasks) and row["control"] != "cancelled"
    resume = unfinished and current is None and not integrity_failures
    st.caption(t("p4_resume_ready") if resume else t("p4_resume_unavailable"))
    pause, cancel, restore, refresh = st.columns(4)
    pause.button(t("p4_pause"), key="p4_pause", disabled=not unfinished or row["control"] != "active",
                 on_click=change_callback, args=(row["id"], "pause"))
    cancel.button(t("p4_cancel"), key="p4_cancel", disabled=not unfinished,
                  on_click=change_callback, args=(row["id"], "cancel"))
    restore.button(t("p4_resume"), key="p4_resume", disabled=not resume,
                   on_click=change_callback, args=(row["id"], "resume"))
    refresh.button(t("refresh"), key="p4_registry_refresh")
    if "p4_status_message" in st.session_state:
        st.info(st.session_state.pop("p4_status_message"))


def evaluation(t):
    st.subheader(t("p4_evaluation"))
    st.caption(baseline.VALIDATION_LABEL)
    path = aggregate("VALIDATION_AGGREGATES.json")
    if not path:
        st.info(t("awaiting"))
        return
    final = read_json(path)["models"]
    comparison = pd.read_csv(path.with_name("VALIDATION_MODEL_COMPARISON.csv"))
    columns = {"model_id": "Model", "validation_ap": "Validation AP", "validation_auroc": "Validation AUROC",
               "validation_brier": "Brier score", "validation_log_loss": "Log loss",
               "validation_mean_risk": "Mean predicted risk", "validation_calibration_intercept": "Cal. intercept",
               "validation_calibration_slope": "Cal. slope", "mean_cv_ap": "Mean CV AP", "sd_cv_ap": "CV AP SD",
               "mean_cv_auroc": "Mean CV AUROC", "pooled_ap": "Pooled OOF AP", "pooled_auroc": "Pooled OOF AUROC"}
    st.dataframe(comparison[list(columns)].rename(columns=columns), hide_index=True,
                 column_config={label: st.column_config.NumberColumn(format="%.5f")
                                for label in columns.values() if label != "Model"})
    labels = (t("roc"), t("pr"), t("calibration"), t("confusion"), t("p4_search"))
    roc, pr, reliability, reference, search = st.tabs(labels)
    for tab, kind, x, y, x_label, y_label in (
        (roc, "roc", "fpr", "tpr", "False positive rate", "True positive rate"),
        (pr, "pr", "recall", "precision", "Recall", "Precision"),
        (reliability, "reliability", "mean_predicted", "observed", "Mean prediction", "Observed proportion"),
    ):
        with tab:
            chart = go.Figure()
            chart.add_scatter(x=[0, 1], y=([final[0]["validation"]["event_rate"]]*2 if kind == "pr" else [0, 1]),
                              mode="lines", line={"dash": "dash", "color": "#8e9bab"}, name=t("p4_reference"))
            for result in final:
                values = result["validation"][kind]
                if kind == "reliability":
                    values = pd.DataFrame(values)
                color = "#096d7a" if result["model_id"] == LR else "#686d7a"
                chart.add_scatter(x=values[x], y=values[y], name=result["model_id"],
                                  line={"color": color}, mode="lines+markers" if kind == "reliability" else "lines")
            if kind == "reliability":
                highest = max(value for result in final for item in result["validation"]["reliability"]
                              for value in (item["mean_predicted"], item["observed"]))
                chart.update_xaxes(range=[0, min(1, highest * 1.12)])
                chart.update_yaxes(range=[0, min(1, highest * 1.12)])
            chart.update_layout(xaxis_title=x_label, yaxis_title=y_label, height=370)
            st.plotly_chart(chart, key=f"p4_{kind}")
    with reference:
        st.caption(t("p4_threshold"))
        st.dataframe([{"Model": row["model_id"], **row["validation"]["reference"]} for row in final], hide_index=True)
    with search:
        summary = pd.read_csv(path.with_name("LR_HYPERPARAMETER_SEARCH.csv"))
        st.dataframe(summary[["c", "complete_folds", "all_converged", "mean_cv_ap", "sd_cv_ap",
                              "mean_cv_auroc", "mean_cv_brier", "mean_cv_log_loss"]], hide_index=True)


def explanations(t):
    st.subheader(t("p4_coefficients"))
    st.caption(f"{LR} · full Train")
    st.info(t("p4_coeff_limits"))
    if path := aggregate("LR_COEFFICIENTS.csv"):
        table = pd.read_csv(path)
        ranks = table.coefficient.abs().nlargest(14).index
        st.dataframe(table.loc[ranks, ["source_field", "encoded_feature", "coefficient", "exp_coefficient",
                                      "interpretation_limit"]], hide_index=True)
        st.download_button("LR_COEFFICIENTS.csv", path.read_bytes(), path.name, mime="text/csv", key="p4_coef_csv")


def reports(t):
    figures = sorted((OUTPUT / "figures").glob("FIG*.png"))
    if figures:
        st.subheader(t("p4_evaluation"))
        figure = st.selectbox(t("p4_figures"), figures, format_func=lambda path: path.stem.replace("_", " "))
        st.image(figure.read_bytes())
        svg = figure.with_suffix(".svg")
        if svg.is_file():
            st.download_button("SVG", svg.read_bytes(), svg.name, mime="image/svg+xml")
    if path := aggregate("VALIDATION_MODEL_COMPARISON.csv"):
        st.download_button(path.name, path.read_bytes(), path.name, mime="text/csv", key="p4_eval_csv")
