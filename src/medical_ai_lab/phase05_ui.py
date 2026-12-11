"""Workbench views backed by the authorized Phase 5 plan and published aggregates."""
import json

import pandas as pd
import plotly.graph_objects as go
import psutil
import streamlit as st

from .partition import read_json
from .phase04_run import VALIDATION_LABEL
from .phase05_data import LOCK, MODELS, OUT
from .phase05_probe import gpu_status
from .phase05_run import adjust, start, status
from .resumable import ENSEMBLE

STATES = ("Pending","Running","Completed","Failed","Interrupted","Invalidated","Cancelled")


def active():
    return LOCK.is_file()


def counts(tasks):
    return sum(row["kind"] == "fit" and row["state"] == "Completed" for row in tasks)


def overview(t):
    _, tasks, _ = status()
    st.subheader(t("p5_phase"))
    fits, finalists, scope = st.columns(3)
    fits.metric(t("p4_fits"), f"{counts(tasks)}/242")
    finalists.metric(t("p4_final_models"), f"{2+sum(x['kind']=='fit' and x['fold']==0 and x['state']=='Completed' for x in tasks)}/4")
    scope.metric(t("p5_xgb_device"), read_json(LOCK)["config"]["device"].upper())
    rows = [{"Model": name, "Status": "Completed", "Final Train": "Saved"}
            for name in ("M00_Dummy_Prior", "M01_LR_L2")]
    for family, name in MODELS.items():
        family_tasks = [item for item in tasks if item["trial"].startswith(family + "_")]
        fit = next((item for item in family_tasks if item["trial"] == f"{family}_final"), None)
        cv = sum(item["state"] == "Completed" and item["kind"] == "fit"
                 for item in family_tasks if item["fold"] is not None and item["fold"] > 0)
        rows.append({"Model": name, "Status": f"{cv}/120 CV completed",
                     "Final Train": fit["state"] if fit else "Pending"})
    st.dataframe(rows, hide_index=True)


def callback(action, run=None):
    try:
        if action == "start":
            start()
        else:
            adjust(run, action)
    except (ValueError, RuntimeError, OSError) as exc:
        st.session_state["p5_message"] = str(exc)


@st.cache_data(ttl=4, show_spinner=False)
def hardware():
    return gpu_status(), psutil.virtual_memory().available / 2**30, psutil.cpu_count()


def show_run(t, row, tasks, attempts):
    current = next((x for x in tasks if x["state"] == "Running"), None)
    st.progress(counts(tasks)/242, text=f"{counts(tasks)}/242")
    st.caption(" · ".join(f"{name} {sum(x['state']==name for x in tasks)}" for name in STATES))
    if not row:
        return
    st.caption(f"SHA-256 · {row['config_hash']}")
    if current:
        st.write(f"Running · {current['trial']} · Fold {current['fold']}")
        live = next((x for x in attempts if x["id"] == current["current_attempt"]), None)
        if live:
            st.caption(f"PID {live['pid']} · {live['started']} UTC")
    last = next((x for x in reversed(attempts) if x["state"] == "Completed" and x["artifact"]), None)
    if last:
        result = read_json(ENSEMBLE / last["artifact"] / "result.json")
        st.caption(f"{result.get('trial', result['kind'])} · {result['elapsed_seconds']:.2f} s · "
                   f"RSS {result['peak_rss_bytes']/2**20:.1f} MiB")
    if "p5_message" in st.session_state:
        st.error(st.session_state.pop("p5_message"))


def training(t):
    st.subheader(t("p5_training"))
    st.caption("M02_RandomForest · M03_XGBoost · cohort_v1 · split_v1")
    cfg = read_json(LOCK)["config"]
    row, tasks, attempts = status()
    st.caption(f"RF CPU · XGBoost {cfg['device'].upper()} · 6 threads · 1 task · 5 patient-grouped folds")
    st.button(t("p5_start"), key="p5_start", type="primary", disabled=row is not None,
              on_click=callback, args=("start",))
    st.button(t("refresh"), key="p5_training_refresh")
    show_run(t,row,tasks,attempts)
    gpu, ram_gib, logical_cpus = hardware()
    st.caption(f"CPU · {logical_cpus} logical · Available RAM {ram_gib:.1f} GiB")
    if gpu:
        st.caption(f"{gpu['name']} · VRAM {gpu['used_mib']}/{gpu['total_mib']} MiB · GPU {gpu['utilization_percent']}%")
    with st.expander(t("effective")):
        st.json(cfg, expanded=False)
    for family, tab in zip(MODELS, st.tabs(["Random Forest", "XGBoost"]), strict=True):
        with tab:
            data = read_json(OUT / f"{family.upper()}_TRIAL_MANIFEST.json")
            st.dataframe(pd.json_normalize(data["trials"]).rename(columns=lambda name: name.removeprefix("parameters.")),
                         hide_index=True, height=300)
            selection = OUT / f"{family.upper()}_MODEL_SELECTION.json"
            if selection.exists():
                st.json(read_json(selection), expanded=False)
    if row:
        logs = sorted(ENSEMBLE.glob(f"{row['id']}-*.log"), key=lambda p:p.stat().st_mtime)
        if logs:
            with st.expander(t("workerlog")):
                st.code(logs[-1].read_text(encoding="utf-8", errors="replace")[-9000:], wrap_lines=True)


def registry(t):
    st.subheader(t("p5_training"))
    row, tasks, attempts = status()
    show_run(t,row,tasks,attempts)
    if not row:
        return
    recent = {a["id"]: a for a in attempts}
    st.dataframe([{"Trial": x["trial"],"Fold": x["fold"],"State": x["state"],"Reason": x["reason"],
                   "Checkpoint SHA-256":recent.get(x["current_attempt"],{}).get("manifest_sha256")}
                  for x in tasks], hide_index=True, height=320)
    running = any(x["state"]=="Running" for x in tasks)
    unfinished = row["control"]!="cancelled" and any(x["state"]!="Completed" for x in tasks)
    damaged = next((x["sequence"] for x in tasks if x["state"] == "Invalidated"), None)
    blocked = damaged is not None and any(x["sequence"] > damaged and x["state"] == "Completed" and
                                          x["kind"] != "fit" for x in tasks)
    for col, action, key, disabled in zip(st.columns(4), ("pause","cancel","resume","refresh"),
        ("p4_pause","p4_cancel","p4_resume","refresh"),
        (not unfinished or row["control"]!="active",not unfinished,not unfinished or running or blocked,False), strict=True):
        if action == "refresh":
            col.button(t(key), key="p5_registry_refresh")
        else:
            col.button(t(key), key=f"p5_{action}", disabled=disabled, on_click=callback, args=(action,row["id"]))


def evaluation(t):
    st.subheader(t("p5_evaluation"))
    st.caption(VALIDATION_LABEL)
    path = OUT / "FOUR_MODEL_COMPARISON.csv"
    if not path.exists():
        st.info(t("awaiting"))
        return
    table = pd.read_csv(path)
    columns = {"model_id":"Model","validation_ap":"Validation AP","validation_auroc":"Validation AUROC",
               "validation_brier":"Brier","validation_log_loss":"Log loss","mean_cv_ap":"CV AP",
               "sd_cv_ap":"CV AP SD","mean_cv_auroc":"CV AUROC","pooled_oof_ap":"OOF AP"}
    st.dataframe(table[list(columns)].rename(columns=columns), hide_index=True)
    values = read_json(OUT / "VALIDATION_AGGREGATES.json")["models"]
    tabs = st.tabs([t("roc"),t("pr"),t("calibration"),t("p5_cost")])
    for tab, key, x, y, xlabel, ylabel in zip(tabs[:3],("roc","pr","reliability"),
            ("fpr","recall","mean_predicted"),("tpr","precision","observed"),
            ("False positive rate","Recall","Mean predicted probability"),
            ("True positive rate","Precision","Observed event proportion"),strict=True):
        with tab:
            fig = go.Figure()
            ymax = 1
            if key == "reliability":
                ymax = min(1,1.15*max(max(bin_["observed"],bin_["mean_predicted"]) for r in values
                                      for bin_ in r["validation"]["reliability"]))
            ref = [values[0]["validation"]["event_rate"]]*2 if key == "pr" else [0,ymax]
            fig.add_scatter(x=[0,ymax],y=ref,name=t("p4_reference"),mode="lines",line={"dash":"dash","color":"#8291a3"})
            for result in values:
                data = result["validation"][key]
                if key == "reliability":
                    data = pd.DataFrame(data)
                if key == "pr":
                    fig.add_scatter(x=data[x][::-1],y=data[y][::-1],mode="lines",
                                    line={"shape":"vh"},name=result["model_id"])
                else:
                    fig.add_scatter(x=data[x],y=data[y],mode="lines+markers" if key=="reliability" else "lines",
                                    name=result["model_id"])
            fig.update_layout(xaxis_title=xlabel,yaxis_title=ylabel,height=370)
            st.plotly_chart(fig, key=f"p5_{key}")
    with tabs[3]:
        st.dataframe(table[["model_id","model_bytes","full_train_fit_seconds","validation_prediction_seconds"]],
                     hide_index=True)
    st.download_button(path.name, path.read_bytes(),path.name,mime="text/csv",key="phase05_compare")


def explanations(t):
    st.subheader(t("p5_importance"))
    st.caption(t("p5_importance_limits"))
    for family in MODELS:
        path = OUT / f"{family.upper()}_INTERNAL_IMPORTANCE.csv"
        if path.is_file():
            table = pd.read_csv(path).nlargest(12,"importance")
            with st.expander(MODELS[family]):
                st.dataframe(table,hide_index=True)


def reports(t):
    figures = sorted((OUT/"figures").glob("*.png"))
    if not figures:
        return
    selected = st.selectbox(t("p5_figures"),figures,format_func=lambda p:p.stem.replace("_"," "),key="p5_charts")
    st.image(selected.read_bytes())
    svg = selected.with_suffix(".svg")
    st.download_button("SVG",svg.read_bytes(),svg.name,mime="image/svg+xml",key="p5_svg")
