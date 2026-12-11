"""Workbench controls and clearly scoped nested development comparisons."""
from collections import Counter

import pandas as pd
import plotly.express as px
import streamlit as st

from .partition import read_json
from .phase05_data import OUT as PHASE05
from .phase05_probe import gpu_status
from .phase07b_data import LOCK,MANIFEST,NESTED,OUT
from .phase07b_run import adjust,start,status

STATES = ("Pending","Running","Completed","Failed","Interrupted","Invalidated","Cancelled")
HISTORICAL = "Historical Validation Results"
NESTED_LABEL = "Nested Development CV Results"
SEAL = "Not Independent Test Results"


def active():
    return LOCK.is_file()


def counts(tasks):
    return (sum(task["state"]=="Completed" and task["kind"]=="inner_fit" for task in tasks),
            sum(task["state"]=="Completed" and task["kind"]=="outer_fit" for task in tasks))


def overview(t):
    _,tasks,_ = status()
    inner,outer = counts(tasks)
    st.subheader(t("p7b_phase"))
    first,second,third = st.columns(3)
    first.metric(t("p4_fits"),f"{inner+outer}/340")
    second.metric(t("p7b_outer"),f"{outer}/40")
    third.metric(t("p6_scope"),t("p6_sealed"))


def callback(action,run=None):
    try:
        if action=="start":
            start()
        else:
            adjust(run,action)
    except (ValueError,RuntimeError,OSError) as error:
        st.session_state["p7b_message"] = str(error)


@st.cache_data(ttl=8,show_spinner=False)
def device_now():
    return gpu_status()


def experiment(t):
    lock = read_json(LOCK)
    cfg = lock["config"]
    row,tasks,attempts = status()
    inner,outer = counts(tasks)
    left,right = st.columns(2)
    left.progress(inner/300,text=f"{t('p7b_inner')} · {inner}/300")
    right.progress(outer/40,text=f"{t('p7b_outer')} · {outer}/40")
    st.caption(f"{inner+outer}/340 · XGBoost {cfg['device'].upper()} · {cfg['threads']} numerical threads · 1 active task")
    st.caption(f"SHA-256 · {lock['config_sha256']}")
    st.caption(" · ".join(f"{kind} {sum(t['state']==kind for t in tasks)}" for kind in STATES))
    st.button(t("p7b_start"),key="p7b_start",disabled=row is not None,on_click=callback,args=("start",))
    current = next((item for item in tasks if item["state"]=="Running"),None)
    if current:
        st.write(f"Running · {current['trial']} · Outer {current['batch']} · Inner {current['fold']}")
    if phase_gpu := device_now():
        st.caption(f"{phase_gpu['name']} · {phase_gpu['used_mib']}/{phase_gpu['total_mib']} MiB (device-wide)")
    by_attempt = {attempt["id"]:attempt for attempt in attempts}
    attempts_per_task = Counter(attempt["task"] for attempt in attempts)
    if row:
        resumed = sum(total > 1 for total in attempts_per_task.values())
        failed = sum(attempt["state"]=="Failed" for attempt in attempts)
        st.caption(f"Failed attempts {failed} · Reattempted tasks {resumed}")
        finished = next((a for a in reversed(attempts) if a["state"]=="Completed" and a["artifact"]),None)
        if finished:
            latest = read_json(NESTED/finished["artifact"]/"result.json")
            st.caption(f"{latest['elapsed_seconds']:.2f} s · CPU {latest['cpu_seconds']:.2f} s · "
                       f"RSS {latest['peak_rss_bytes']/2**20:.1f} MiB")
            if "metrics" in latest:
                st.write(f"{latest['arm']} · AP {latest['metrics']['ap']:.5f} · AUROC {latest['metrics']['auroc']:.5f}")
        active = row["control"]!="cancelled" and any(x["state"]!="Completed" for x in tasks)
        broken = next((x["sequence"] for x in tasks if x["state"]=="Invalidated"),None)
        blocked = broken is not None and any(x["sequence"]>broken and x["state"]=="Completed"
                                             and x["kind"] in {"select","outer_fit","export"} for x in tasks)
        controls = st.columns(4)
        for col,label,action,disable in zip(controls,("p4_pause","p4_cancel","p4_resume","refresh"),
                ("pause","cancel","resume","refresh"),
                (not active or row["control"]!="active",not active,not active or current is not None or blocked,False),
                strict=True):
            if action=="refresh":
                col.button(t(label),key="p7b_refresh")
            else:
                col.button(t(label),key=f"p7b_{action}",disabled=disable,on_click=callback,args=(action,row["id"]))
        st.dataframe([{"Trial":item["trial"],"Outer":item["batch"],"Inner":item["fold"],"Kind":item["kind"],
                       "State":item["state"],"Attempts":attempts_per_task[item["id"]],"Detail":item["reason"],
                       "Checkpoint SHA-256":by_attempt.get(item["current_attempt"],{}).get("manifest_sha256")}
                      for item in tasks],hide_index=True,height=315)
    if "p7b_message" in st.session_state:
        st.error(st.session_state.pop("p7b_message"))
    study = read_json(MANIFEST)
    with st.expander(t("effective")):
        st.json(cfg,expanded=False)
    tabs = st.tabs(list(study["candidates"]))
    for (arm,candidates),pane in zip(study["candidates"].items(),tabs,strict=True):
        with pane:
            st.dataframe(pd.json_normalize(candidates).rename(
                columns=lambda field:field.removeprefix("overrides.")),hide_index=True)
    if (OUT/"RUNTIME_SUMMARY.json").is_file():
        st.dataframe(read_json(OUT/"RUNTIME_SUMMARY.json")["by_arm"],hide_index=True,height=280)
    if (OUT/"NESTED_RESULTS.json").is_file():
        choices = read_json(OUT/"NESTED_RESULTS.json")["choices"]
        st.dataframe([{"Arm":row["arm"],"Outer":row["outer"],"Selection":row["choice"]["id"],
                       "Weight":row["choice"]["weight"],"Feature set":row["choice"]["feature"]}
                      for row in choices],hide_index=True,height=290)


def comparison(t):
    st.caption(SEAL)
    old,new = st.tabs([HISTORICAL,NESTED_LABEL])
    with old:
        frame = pd.read_csv(PHASE05/"FOUR_MODEL_COMPARISON.csv")
        st.dataframe(frame[["model_id","validation_ap","validation_auroc","validation_brier"]],hide_index=True)
    with new:
        path = OUT/"NESTED_RESULTS.json"
        if not path.exists():
            st.info(t("awaiting"))
            return
        report = read_json(path)
        rows = [{"Arm":arm,"Mean outer AP":value["mean_ap"],"Outer AP SD":value["sd_ap"],"Pooled AP":value["pooled"]["ap"],
                 "Pooled AUROC":value["pooled"]["auroc"],"Pooled Brier":value["pooled"]["brier"]}
                for arm,value in report["pooled"].items()]
        st.dataframe(rows,hide_index=True,column_config={key:st.column_config.NumberColumn(format="%.6f")
                     for key in rows[0] if key!="Arm"})
        frame = pd.DataFrame([{"Outer":r["outer"],"Arm":r["arm"],"AP":r["metrics"]["ap"]}
                              for r in report["folds"]])
        chart = px.line(frame,x="Outer",y="AP",color="Arm",markers=True)
        chart.update_xaxes(title_text="Outer fold",dtick=1)
        st.plotly_chart(chart,key="p7b_fold_ap")
        st.dataframe(pd.read_csv(OUT/"PAIRED_BOOTSTRAP_RESULTS.csv"),hide_index=True,height=240)
        path = OUT/"OUTER_FOLD_METRICS.csv"
        st.download_button(path.name,path.read_bytes(),path.name,mime="text/csv",key="p7b_metrics")


def reports(t):
    figures = sorted((OUT/"figures").glob("*.png"))
    if figures:
        choice = st.selectbox(t("p7b_figures"),figures,format_func=lambda p:p.stem.replace("_"," "),key="p7b_figures")
        st.image(choice.read_bytes())
        svg = choice.with_suffix(".svg")
        st.download_button("SVG",svg.read_bytes(),svg.name,mime="image/svg+xml",key="p7b_svg")
