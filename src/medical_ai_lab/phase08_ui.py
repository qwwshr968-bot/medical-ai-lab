"""Read-only workbench views for the internal holdout."""
import pandas as pd
import streamlit as st

from .partition import read_json
from .phase08_access import LOCK, OUT, PREDICTIONS, status_log

SCOPE = "Internal Holdout Evaluation · Research Use Only · Not External Clinical Validation"
NAMES = ["Dummy","LR","RF","XGBoost","LR_Isotonic"]
TITLES={"Dummy":"Dummy prior","LR":"Logistic Regression","RF":"Random Forest","XGBoost":"XGBoost","LR_Isotonic":"LR Isotonic"}


def active():
    return LOCK.is_file()


def accessed():
    return active() and any(r["event"] in ("authorized_decode_started","decoded") for r in status_log())


def ready():
    return (OUT/"RESEARCH_PUBLICATION.json").is_file()


def table(name):
    return pd.read_csv(OUT/name,keep_default_na=False,na_values=[""])


def waiting():
    if ready():
        return False
    st.info("The final model and statistical plan are locked. Holdout results will appear after the signed evaluation is published.")
    return True


def overview():
    lock=read_json(LOCK)
    st.subheader("Final Holdout Evaluation")
    left,center,right=st.columns(3)
    left.metric("Final model lock","Verified")
    center.metric("Test access","Accessed in Phase 8" if accessed() else "Awaiting authorized evaluation")
    summary=lock["analysis"]["test_expected"]
    right.metric("Test encounters",f"{summary['records']:,}")
    if ready():
        view=table("TEST_MODEL_PERFORMANCE.csv")
        st.dataframe(view[["model","analysis","ap","auroc","brier"]],hide_index=True)


def image(stem,key):
    selected=sorted((OUT/"figures").glob(stem+".png"))
    if selected:
        st.image(str(selected[0]))
        svg=selected[0].with_suffix(".svg")
        st.download_button("Download SVG",svg.read_bytes(),svg.name,mime="image/svg+xml",key=key)


def evaluation():
    if waiting():
        return
    history=read_json(OUT/"TEST_ACCESS_LOG.json")
    st.caption("Formal Test access was authorized after the final model and statistical analysis plan were locked.")
    records,pats,events=st.columns(3)
    counts=history["test_counts"]
    records.metric("Holdout encounters",f"{counts['records']:,}")
    pats.metric("Independent patients",f"{counts['patients']:,}")
    events.metric("Recorded events",f"{counts['positive']:,}")
    results,cal,dca,development=st.tabs(["Performance and paired comparisons","Calibration","Decision and threshold analysis","Development and Test"])
    with results:
        s=table("TEST_MODEL_PERFORMANCE.csv")
        st.dataframe(s[["model","analysis","ap","auroc","brier","log_loss"]],hide_index=True)
        metric=st.radio("Patient-percentile intervals",["ap","auroc","brier","log_loss"],horizontal=True,key="p8_metric")
        boot=table("tables/TEST_MODEL_BOOTSTRAP.csv")
        st.dataframe(boot.loc[boot.metric.eq(metric)],hide_index=True)
        comparisons=table("PAIRED_BOOTSTRAP_RESULTS.csv")
        st.dataframe(comparisons.loc[comparisons.metric.eq(metric)],hide_index=True)
        image("FIG06_*","p8_pair_svg")
    with cal:
        st.dataframe(table("TEST_CALIBRATION_RESULTS.csv"),hide_index=True)
        image("FIG07_*","p8_cal_svg")
        st.caption("Calibration-in-the-large uses a slope-one offset. The joint regression supplies its own intercept and slope.")
    with dca:
        image("FIG09_*","p8_dca_svg")
        selected=st.selectbox("Fixed classification threshold",read_json(LOCK)["analysis"]["thresholds"],
                              format_func=lambda q:f"{q:.0%}",key="p8_threshold")
        row=table("tables/TEST_THRESHOLDS.csv")
        st.dataframe(row.loc[row.threshold.eq(selected),["model","reference","tp","fp","tn","fn","sensitivity",
                                                        "specificity","precision","npv","f1","action_fraction"]],hide_index=True)
        st.dataframe(table("tables/TEST_DCA_BOOTSTRAP.csv"),hide_index=True,height=270)
    with development:
        st.dataframe(table("FINAL_MODEL_PERFORMANCE_TABLE.csv"),hide_index=True)
        image("FIG12_*","p8_development_svg")
    with st.expander("Immutable model identity and Test access log"):
        st.json({"model_lock":read_json(OUT/"FINAL_MODEL_LOCK.json"),
                 "chronology":[{k:r[k] for k in ("event","utc")} for r in history["events"]]},expanded=False)


def fairness():
    if waiting():
        return
    factor=st.radio("Subgroup dimension",["age","sex","race"],format_func=str.title,horizontal=True,key="p8_factor")
    model=st.selectbox("Locked probability output",NAMES,format_func=TITLES.get,key="p8_fair_model")
    tbl=table("tables/TEST_SUBGROUP_COUNTS.csv")
    rows=table("TEST_SUBGROUP_RESULTS.csv")
    sub=rows.loc[rows.factor.eq(factor)&rows.model.eq(model)]
    population,performance_tab,calibration_tab,thresholds=st.tabs(["Counts and event rates","Discrimination intervals",
                                                                   "Calibration","Threshold performance"])
    with population:
        st.dataframe(tbl.loc[tbl.factor.eq(factor)],hide_index=True)
        st.caption("The recorded Other category, Unknown/Invalid and Unrecorded are shown separately. Sparse groups retain their counts.")
    with performance_tab:
        st.dataframe(sub.loc[sub.metric.isin(["ap","auroc","brier","ap_above_prevalence","ap_lift"]),
                     ["subgroup","n","events","event_rate","metric","value","lower_95","upper_95","wide_interval"]],hide_index=True)
        st.caption("The subgroup event rate is the no-information AP reference. The intervals are marginal patient-level intervals.")
        image({"age":"FIG13_*","sex":"FIG14_*","race":"FIG15_*"}[factor],"p8_fair_svg")
    with calibration_tab:
        st.dataframe(sub.loc[sub.metric.isin(["calibration_in_the_large","mean_risk","event_rate"])],hide_index=True)
        image("FIG16_*","p8_fair_cal_svg")
    with thresholds:
        selection=st.selectbox("Fixed operating point",read_json(LOCK)["analysis"]["fairness_thresholds"],
                               format_func=lambda x:f"{x:.0%}",key="p8_fair_threshold")
        sel=sub.loc[sub.metric.str.endswith(f"_{selection:.2f}")]
        st.dataframe(sel[["subgroup","metric","value","lower_95","upper_95","valid_replicates"]],hide_index=True)
        st.caption("Sample-insufficient and empty categories have no performance rank. See Counts and event rates for their coverage.")


def experiment():
    st.subheader("Phase 8 evaluation checkpoints")
    st.caption("The evaluation uses frozen probabilities. Training and threshold selection controls are unavailable.")
    evidence=read_json(OUT/"TEST_ACCESS_LOG.json") if (OUT/"TEST_ACCESS_LOG.json").exists() else None
    stages=[
        {"Step":"Pre-unseal verification and final lock","State":"Completed","Identity":read_json(LOCK)["model_lock_sha256"]},
        {"Step":"Authorized access and immutable inference","State":"Completed" if PREDICTIONS.exists() else "Pending",
         "Identity":evidence["predictions_sha256"] if evidence else None},
        {"Step":"Patient-paired bootstrap and subgroup evaluation","State":"Completed" if ready() else "Pending",
         "Identity":evidence["evaluation_sha256"] if evidence else None},
    ]
    st.dataframe(stages,hide_index=True)
    if evidence:
        st.dataframe([{"Access event":r["event"],"UTC":r["utc"],"Lock SHA-256":r["config_lock_sha256"]}
                      for r in evidence["events"]],hide_index=True)


def reports():
    items=sorted((OUT/"figures").glob("*.png"))
    if items:
        selection=st.selectbox("Phase 8 scientific figures",items,format_func=lambda p:p.stem.replace("_"," "),key="p8_figure")
        image(selection.stem,"p8_report_svg")
