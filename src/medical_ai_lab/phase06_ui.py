"""Read-only calibration, decision curves and optimization proposals."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .core import OUTPUTS
from .partition import read_json
from .phase04_run import VALIDATION_LABEL

OUT = OUTPUTS/"phase06"
COLORS = {"original":"#717784","sigmoid":"#087e84","isotonic":"#554b95"}
MODEL_COLORS = ["#176d79","#a45a29","#514a93"]


def active():
    return (OUT/"CALIBRATION_RESULTS.csv").is_file()


def overview(t):
    st.subheader(t("p6_phase"))
    first,second,third = st.columns(3)
    first.metric(t("p6_maps"), 6)
    second.metric(t("p6_variants"), 10)
    third.metric(t("p6_scope"), t("p6_sealed"))


def evaluation(t):
    st.subheader(t("p6_evaluation"))
    st.caption(VALIDATION_LABEL)
    st.caption(t("p6_selection_caveat"))
    data = read_json(OUT/"VALIDATION_AGGREGATES.json")
    mpath = OUT/"CALIBRATION_RESULTS.csv"
    calibration,decision,threshold = st.tabs([t("p6_calibration"),t("p6_dca"),t("p6_technical")])
    with calibration:
        table = pd.read_csv(mpath)
        headers = {"model_id":"Model","method":"Probability","brier":"Brier","log_loss":"Log loss",
                   "ece":"ECE","intercept":"Cal. intercept","slope":"Cal. slope","ap":"AP","auroc":"AUROC"}
        st.dataframe(table[list(headers)].rename(columns=headers),hide_index=True,
                     column_config={label:st.column_config.NumberColumn(format="%.6f")
                                    for label in list(headers.values())[2:]})
        model = st.selectbox(t("model"),list(dict.fromkeys(table.model_id)),index=1,key="p6_reliability_model")
        entries = [r for r in data["results"] if r["model_id"]==model]
        cap = min(1,1.12*max(max(b["observed"],b["mean_predicted"]) for r in entries for b in r["reliability"]))
        fig = go.Figure()
        fig.add_scatter(x=[0,cap],y=[0,cap],name=t("p4_reference"),mode="lines",
                        line={"dash":"dash","color":"#8996a6"})
        for row in entries:
            bins = row["reliability"]
            fig.add_scatter(x=[b["mean_predicted"] for b in bins],y=[b["observed"] for b in bins],
                            customdata=[b["n"] for b in bins],mode="lines+markers",
                            hovertemplate="Predicted %{x:.3f}<br>Observed %{y:.3f}<br>N %{customdata}",
                            name=row["method"].title(),line={"color":COLORS[row["method"]]})
        fig.update_layout(xaxis_title="Mean predicted probability",yaxis_title="Observed event proportion",
                          xaxis_range=[0,cap],yaxis_range=[0,cap],height=365)
        st.plotly_chart(fig,key="p6_reliability_chart")
        st.download_button(mpath.name,mpath.read_bytes(),mpath.name,mime="text/csv",key="p6_cal_download")
    with decision:
        st.caption(t("p6_dca_caveat"))
        chosen = st.selectbox(t("p6_probability"),list(COLORS),format_func=str.title,key="p6_dca_method")
        zoom = st.checkbox(t("p6_focus"),True,key="p6_dca_focus")
        path = OUT/"DCA_RESULTS.csv"
        points = pd.read_csv(path)
        preview = points.loc[points.method.eq(chosen)]
        if zoom:
            preview = preview.loc[preview.threshold.le(.30)]
        ref = preview.drop_duplicates("threshold")
        fig = go.Figure()
        for key, label in [("treat_all","Treat all"),("treat_none","Treat none")]:
            fig.add_scatter(x=ref.threshold,y=ref[key],mode="lines",name=label,
                            line={"dash":"dash","color":"#8592a3" if key=="treat_none" else "#9e6c58"})
        for (name,sample),color in zip(preview.groupby("model_id",sort=False),MODEL_COLORS,strict=True):
            fig.add_scatter(x=sample.threshold,y=sample.net_benefit,mode="lines",name=name,line={"color":color})
        fig.update_layout(xaxis_title="Exploratory threshold probability",yaxis_title="Net benefit per encounter",
                          height=365)
        st.plotly_chart(fig,key="p6_dca_chart")
        st.download_button(path.name,path.read_bytes(),path.name,mime="text/csv",key="p6_dca_download")
    with threshold:
        st.caption(t("p6_technical_caveat"))
        st.dataframe(pd.DataFrame(data["technical"])[["model_id","method","tn","fp","fn","tp",
                       "sensitivity","specificity","precision","f1"]],hide_index=True)


def reports(t):
    figures = sorted((OUT/"figures").glob("FIG*.png"))
    if figures:
        figure = st.selectbox(t("p6_figures"),figures,format_func=lambda p:p.stem.replace("_"," "),
                              key="p6_figures")
        st.image(figure.read_bytes())
        svg = figure.with_suffix(".svg")
        st.download_button("SVG",svg.read_bytes(),svg.name,mime="image/svg+xml",key="p6_svg")
    proposal = OUT/"MODEL_OPTIMIZATION_ASSESSMENT.json"
    if proposal.is_file():
        st.subheader(t("p6_proposals"))
        st.caption(t("p6_draft"))
        data = read_json(proposal)
        for tab,options in zip(st.tabs(["Random Forest","XGBoost","Class weights"]),
                               [data["search"]["rf"],data["search"]["xgb"],data["class_weight"]],strict=True):
            with tab:
                if "planned_trials" in options:
                    st.dataframe(pd.json_normalize(options["planned_trials"]).rename(
                        columns=lambda name:name.removeprefix("parameters.")),hide_index=True,height=270)
                else:
                    st.json(options,expanded=False)
