"""Train-only association, attribution and experiment evidence in the workbench."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from .partition import read_json
from .phase07c_data import LOCK, OUT
from .phase07c_engine import adjust, start, status

SCOPE = "Development Research Analysis"
NAMES = {"lr":"Logistic Regression","rf":"Random Forest","xgb":"XGBoost"}
TABLES = OUT/"tables"


def active():
    return LOCK.is_file()


def ready():
    return (OUT/"CLINICAL_EVIDENCE_MATRIX.csv").is_file()


def csv(path):
    return pd.read_csv(path,keep_default_na=False,na_values=[""])


def waiting():
    if not ready():
        st.info("The locked Phase 7C analysis is processing. See Experiment Management for checkpoints.")
        return True
    return False


def image(stem, key):
    files = sorted((OUT/"figures").glob(stem+".png"))
    if files:
        st.image(str(files[0]))
        svg = files[0].with_suffix(".svg")
        st.download_button("Download SVG",svg.read_bytes(),svg.name,mime="image/svg+xml",key=key)


def statistics():
    if waiting():
        return
    detail,univariate,multivariable,nonlinear = st.tabs(
        ["Outcome-stratified Table 2","Unadjusted OR","Adjusted OR","Nonlinear association"])
    with detail:
        values = csv(OUT/"TABLE_2_OUTCOME_STRATIFIED.csv")
        var = st.selectbox("Table 2 variable",values.variable.unique(),key="p7c_table2")
        st.dataframe(values.loc[values.variable.eq(var)],hide_index=True)
        path = OUT/"TABLE_2_OUTCOME_STRATIFIED.csv"
        st.download_button("Download Table 2 CSV",path.read_bytes(),path.name,mime="text/csv",key="p7c_stat_csv")
    with univariate:
        values = csv(OUT/"UNIVARIABLE_OR_RESULTS.csv")
        st.dataframe(values,hide_index=True,height=320)
        image("FIG03_*","p7c_unadj_fig")
    with multivariable:
        values = csv(OUT/"MULTIVARIABLE_OR_RESULTS.csv")
        model = st.selectbox("Adjustment model",values.model.unique(),index=len(values.model.unique())-1,key="p7c_adj")
        st.dataframe(values.loc[values.model.eq(model)],hide_index=True,height=320)
        st.caption("Odds ratios use patient-cluster robust 95% intervals. FDR values apply within prespecified families.")
        image("FIG04_*","p7c_adj_fig")
    with nonlinear:
        values = csv(TABLES/"NONLINEAR_OR_RESULTS.csv")
        st.dataframe(values,hide_index=True,height=290)
        image("FIG05_*","p7c_nonlin_fig")


def cases_plot(case):
    parts = [*case["contributions"],{"name":"Other contributions","value":case["other"]}]
    figure = go.Figure(go.Waterfall(orientation="h",x=[r["value"] for r in parts],y=[r["name"] for r in parts],
                       base=case["expected"],measure=["relative"]*len(parts)))
    figure.update_layout(xaxis_title=case["output_space"].replace("_"," "),yaxis_autorange="reversed")
    return figure


def explanations():
    if waiting():
        return
    family = st.selectbox("Reference model",NAMES,format_func=NAMES.get,key="p7c_reference_model")
    document = read_json(OUT/"SHAP_ADDITIVITY_VALIDATION.json")
    definition = document["definitions"][family]
    rows = [x for x in document["batches"] if x["family"]==family]
    worst = max(x["errors"]["probability_max"] for x in rows)
    st.caption(f"Positive class 1 · {definition['output'].replace('_',' ')} · probability reconstruction verified "
               f"on {len(rows)} batches · maximum absolute difference {worst:.3g}")
    overall,direction,stability,individual = st.tabs(["Global SHAP and beeswarm","Dependence and patterns",
                                                      "Fold and model agreement","Individual waterfall"])
    with overall:
        values = csv(OUT/"SHAP_GLOBAL_IMPORTANCE.csv")
        level = st.radio("Attribution level",["original","encoded","clinical_group"],horizontal=True,key="p7c_level")
        result = values.loc[values.family.eq(family)&values.level.eq(level)].head(20)
        st.dataframe(result,hide_index=True,height=300)
        image({"lr":"FIG07_*","rf":"FIG08_*","xgb":"FIG09_*"}[family],"p7c_importance_svg")
        image("FIG10_*" if family=="xgb" else f"SUPP_{family}_*","p7c_beeswarm_svg")
    with direction:
        patterns = csv(TABLES/"DEPENDENCE_PATTERNS.csv")
        var = st.selectbox("Clinical variable",patterns.name.unique(),key="p7c_dependence")
        points = patterns.loc[patterns.family.eq(family)&patterns.name.eq(var)]
        st.plotly_chart(px.bar(points,x="level",y="median",hover_data=["n","train_n","observed_train_rate"],
            labels={"median":"Median signed contribution","level":"Recorded category or count band"}),key="p7c_dep_chart")
        st.dataframe(points,hide_index=True)
        image("FIG12_*","p7c_interaction_svg")
    with stability:
        values = csv(OUT/"SHAP_FOLD_STABILITY.csv")
        st.dataframe(values.loc[values.family.eq(family)],hide_index=True,height=300)
        st.dataframe(csv(TABLES/"SHAP_RANK_AGREEMENT.csv"),hide_index=True,height=280)
    with individual:
        cases = [c for c in read_json(OUT/"INDIVIDUAL_EXPLANATIONS.json")["cases"] if c["family"]==family]
        selected=st.selectbox("Prespecified research example",cases,format_func=lambda r:r["case"],key="p7c_case")
        one,two = st.columns(2)
        one.metric("Predicted probability",f"{selected['probability']:.2%}")
        two.metric("Recorded early readmission","Yes" if selected["outcome"] else "No")
        st.caption(f"Fold baseline {selected['expected']:.4f} in {selected['output_space'].replace('_',' ')}")
        st.dataframe([selected["summary"]],hide_index=True)
        st.plotly_chart(cases_plot(selected),key="p7c_waterfall")


def association():
    if waiting():
        return
    evidence=csv(OUT/"CLINICAL_EVIDENCE_MATRIX.csv")
    var = st.selectbox("Find a clinical variable",evidence.variable.tolist(),key="p7c_variable")
    row=evidence.loc[evidence.variable.eq(var)].iloc[0]
    st.markdown(str(row.clinical_interpretation))
    st.caption(row.potential_confounding)
    counts,orr,predictive,ablation=st.tabs(["Observed data","Odds ratios","Prediction contribution","Group ablation"])
    with counts:
        sub=csv(OUT/"TABLE_2_OUTCOME_STRATIFIED.csv")
        observed = sub.loc[sub.variable.eq(var)]
        st.dataframe(observed,hide_index=True)
        if not observed.level.eq("count").all():
            pivot = observed.pivot(index="level",columns="early",values="n").rename(columns={0:"No recorded early event",1:"Early event"})
            pivot["Recorded event rate"] = pivot["Early event"]/pivot.sum(axis=1)
            st.dataframe(pivot.reset_index(),hide_index=True)
        else:
            groups = csv(TABLES/"NONLINEAR_AND_LAB_COUNTS.csv")
            if var in groups.variable.values:
                st.dataframe(groups.loc[groups.variable.eq(var),["level","n","events","event_rate"]],hide_index=True)
    with orr:
        for name in ("UNIVARIABLE_OR_RESULTS.csv","MULTIVARIABLE_OR_RESULTS.csv"):
            sub=csv(OUT/name)
            st.dataframe(sub.loc[sub.variable.eq(var)],hide_index=True,height=250)
        if var in ("A1Cresult","max_glu_serum"):
            sub=csv(TABLES/"LABORATORY_OR_RESULTS.csv")
            st.dataframe(sub.loc[sub.variable.eq(var)],hide_index=True)
    with predictive:
        shap=csv(OUT/"SHAP_GLOBAL_IMPORTANCE.csv")
        perm=csv(OUT/"GROUPED_PERMUTATION_IMPORTANCE.csv")
        st.dataframe(shap.loc[shap.name.eq(var)&shap.level.eq("original")],hide_index=True)
        st.dataframe(perm.loc[perm.name.eq(var)&perm.kind.eq("variable")],hide_index=True)
    with ablation:
        group=row.group
        claims=csv(OUT/"PAIRED_BOOTSTRAP_RESULTS.csv")
        st.dataframe(claims.loc[claims.left.eq(f"ADD_{group}")|claims.right.eq(f"DROP_{group}")],hide_index=True)
        st.caption("Group ablation measures model performance after retraining on the remaining information.")


def experiment_action(action, run=None):
    try:
        if action=="start":
            start()
        else:
            adjust(run,action)
    except (OSError,ValueError,RuntimeError) as error:
        st.session_state["p7c_error"] = str(error)


def experiment():
    st.subheader("Phase 7C checkpoints")
    row,tasks,attempts = status()
    if not row:
        st.button("Start locked research plan",on_click=experiment_action,args=("start",),key="p7c_start")
        return
    done=sum(t["state"]=="Completed" for t in tasks)
    st.progress(done/len(tasks),text=f"{done}/{len(tasks)} completed")
    by_kind=[{"Task":kind,"Completed":sum(r["state"]=="Completed" and r["kind"]==kind for r in tasks),
               "Planned":sum(r["kind"]==kind for r in tasks)} for kind in
              ("association","shap","permutation","ablation","aggregate")]
    st.dataframe(by_kind,hide_index=True)
    st.caption(f"Attempts {len(attempts)} · {row['control']} · CPU · sha256 {row['config_hash']}")
    st.dataframe([{"Task":t["kind"],"Reference":t["trial"],"Fold":t["fold"],"Batch":t["batch"],
                   "State":t["state"],"Details":t["reason"]} for t in tasks],hide_index=True,height=240)
    complete=done==len(tasks)
    usable=not complete and row["control"]!="cancelled"
    running=any(t["state"]=="Running" for t in tasks)
    columns=st.columns(4)
    for col,(label,action,enabled) in zip(columns[:3],
            (("Pause","pause",usable and row["control"]=="active"),("Cancel","cancel",usable),
             ("Resume","resume",usable and not running)),strict=True):
        col.button(label,disabled=not enabled,on_click=experiment_action,args=(action,row["id"]),key=f"p7c_{action}")
    columns[3].button("Refresh",key="p7c_refresh")
    if "p7c_error" in st.session_state:
        st.error(st.session_state.pop("p7c_error"))


def reports():
    figures=sorted((OUT/"figures").glob("*.png"))
    if figures:
        selection=st.selectbox("Phase 7C scientific figures",figures,format_func=lambda p:p.stem.replace("_"," "),
                               key="p7c_figure")
        image(selection.stem,"p7c_report_svg")
