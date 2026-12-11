"""Publication figures drawn only from Phase 7C evidence."""
import matplotlib
matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd

from .phase07c_data import FAMILIES, OUT, seed_for
from .phase07c_publish import shape_levels


BLUE = "#315b81"
TEAL = "#167f83"
ORANGE = "#a05330"
INK = "#193249"
SCOPE = "Development Research Analysis · Baseline 001 · frozen Train"
FAMILY = {"lr":"Logistic Regression","rf":"Random Forest","xgb":"XGBoost"}
GROUP_NAMES = {"A":"Demographics","B":"Prior utilization","C":"Index hospitalization","D":"Laboratory information","E":"Medication and treatment"}
LABELS = {"number_inpatient":"Prior inpatient encounters","number_outpatient":"Prior outpatient visits",
          "number_emergency":"Prior emergency visits","time_in_hospital":"Length of stay",
          "A1Cresult":"HbA1c result","max_glu_serum":"Serum glucose result",
          "num_lab_procedures":"Laboratory procedures","num_medications":"Medication count",
          "diabetesMed":"Diabetes medication recorded","medical_specialty":"Medical specialty",
          "admission_source_id":"Admission source","admission_type_id":"Admission type"}


def label(field):
    return LABELS.get(field,field.replace("_"," ").capitalize())


def draw(bundle):
    path = OUT/"figures"
    path.mkdir(exist_ok=True)
    tables = OUT/"tables"
    structure,global_table = bundle["structures"],bundle["importance"]
    status = structure["DEPENDENCE_PATTERNS"]
    table = pd.read_csv(OUT/"TABLE_2_OUTCOME_STRATIFIED.csv",keep_default_na=False)
    unadj = pd.read_csv(OUT/"UNIVARIABLE_OR_RESULTS.csv")
    adj = pd.read_csv(OUT/"MULTIVARIABLE_OR_RESULTS.csv")
    nonlinear = pd.read_csv(tables/"NONLINEAR_OR_RESULTS.csv")
    observed = pd.read_csv(tables/"NONLINEAR_AND_LAB_COUNTS.csv",keep_default_na=False)
    intervals = pd.read_csv(OUT/"PAIRED_BOOTSTRAP_RESULTS.csv")
    ablation = pd.read_csv(OUT/"FEATURE_GROUP_ABLATION_RESULTS.csv")
    clinical = bundle["integrated"]
    cases = bundle["cases"]
    data,locked = bundle["data"],bundle["locked"]
    rng = seed_for(42,5,1)
    def make(title, subtitle=SCOPE, size=(11,6), rows=1, cols=1):
        figure,axes = plt.subplots(rows,cols,figsize=size,squeeze=False)
        figure.subplots_adjust(top=.79,bottom=.17,left=.19,right=.96,wspace=.35,hspace=.48)
        figure.text(.045,.963,title,va="top",fontsize=19,weight="bold",color=INK)
        figure.text(.045,.895,subtitle,va="top",fontsize=10,color=BLUE)
        return figure,axes.ravel()
    def save(fig,index,slug):
        stem = f"FIG{index:02d}_{slug}" if isinstance(index,int) else f"SUPP_{index}_{slug}"
        for ext in ("png","svg"):
            fig.savefig(path/f"{stem}.{ext}",dpi=155,bbox_inches="tight",pad_inches=.19)
        plt.close(fig)
    def style(ax,x="",y="",axis="x"):
        ax.set(xlabel=x,ylabel=y)
        ax.grid(axis=axis,alpha=.20)
        ax.set_axisbelow(True)
    def forest(ax,rows,display):
        if rows.empty:
            ax.text(.5,.5,"No estimable prespecified contrasts",ha="center",transform=ax.transAxes)
            return
        pos=np.arange(len(rows))
        ax.hlines(pos,rows.lower_95,rows.upper_95,color=TEAL)
        ax.scatter(rows.odds_ratio,pos,s=27,color=TEAL)
        ax.axvline(1,ls="--",color=BLUE,alpha=.55)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.set_yticks(pos,display)
        ax.invert_yaxis()
        style(ax,"Odds ratio and patient-cluster 95% CI")
    with plt.rc_context({"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False,
                         "svg.fonttype":"none","axes.labelcolor":INK,"axes.titlecolor":INK}):
        f,ax=make("Clinical Association and Explainability Workflow",size=(11.5,4.8))
        axis=ax[0]
        axis.axis("off")
        nodes=[(.10,.55,"Frozen Train\n63,303 encounters"),(.42,.78,"Patient-clustered\nassociation models"),
               (.42,.53,"15 archived outer\nmodel references"),(.42,.28,"90 isolated ablation fits"),
               (.82,.78,"Clustered odds ratios"),(.82,.53,"SHAP and permutation"),
               (.82,.28,"Paired patient bootstrap")]
        for x,y,title in nodes:
            axis.text(x,y,title,ha="center",va="center",transform=axis.transAxes,
                      bbox={"boxstyle":"round,pad=.45","facecolor":"#eef4f8","edgecolor":"#a4bac8"})
        for y in (.78,.53,.28):
            axis.annotate("",(.30,y),(.20,.55),xycoords=axis.transAxes,arrowprops={"arrowstyle":"->","color":TEAL})
            axis.annotate("",(.69,y),(.57,y),xycoords=axis.transAxes,arrowprops={"arrowstyle":"->","color":TEAL})
        save(f,1,"workflow")

        f,ax=make("Clinical Characteristics by Readmission Outcome","Table 2 · observed differences in frozen Train")
        view = table.loc[table.variable.isin(["number_inpatient","number_emergency","number_outpatient",
                                             "time_in_hospital","num_lab_procedures","num_medications"])
                         & table.early.eq(1)]
        pos=np.arange(len(view))
        ax[0].barh(pos,pd.to_numeric(view.standardized_difference),color=TEAL)
        ax[0].set_yticks(pos,[label(j) for j in view.variable])
        ax[0].axvline(0,c=INK,lw=.7)
        style(ax[0],"Standardized difference · early minus no recorded early readmission")
        save(f,2,"outcome_table2")

        for index,src,title in ((3,unadj,"Unadjusted Odds Ratios"),(4,adj.loc[adj.model.eq("Model D")],
                    "Adjusted Odds Ratios with Cluster-robust Confidence Intervals")):
            fields=["number_inpatient","number_emergency","number_outpatient","time_in_hospital","num_medications",
                    "num_lab_procedures","age","A1Cresult","insulin"]
            levels={"age":{"[40-50)","[70-80)","[80-90)"},"A1Cresult":{">8","Norm"},"insulin":{"Up","Down"}}
            focus=src.loc[src.test.eq("contrast")&src.variable.isin(fields)]
            focus=focus.loc[[r.variable not in levels or r.level in levels[r.variable] for r in focus.itertuples()]]
            f,ax=make(title,"Frozen Train · prespecified count and selected category contrasts",size=(13,7.4))
            forest(ax[0],focus,[f"{label(r.variable)} · {r.level}" for r in focus.itertuples()])
            save(f,index,"unadjusted_or" if index==3 else "adjusted_or")

        f,axes=make("Prior Healthcare Utilization and Readmission Association",
                    "Observed event rates and adjusted odds ratios · reference is zero previous encounters",
                    size=(13,6.7),rows=2,cols=3)
        for k,name in enumerate(("number_inpatient","number_emergency","number_outpatient")):
            r=observed.loc[observed.variable.eq(name)].copy()
            r["order"]=r.level.map({"0":0,"1":1,"2":2,"3+":3})
            r=r.sort_values("order")
            axes[k].bar(r.level,r.event_rate,color=BLUE)
            axes[k].yaxis.set_major_formatter(PercentFormatter(1))
            axes[k].set_title(label(name))
            style(axes[k],"","Recorded event rate",axis="y")
            for j,row in enumerate(r.itertuples()):
                axes[k].text(j,row.event_rate,f"{row.n:,}",ha="center",va="bottom",fontsize=8)
            q=nonlinear.loc[nonlinear.variable.eq(name)&nonlinear.test.eq("contrast")]
            forest(axes[k+3],q,q.level)
        save(f,5,"prior_utilization")

        f,axes=make("Laboratory Measurement Status and Readmission",
                    "Observed early readmission fraction · categorical source results",size=(12,6),cols=2)
        for ax,name,order in zip(axes,("A1Cresult","max_glu_serum"),(["None","Norm",">7",">8"],["None","Norm",">200",">300"]),strict=True):
            sub=observed.loc[observed.variable.eq(name)].set_index("level").loc[order]
            b=ax.bar(["Unmeasured","Normal",*order[2:]],sub.event_rate,color=[BLUE,TEAL,TEAL,TEAL])
            ax.bar_label(b,labels=[f"{x:,}" for x in sub.n],padding=3,fontsize=8)
            ax.set_title(label(name))
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.set_ylim(0,.19)
            style(ax,"","Event rate",axis="y")
        save(f,6,"laboratory_status")

        for index,family in enumerate(FAMILIES,7):
            src=global_table.loc[global_table.family.eq(family)&global_table.level.eq("original")].head(15)
            f,ax=make(f"{FAMILY[family]} SHAP Importance",SCOPE+f" · output: {src.output_space.iloc[0].replace('_',' ')}",size=(11,7.5))
            ax[0].barh(np.arange(len(src)),src.mean_abs,color=TEAL)
            ax[0].set_yticks(np.arange(len(src)),[label(j) for j in src.name])
            ax[0].invert_yaxis()
            style(ax[0],"Mean absolute signed original-variable contribution")
            save(f,index,f"{family}_global_shap")
            index2=10 if family=="xgb" else family
            f,ax=make(f"{FAMILY[family]} SHAP Beeswarm",SCOPE+" · count colors scaled within each variable · categories in gray",
                       size=(11.5,7.2))
            ax=ax[0]
            ix=bundle["indices"][family]
            signed=bundle["raw"][family]
            variables=src.name.head(12).tolist()
            for j,name in enumerate(variables):
                v=signed[:,data.features.index(name)]
                slots=np.histogram_bin_edges(v,bins=40) if np.ptp(v)>0 else np.array([-.1,.1])
                bin_id=np.clip(np.digitize(v,slots)-1,0,len(slots)-2)
                jitter=np.zeros(len(v))
                for k in np.unique(bin_id):
                    group=np.flatnonzero(bin_id==k)
                    values=np.arange(len(group),dtype=float)
                    values=(values-(len(group)-1)/2)/max(1,len(group))
                    jitter[group]=rng.permutation(values)*.73
                if name in data.schema["numeric"]:
                    obs=data.base.iloc[ix][name].to_numpy()
                    lo,hi=np.nanquantile(obs,[.05,.95])
                    color=(np.clip(obs,lo,hi)-lo)/max(1.,hi-lo)
                    ax.scatter(v,j+jitter,s=4,c=color,cmap="coolwarm",vmin=0,vmax=1,alpha=.58,rasterized=True)
                else:
                    ax.scatter(v,j+jitter,s=4,c="#667786",alpha=.4,rasterized=True)
            ax.axvline(0,ls="--",lw=.9,c=BLUE)
            ax.set_yticks(np.arange(len(variables)),[label(n) for n in variables])
            ax.invert_yaxis()
            style(ax,"Signed contribution · "+src.output_space.iloc[0].replace("_"," "))
            colorbar=f.colorbar(ScalarMappable(norm=Normalize(0,1),cmap="coolwarm"),ax=ax,shrink=.64,ticks=[0,1])
            colorbar.set_ticklabels(["Lower count","Higher count"])
            save(f,index2,f"{family}_beeswarm")

        f,axes=make("SHAP Dependence Patterns","XGBoost native log-odds contributions on the shared outer sample",
                    size=(16,10),rows=2,cols=4)
        for ax,name in zip(axes,locked["explanation"]["dependence"],strict=True):
            sub=status.loc[status.family.eq("xgb")&status.name.eq(name)].copy()
            levels=shape_levels(data,locked,name)
            desired=list(dict.fromkeys(levels.tolist()))
            if name in locked["association"]["nonlinear"]:
                desired=locked["association"]["nonlinear"][name]["labels"]
            elif name=="num_medications":
                desired=["1–10","11–20","21–30","31+"]
            else:
                desired=sorted(desired)
            sub=sub.set_index("level").loc[[v for v in desired if v in set(sub.level)]]
            x=np.arange(len(sub))
            ax.vlines(x,sub.q25,sub.q75,color=TEAL)
            ax.plot(x,sub["median"],"o-",c=TEAL,ms=4,lw=1)
            ax.axhline(0,c=BLUE,lw=.7,ls="--")
            ax.set_xticks(x,[f"{ll}\n{n:,}" for ll,n in zip(sub.index,sub.n)],rotation=32,ha="right",fontsize=7)
            ax.set_title(label(name),fontsize=10)
            style(ax,"","Grouped SHAP",axis="y")
        save(f,11,"dependence")

        f,axes=make("Clinical Interaction Patterns","XGBoost descriptive stratified contribution means · strata with at least 20 encounters",
                    size=(13,8),rows=2,cols=2)
        for ax,(primary,secondary) in zip(axes,locked["explanation"]["interactions"],strict=True):
            tab=structure["INTERACTION_STRATA"]
            sel=tab.loc[tab.family.eq("xgb")&tab.primary.eq(primary)&tab.secondary.eq(secondary)&tab.n.ge(20)]
            piv=sel.pivot(index="level",columns="stratum",values="contribution")
            image=ax.imshow(piv,cmap="coolwarm",aspect="auto",vmin=-max(.05,np.nanmax(abs(piv.to_numpy()))),
                            vmax=max(.05,np.nanmax(abs(piv.to_numpy()))))
            ax.set_xticks(range(len(piv.columns)),piv.columns,rotation=45,ha="right",fontsize=8)
            ax.set_yticks(range(len(piv.index)),piv.index)
            ax.set(xlabel=label(secondary),ylabel=label(primary))
            f.colorbar(image,ax=ax,shrink=.74)
        save(f,12,"interaction_strata")

        f,axes=make("Cross-fold Feature Importance Stability","Ten pairwise fold comparisons per family · Spearman ranks",
                      size=(11.3,5.7))
        same=bundle["agreement"].loc[bundle["agreement"].kind.eq("within_family")]
        for pos,family in enumerate(FAMILIES):
            q=same.loc[same.family.eq(family),"spearman"]
            axes[0].scatter(pos+rng.uniform(-.08,.08,len(q)),q,color=TEAL)
            axes[0].hlines(q.median(),pos-.15,pos+.15,lw=2,color=BLUE)
        axes[0].set_xticks(range(len(FAMILIES)),[FAMILY[k] for k in FAMILIES])
        style(axes[0],"","Spearman rank correlation",axis="y")
        save(f,13,"fold_stability")

        f,ax=make("Cross-model Feature Ranking Agreement","Common outer records · original-variable Spearman rank comparisons")
        agree=bundle["agreement"].loc[bundle["agreement"].kind.eq("between_families")]
        bar=ax[0].barh(range(len(agree)),agree.spearman,color=TEAL)
        ax[0].bar_label(bar,fmt="%.2f",padding=3)
        ax[0].set_yticks(range(len(agree)),[f"{FAMILY[r.left]} vs {FAMILY[r.right]}" for r in agree.itertuples()])
        ax[0].set_xlim(-.1,1.06)
        style(ax[0],"Spearman rank correlation")
        save(f,14,"model_rank_agreement")

        f,axes=make("Grouped Permutation Importance","Common outer patients · five encounter permutations per variable or group",
                    size=(13,6.3),cols=3)
        for ax,family in zip(axes,FAMILIES,strict=True):
            sub=bundle["perm"].loc[bundle["perm"].family.eq(family)&bundle["perm"].kind.eq("group")]
            ax.barh(range(len(sub)),sub.ap_mean,xerr=sub.ap_std,color=TEAL)
            ax.set_yticks(range(len(sub)),[GROUP_NAMES[n[-1]] for n in sub.name],fontsize=8)
            ax.axvline(0,ls="--",c=BLUE)
            ax.set_title(FAMILY[family],fontsize=11)
            style(ax,"Mean AP loss ± fold SD")
        save(f,15,"grouped_permutation")

        f,axes=make("Incremental Clinical Feature Group Analysis","Held-out predictions · fixed LR and XGBoost parameters",size=(13,5.6),cols=2)
        for ax,family in zip(axes,("lr","xgb"),strict=True):
            sub=ablation.loc[ablation.family.eq(family)&ablation.design.str.startswith("ADD")].sort_values("design")
            ax.plot(range(5),sub.ap,"o-",color=TEAL)
            ax.set_xticks(range(5),["A","A+B","A+B+C","A+B+C+D","A+B+C+D+E"],rotation=20)
            ax.set_title(FAMILY[family])
            style(ax,"Cumulative features","Pooled outer AP",axis="y")
        save(f,16,"incremental")

        f,axes=make("Leave-One-Group-Out Ablation","Full minus reduced model · paired patient-cluster 95% interval",
                    size=(13,5.7),cols=2)
        for ax,family in zip(axes,("lr","xgb"),strict=True):
            sub=intervals.loc[intervals.family.eq(family)&intervals.metric.eq("ap")&intervals.right.str.startswith("DROP")]
            pos=np.arange(len(sub))
            ax.hlines(pos,sub.lower_95,sub.upper_95,colors=TEAL)
            ax.scatter(sub.value,pos,color=TEAL)
            ax.axvline(0,ls="--",color=BLUE)
            ax.set_yticks(pos,[GROUP_NAMES[n[-1]] for n in sub.right],fontsize=8)
            ax.set_title(FAMILY[family])
            style(ax,"Pooled AP difference")
        save(f,17,"group_ablation")

        f,axes=make("Individual Risk Explanation Waterfall","One prespecified high-risk example per family · each model retains its own scale",
                    size=(16,7),cols=3)
        f.subplots_adjust(wspace=.66)
        for ax,family in zip(axes,FAMILIES,strict=True):
            case=next(c for c in cases if c["family"]==family and c["risk_band"]=="high" and c["outcome"]==1)
            parts=case["contributions"]+[{"name":"Other contributions","value":case["other"]}]
            running=case["expected"]
            for y,r in enumerate(parts):
                v=r["value"]
                ax.barh(y,abs(v),left=min(running,running+v),color=ORANGE if v<0 else TEAL,height=.58)
                running+=v
            ax.axvline(case["expected"],ls="--",c=BLUE,lw=.9)
            ax.axvline(case["explained_output"],c=INK,lw=.9)
            ax.set_yticks(range(len(parts)),[label(r["name"]) for r in parts],fontsize=7)
            ax.invert_yaxis()
            ax.set_title(f"{case['case']} · p={case['probability']:.3f}",fontsize=10)
            style(ax,case["output_space"].replace("_"," "))
        save(f,18,"individual_waterfall")

        f,ax=make("Representative Prediction Error Analysis","Locked pooled-score deciles · illustrative outer encounters",size=(11.3,5.5))
        error=[c for c in cases if (c["risk_band"]=="high" and c["outcome"]==0) or (c["risk_band"]=="low" and c["outcome"]==1)]
        idx=np.arange(len(error))
        ax[0].bar(idx,[x["probability"] for x in error],color=[ORANGE if x["outcome"] else TEAL for x in error])
        ax[0].set_xticks(idx,[e["case"] for e in error],rotation=35,ha="right",fontsize=8)
        style(ax[0],"H0 = high-score no recorded event · L1 = low-score recorded event","Predicted probability",axis="y")
        save(f,19,"prediction_error")

        f,ax=make("Integrated Clinical Association and Predictive Contribution",
                   "Model D selected contrast per variable · XGBoost grouped SHAP rank")
        keep=clinical.loc[clinical.odds_ratio.notna()&clinical.xgb_shap_rank.le(20)]
        ax[0].scatter(keep.odds_ratio,keep.xgb_shap_rank,c=[TEAL if q<.05 else "#909ca5" for q in keep.adjusted_D_omnibus_fdr])
        ax[0].axvline(1,ls="--",c=BLUE)
        for r in keep.itertuples():
            ax[0].annotate(label(r.variable),(r.odds_ratio,r.xgb_shap_rank),xytext=(5,2),textcoords="offset points",fontsize=8)
        ax[0].invert_yaxis()
        style(ax[0],"Adjusted odds ratio of shown contrast","XGBoost SHAP rank")
        save(f,20,"clinical_evidence")
