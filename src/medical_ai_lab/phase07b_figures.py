"""Twelve scientific figures from complete nested Train results."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

LABEL = {"A_XGB":"A · XGB local","B_LR":"B · LR weights","B_XGB":"B · XGB weights",
         "C_LR":"C · LR features","C_XGB":"C · XGB features","REF_LR":"LR reference",
         "REF_RF":"RF reference","REF_XGB":"XGB reference"}
COLORS = ["#3e467f","#0e747c","#514d95","#2d8b8e","#7860a5","#5e6c76","#905431","#383f60"]
SCOPE = "Nested development CV · frozen Train patients · Baseline 001"


def draw_all(path,inner,pooled_pred,study,runtime,missing,tables):
    path.mkdir(parents=True,exist_ok=True)
    folds = pd.DataFrame(study["folds"])
    pooled = study["pooled"]
    names = list(pooled)
    by_color = dict(zip(names,COLORS,strict=True))
    display = [LABEL[key] for key in names]
    nested = inner.sort_values(["arm","outer","inner","candidate"])

    def make(title,scope=SCOPE,size=(10.4,5.3),n=1,left=.12):
        f,axes = plt.subplots(1,n,figsize=size,squeeze=False)
        f.subplots_adjust(left=left,right=.965,bottom=.23,top=.78,wspace=.37)
        f.text(.045,.97,title,va="top",fontsize=18,weight="bold",color="#192e49")
        f.text(.045,.88,scope,va="top",fontsize=10,color="#526780")
        return f,axes[0]

    def save(fig,index,slug):
        for ext in ("png","svg"):
            fig.savefig(path/f"FIG{index:02d}_{slug}.{ext}",dpi=190,bbox_inches="tight",pad_inches=.2)
        plt.close(fig)

    def style(ax,y,x=""):
        ax.set(xlabel=x,ylabel=y)
        ax.grid(axis="y",alpha=.25)
        ax.set_axisbelow(True)

    def xticks(ax):
        ax.set_xticks(np.arange(len(names)),display,rotation=30,ha="right")

    with plt.rc_context({"font.family":"DejaVu Sans","axes.spines.right":False,"axes.spines.top":False,
                         "svg.fonttype":"none","axes.labelcolor":"#27394e"}):
        fig,axs=make("Nested Cross-Validation Workflow","split_v1 · 63,303 Train encounters · 45,249 patients",size=(11,4.6))
        ax=axs[0]
        ax.axis("off")
        nodes=[(.12,.7,"Frozen Train\n5 outer patient folds"),(.43,.7,"Outer training only\n3 patient-grouped inner folds\nFit each inner transformer"),
               (.77,.7,"Choose by inner AP\nRefit on outer training"),(.77,.24,"Predict outer-held patients\nOne OOF score per encounter"),
               (.12,.24,"Validation: archived aggregates\nTest: sealed")]
        for x,y,label in nodes:
            ax.text(x,y,label,ha="center",va="center",transform=ax.transAxes,
                    bbox={"boxstyle":"round,pad=.6","facecolor":"#edf3f4","edgecolor":"#8eabb2"})
        for i,j in ((.24,.29),(.59,.65)):
            ax.annotate("",(j,.7),(i,.7),xycoords="axes fraction",arrowprops={"arrowstyle":"->","color":"#176f79"})
        ax.annotate("",(.77,.38),(.77,.55),xycoords="axes fraction",arrowprops={"arrowstyle":"->","color":"#176f79"})
        save(fig,1,"nested_cv_workflow")

        fig,axs=make("XGBoost Local Hyperparameter Search","Inner CV within each of the five outer training subsets")
        ax=axs[0]
        local=nested[nested.arm.eq("A_XGB")].groupby(["outer","candidate"]).metrics_ap.mean().unstack()
        for outer,row in local.iterrows():
            ax.plot(row.index,row,"o-",lw=1.1,ms=4,label=f"Outer {outer}")
        choices={item["outer"]:item["choice"]["id"] for item in study["choices"] if item["arm"]=="A_XGB"}
        for i,selected in choices.items():
            ax.scatter(selected,local.loc[i,selected],s=78,facecolor="none",edgecolors="#27394e",linewidth=1)
        ax.legend(frameon=False,ncol=5,fontsize=8)
        style(ax,"Inner mean average precision","A0 is the frozen Phase 5 reference; rings mark selections")
        save(fig,2,"xgb_local_search")

        fig,axes=make("Class Weight Sensitivity Analysis","Inner held-out predictions · original features · fixed base parameters",
                      size=(12,5.1),n=2)
        for arm,ax in zip(("B_LR","B_XGB"),axes,strict=True):
            weight=nested[nested.arm.eq(arm)].groupby(["outer","weight"]).metrics_ap.mean().unstack()
            for _,item in weight.iterrows():
                ax.plot(item.index,item,"o-",color=by_color[arm],alpha=.33,lw=1)
            ax.plot(weight.columns,weight.mean(),"o-",color=by_color[arm],lw=2,label="Mean across outer subsets")
            ax.set_xticks(weight.columns)
            ax.set_title(LABEL[arm],loc="left",fontsize=11)
            ax.legend(frameon=False,fontsize=8)
            style(ax,"Mean inner AP","Positive class weight")
        save(fig,3,"class_weight_sensitivity")

        fig,axes=make("Feature Engineering Comparison","Inner held-out predictions · F0 original, F1 counts, F2 interactions",
                      size=(12,5.1),n=2)
        for arm,ax in zip(("C_LR","C_XGB"),axes,strict=True):
            feature=nested[nested.arm.eq(arm)].groupby(["outer","candidate"]).metrics_ap.mean().unstack()
            for _,item in feature.iterrows():
                ax.plot(item.index,item,"o-",color=by_color[arm],alpha=.32,lw=1)
            ax.plot(feature.columns,feature.mean(),"o-",color=by_color[arm],lw=2)
            ax.set_title(LABEL[arm],loc="left",fontsize=11)
            style(ax,"Mean inner AP","Candidate feature schema")
        save(fig,4,"feature_engineering")

        for j,metric,title in [(5,"ap","Outer Fold AP Comparison"),(6,"auroc","Outer Fold AUROC Comparison")]:
            fig,axs=make(title)
            ax=axs[0]
            for i,key in enumerate(names):
                values=[r[metric] for r in folds.loc[folds.arm.eq(key),"metrics"]]
                ax.scatter(i+np.linspace(-.14,.14,len(values)),values,color=by_color[key],s=24)
                ax.hlines(np.mean(values),i-.23,i+.23,color=by_color[key],lw=2)
            xticks(ax)
            style(ax,"Average precision" if metric=="ap" else "AUROC","Points are outer folds; lines show arithmetic means")
            save(fig,j,f"outer_{metric}")

        fig,axs=make("Precision-Recall Trade-off",SCOPE+" · pooled outer held-out predictions")
        ax=axs[0]
        curves=[]
        prevalence = pooled_pred.loc[pooled_pred.arm.eq(names[0]),"label"].mean()
        ax.axhline(prevalence,ls="--",color="#98a4b0",label=f"Event rate {prevalence:.2%}")
        for key in names:
            item = pooled_pred.loc[pooled_pred.arm.eq(key)]
            prec,rec,_ = precision_recall_curve(item.label,item.probability)
            ax.step(rec[::-1],prec[::-1],where="pre",lw=1.35,color=by_color[key],label=LABEL[key])
            curves.append(pd.DataFrame({"arm":key,"recall":rec,"precision":prec}))
        pd.concat(curves,ignore_index=True).to_csv(tables/"PRECISION_RECALL_CURVES.csv",index=False)
        ax.legend(frameon=False,fontsize=8,ncols=2)
        style(ax,"Precision","Recall")
        save(fig,7,"precision_recall_tradeoff")

        fig,axs=make("Sensitivity and Specificity Comparison",SCOPE+" · 0.50 technical reference",
                      size=(11.8,5.6),n=2,left=.22)
        x=np.arange(len(names))
        rows=[next(row for row in pooled[key]["thresholds"] if row["threshold"]==.5) for key in names]
        for ax,key in zip(axs,("sensitivity","specificity"),strict=True):
            values=[row[key] for row in rows]
            ax.scatter(values,x,color=COLORS,s=30,zorder=2)
            ax.set_yticks(x,display if key=="sensitivity" else [""]*len(display))
            ax.invert_yaxis()
            ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=2 if key=="specificity" else 1))
            if key=="sensitivity":
                ax.set_xlim(0,max(values)+.003)
            else:
                ax.set_xlim(min(values)-.0005,1.0001)
                ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            style(ax,"",key.title())
        save(fig,8,"sensitivity_specificity")

        fig,axs=make("Brier Score Comparison",SCOPE+" · pooled outer probabilities")
        ax=axs[0]
        values=[pooled[a]["pooled"]["brier"] for a in names]
        bars=ax.bar(x,values,color=COLORS,width=.65)
        ax.bar_label(bars,fmt="%.5f",fontsize=8,padding=3)
        ax.set_ylim(0,max(values)*1.19)
        xticks(ax)
        style(ax,"Brier score · lower is better")
        save(fig,9,"brier_comparison")

        fig,axs=make("Model Optimization Runtime","Estimator fit time across the complete nested plan")
        ax=axs[0]
        durations={(r["arm"],r["kind"]):r["fit_seconds"] for r in runtime["by_arm"]}
        inner_time=[durations.get((a,"inner_fit"),0) for a in names]
        outer_time=[durations[a,"outer_fit"] for a in names]
        ax.bar(x,inner_time,.64,color="#287f8b",label="Inner fits")
        ax.bar(x,outer_time,.64,bottom=inner_time,color="#66559a",label="Outer fits")
        xticks(ax)
        ax.legend(frameon=False)
        style(ax,"Fit seconds")
        save(fig,10,"optimization_runtime")

        fig,axes=make("Missingness Pattern Analysis","Train · recorded measurement categories",
                      size=(11.5,5.1),n=2)
        lab = pd.DataFrame(missing["counts"])
        labels=["Unmeasured","Normal","Abnormal"]
        for ax,key in zip(axes,("A1Cresult","max_glu_serum"),strict=True):
            frame=lab.loc[lab.lab.eq(key)].set_index("measurement").reindex(labels)
            radius=np.arange(3)
            ax.bar(radius-.17,100*frame.share,.34,color="#176d79",label="Share of encounters")
            ax.bar(radius+.17,100*frame.rate,.34,color="#9b5932",label="Observed event rate")
            ax.set_xticks(radius,labels)
            ax.set_title("HbA1c" if key=="A1Cresult" else "Serum glucose",loc="left",fontsize=11)
            style(ax,"Percent")
        axes[1].legend(frameon=False,fontsize=8)
        save(fig,11,"missingness_patterns")

        fig,axs=make("Paired Bootstrap AP Difference",SCOPE+" · 2,000 patient-cluster draws · conditional 95% intervals",
                     size=(11.2,5.7),left=.33)
        ax=axs[0]
        points = [item for item in study["intervals"] if item["metric"]=="ap" and item["reference"]]
        pos=np.arange(len(points))
        values=np.array([i["value"] for i in points])
        lower=np.array([i["lower_95"] for i in points])
        upper=np.array([i["upper_95"] for i in points])
        ax.hlines(pos,lower,upper,color="#176d79",lw=1.7)
        ax.scatter(values,pos,color="#176d79",s=35)
        ax.axvline(0,ls="--",color="#8c9aab")
        ax.set_yticks(pos,[f"{LABEL[r['arm']]} vs {LABEL[r['reference']]}" for r in points])
        ax.invert_yaxis()
        style(ax,"","Pooled outer AP difference")
        save(fig,12,"paired_bootstrap_ap_difference")
