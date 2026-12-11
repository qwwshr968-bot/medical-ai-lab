"""Scientific figures from aggregated internal holdout evidence."""
import matplotlib
matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd

from .phase08_access import MODES, OUT


SCOPE="Internal Holdout Evaluation · Research Use Only · Baseline 001"
COLORS={"Dummy":"#697583","LR":"#25466c","RF":"#4d8369","XGBoost":"#784f9d","LR_Isotonic":"#a75926",
        "Treat all":"#788492","Treat none":"#3b434c"}
LABEL={"Dummy":"Dummy prior","LR":"Logistic Regression","RF":"Random Forest","XGBoost":"XGBoost","LR_Isotonic":"LR Isotonic"}
BLUE="#285a83"
TEAL="#228185"
INK="#19344d"


def draw(data):
    figures=OUT/"figures"
    tables=OUT/"tables"
    figures.mkdir(exist_ok=True)
    scores=data["scores"].set_index("model")
    boot=data["boot"]
    paired=data["paired"]
    fairness=data["fairness"]
    counts=data["counts"]
    cal=data["calibration"]
    comp=data["development"]
    device=data["inference"]["models"]

    def frame(title, subtitle=SCOPE, *, n=1, size=(11,5.7),left=.14):
        fig,axes=plt.subplots(1,n,figsize=size,squeeze=False)
        fig.subplots_adjust(left=left,right=.95,bottom=.18,top=.78,wspace=.34)
        fig.text(.04,.97,title,va="top",fontsize=19,color=INK,weight="bold")
        fig.text(.04,.89,subtitle,va="top",fontsize=10,color=BLUE)
        return fig,axes[0]

    def save(fig,index,slug):
        try:
            for suffix in ("png","svg"):
                fig.savefig(figures/f"FIG{index:02d}_{slug}.{suffix}",dpi=165,bbox_inches="tight",pad_inches=.20)
        finally:
            plt.close(fig)

    def style(ax,x,y="",grid="y"):
        ax.set(xlabel=x,ylabel=y)
        ax.set_axisbelow(True)
        ax.grid(axis=grid,color="#e1e8ee",linewidth=.8)

    def interval_plot(ax,table,aliases,xlabel,baseline=None):
        x=np.arange(len(table))
        if baseline is not None:
            ax.axhline(baseline,color="#9ba8b5",linestyle="--",linewidth=1)
        ax.vlines(x,table.lower_95,table.upper_95,color=TEAL,linewidth=1.7)
        ax.scatter(x,table.value,color=TEAL,zorder=3,s=30)
        ax.set_xticks(x,aliases,rotation=20,ha="right")
        style(ax,"",xlabel)

    with plt.rc_context({"font.family":"DejaVu Sans","svg.fonttype":"none","axes.spines.top":False,
                         "axes.spines.right":False,"axes.labelcolor":INK}):
        f,axs=frame("Final Model Lock and Holdout Evaluation Workflow",size=(12,4.6))
        ax=axs[0]
        ax.axis("off")
        nodes=[(.10,.62,"Frozen Train models\nand LR isotonic map"),(.37,.62,"Audit and lock\nplan, hashes and roles"),
               (.64,.62,"Authorized Test decode\nlocked transforms and inference"),
               (.88,.62,"Immutable probabilities\n13,514 encounters"),(.64,.19,"5,000 paired patient draws\nperformance, DCA and subgroups")]
        for x,y,text in nodes:
            ax.text(x,y,text,ha="center",va="center",transform=ax.transAxes,fontsize=9,
                    bbox={"boxstyle":"round,pad=.55","facecolor":"#edf5f8","edgecolor":"#adc2cb"})
        for xa,xb in ((.208,.26),(.476,.523),(.745,.778)):
            ax.annotate("",(xb,.62),(xa,.62),xycoords="axes fraction",arrowprops={"arrowstyle":"->","color":TEAL})
        ax.annotate("",(.64,.33),(.64,.46),xycoords="axes fraction",arrowprops={"arrowstyle":"->","color":TEAL})
        save(f,1,"workflow")

        for index,kind,x,y,title in ((2,"PR","recall","precision","Test Precision-Recall Curves"),
                                     (3,"ROC","fpr","tpr","Test ROC Curves")):
            f,ax=frame(title)
            ax=ax[0]
            for model in MODES:
                s=pd.read_csv(tables/f"{model}_{kind}.csv")
                if kind=="PR":
                    ax.step(s[x].iloc[::-1],s[y].iloc[::-1],where="pre",color=COLORS[model],label=LABEL[model],lw=1.45)
                else:
                    ax.plot(s[x],s[y],color=COLORS[model],label=LABEL[model],lw=1.45)
            ax.legend(frameon=False,fontsize=8)
            ax.set_xlim(0,1)
            ax.set_ylim(0,1.02)
            style(ax,"Recall" if kind=="PR" else "False positive rate","Precision" if kind=="PR" else "True positive rate")
            save(f,index,"precision_recall" if kind=="PR" else "roc")

        for i,m,title in ((4,"ap","Test AP with Patient-level Bootstrap Confidence Intervals"),
                            (5,"auroc","Test AUROC with Confidence Intervals")):
            f,ax=frame(title,SCOPE+" · fixed models · 5,000 patient-cluster draws")
            subset=boot.loc[boot.metric.eq(m)].set_index("model").loc[list(MODES)]
            interval_plot(ax[0],subset,[LABEL[k] for k in MODES],m.upper(),scores.loc["Dummy",m])
            save(f,i,f"{m}_intervals")

        f,ax=frame("Paired AP Differences",SCOPE+" · common draws · first comparison prespecified as primary")
        p=paired.loc[paired.metric.eq("ap")]
        x=np.arange(len(p))
        axis=ax[0]
        axis.hlines(x,p.lower_95,p.upper_95,color=TEAL,lw=1.7)
        axis.scatter(p.value,x,color=TEAL)
        axis.set_yticks(x,[f"{a.replace('_',' ')} minus {b.replace('_',' ')}" for a,b in zip(p.left,p.right)])
        axis.axvline(0,ls="--",color="#9ba8b5")
        axis.invert_yaxis()
        style(axis,"AP difference","",grid="x")
        save(f,6,"paired_ap")

        f,ax=frame("Calibration Curves",SCOPE+" · recorded events by unique probability quantile bins")
        axis=ax[0]
        bins=data["bins"]
        upper=max(bins.observed.max(),bins.mean_predicted.max())+.025
        axis.plot([0,upper],[0,upper],ls="--",color="#8c9ca7",label="Equal observed and predicted")
        for model in MODES:
            sub=bins.loc[bins.model.eq(model)]
            axis.plot(sub.mean_predicted,sub.observed,"o-",color=COLORS[model],label=LABEL[model],lw=1.3,ms=4)
        axis.legend(fontsize=8,frameon=False)
        axis.set_xlim(0,upper)
        axis.set_ylim(0,upper)
        style(axis,"Mean predicted probability","Observed event fraction")
        save(f,7,"calibration")

        f,axes=frame("Brier Score and Brier Skill Score",SCOPE+" · skill relative to locked Train-prior Dummy",
                     n=2,size=(12,5.7))
        points=np.arange(len(MODES))
        for ax,metric,name in zip(axes,("brier","brier_skill_vs_dummy"),("Brier loss","Brier skill"),strict=True):
            bars=ax.bar(points,scores.loc[list(MODES),metric],color=[COLORS[k] for k in MODES])
            ax.bar_label(bars,padding=3,fmt="%.4f",fontsize=8)
            ax.margins(y=.18)
            ax.set_xticks(points,[LABEL[k] for k in MODES],rotation=29,ha="right",fontsize=8)
            style(ax,"",name)
        save(f,8,"brier_skill")

        f,ax=frame("Decision Curve Analysis",SCOPE+" · fixed 1%–30% display range")
        axis=ax[0]
        dca=data["dca"].loc[data["dca"].threshold.le(.30)]
        for model,group in dca.groupby("model",sort=False):
            axis.plot(group.threshold,group.net_benefit,color=COLORS[model],label=LABEL[model],lw=1.45)
        base=dca.loc[dca.model.eq("LR")]
        axis.plot(base.threshold,base.treat_all,ls="--",color=COLORS["Treat all"],label="Treat all")
        axis.axhline(0,color=COLORS["Treat none"],ls=":",label="Treat none")
        axis.xaxis.set_major_formatter(PercentFormatter(1))
        axis.legend(ncol=2,frameon=False,fontsize=8)
        style(axis,"Exploratory threshold","Net benefit per encounter")
        save(f,9,"dca")

        f,axes=frame("Threshold-dependent Classification Performance",SCOPE+" · 50% technical reference",
                     size=(13,5.8),n=2)
        for ax,metric,label in zip(axes,("sensitivity","precision"),("Sensitivity","Precision"),strict=True):
            for model in MODES:
                r=data["thresholds"].loc[data["thresholds"].model.eq(model)]
                ax.plot(r.threshold,r[metric],"o-",lw=1.25,ms=4,color=COLORS[model],label=LABEL[model])
            ax.xaxis.set_major_formatter(PercentFormatter(1))
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            style(ax,"Fixed threshold",label)
        axes[0].legend(frameon=False,fontsize=7,ncol=2)
        save(f,10,"thresholds")

        f,ax=frame("Predicted Risk Distribution",SCOPE+" · binned encounter counts")
        for model in MODES:
            r=pd.read_csv(tables/f"{model}_RISK_DISTRIBUTION.csv")
            ax[0].stairs(r.n/scores.loc[model,"n"],np.r_[r.lo,r.hi.iloc[-1]],
                         color=COLORS[model],label=LABEL[model],lw=1.45)
        ax[0].legend(frameon=False,fontsize=8)
        ax[0].xaxis.set_major_formatter(PercentFormatter(1))
        ax[0].yaxis.set_major_formatter(PercentFormatter(1))
        style(ax[0],"Predicted probability","Encounters per risk bin")
        save(f,11,"risk_distribution")

        f,axs=frame("Performance across Development and Test Partitions",
                    SCOPE+" · independent denominators shown as distinct evaluation stages",n=2,size=(13,5.7))
        partition={"Phase 5 Development Validation":"Validation","Phase 6 Development Validation":"Validation",
                   "Phase 7B Fixed Outer OOF":"Train Outer OOF","Phase 8 Internal Holdout Test":"Internal Test"}
        for ax,metric in zip(axs,("ap","auroc"),strict=True):
            for model in MODES:
                r=comp.loc[comp.model.eq(model)].copy()
                r["stage"]=pd.Categorical(r.partition.map(partition),["Validation","Train Outer OOF","Internal Test"],ordered=True)
                r=r.sort_values("stage")
                ax.scatter(r.stage.cat.codes,r[metric],color=COLORS[model],label=LABEL[model],s=31)
            ax.set_xticks([0,1,2],["Validation","Train Outer OOF","Internal Test"],rotation=20)
            style(ax,"Separate recorded partitions",metric.upper())
        axs[1].legend(frameon=False,fontsize=8)
        save(f,12,"development_test")

        for index,factor,title in ((13,"age","Age Subgroup Performance"),(14,"sex","Sex Subgroup Performance"),
                                   (15,"race","Race Subgroup Performance")):
            f,ax=frame(title,SCOPE+" · points and marginal 95% intervals · counts include insufficient and empty groups",
                       size=(13,7),left=.29)
            axis=ax[0]
            q=counts.loc[counts.factor.eq(factor)].reset_index(drop=True)
            labels=[f"{r.subgroup}  (n={r.n:,}, events={r.events:,})" for r in q.itertuples()]
            axis.set_yticks(range(len(labels)),labels,fontsize=9)
            for m,offset in zip(("LR","RF","XGBoost","LR_Isotonic"),(-.24,-.08,.08,.24),strict=True):
                seen=False
                for row in q.itertuples():
                    item=fairness.loc[fairness.factor.eq(factor)&fairness.subgroup.eq(row.subgroup)&fairness.model.eq(m)&fairness.metric.eq("ap")]
                    if not item.empty:
                        r=item.iloc[0]
                        axis.hlines(row.Index+offset,r.lower_95,r.upper_95,color=COLORS[m],lw=1)
                        axis.scatter(r.value,row.Index+offset,color=COLORS[m],s=16,label=LABEL[m] if not seen else None)
                        seen=True
            for row in q.itertuples():
                if row.n:
                    axis.scatter(row.event_rate,row.Index,c="#82919b",marker="|",s=88)
                if not row.eligible:
                    axis.text(.98,row.Index,row.status,transform=axis.get_yaxis_transform(),ha="right",va="center",fontsize=8,color="#6b7881")
            if q.eligible.any():
                axis.legend(frameon=False,fontsize=8,ncol=2)
            axis.set_ylim(len(labels) - .5, -.5)
            style(axis,"Average precision · gray tick is subgroup event rate","",grid="x")
            save(f,index,f"{factor}_subgroup")

        f,ax=frame("Subgroup Calibration",SCOPE+" · calibration-in-the-large · eligible groups",size=(12,8),left=.25)
        axis=ax[0]
        shown=fairness.loc[fairness.metric.eq("calibration_in_the_large")&fairness.model.isin(["LR","XGBoost","LR_Isotonic"])]
        keys=shown[["factor","subgroup"]].drop_duplicates().apply(lambda r:f"{r.factor.title()} · {r.subgroup}",axis=1).tolist()
        for model,delta in zip(("LR","XGBoost","LR_Isotonic"),(-.23,0,.23),strict=True):
            m=shown.loc[shown.model.eq(model)].copy()
            pos=[keys.index(f"{r.factor.title()} · {r.subgroup}")+delta for r in m.itertuples()]
            axis.hlines(pos,m.lower_95,m.upper_95,color=COLORS[model])
            axis.scatter(m.value,pos,color=COLORS[model],s=21,label=LABEL[model])
        axis.set_yticks(range(len(keys)),keys,fontsize=9)
        axis.axvline(0,ls="--",c="#8c9ca7")
        axis.invert_yaxis()
        axis.legend(frameon=False,ncol=3,fontsize=8)
        style(axis,"Slope-one offset intercept and patient-bootstrap 95% CI","",grid="x")
        save(f,16,"subgroup_calibration")

        f,ax=frame("Prior Hospitalization and Observed Readmission Risk",
                   SCOPE+" · prior-year inpatient encounters · comparison with Train")
        r=data["replication"].loc[data["replication"].variable.eq("number_inpatient")&data["replication"].n.gt(0)]
        x=np.arange(len(r))
        ax[0].plot(x,r.train_observed_rate,"s--",label="Train observed",color=BLUE)
        ax[0].vlines(x,r.lower_95,r.upper_95,color=TEAL)
        ax[0].scatter(x,r.value,color=TEAL,label="Test observed and 95% CI")
        ax[0].set_xticks(x,[f"{v}\n(n={n:,})" for v,n in zip(r.level,r.n)])
        ax[0].yaxis.set_major_formatter(PercentFormatter(1))
        ax[0].legend(frameon=False,fontsize=9)
        style(ax[0],"Prior inpatient encounters","Observed early readmission fraction")
        save(f,17,"prior_inpatient")

        f,axes=frame("Predictive Performance and Computational Cost",
                     SCOPE+" · archived estimators · model-specific CPU/CUDA technical timings",size=(12,5.8),n=2)
        for m in MODES[:4]:
            point=scores.loc[m,"ap"]
            axes[0].scatter(device[m]["model_bytes"]/2**20,point,color=COLORS[m],s=46,label=LABEL[m])
            axes[1].scatter(device[m]["inference_seconds"],point,color=COLORS[m],s=46)
        for ax,x in zip(axes,("Estimator file size (MiB)","Prediction time (s)"),strict=True):
            ax.set_xscale("log")
            axis=ax
            axis.yaxis.set_major_locator(MaxNLocator(5))
            style(axis,x,"Test AP")
        axes[0].legend(frameon=False,fontsize=8,loc="lower right")
        save(f,18,"cost")
