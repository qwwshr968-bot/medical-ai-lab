"""Ten figures using Phase 6 Validation aggregates only."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from .phase06_data import MODELS

NAMES = dict(zip(MODELS,("Dummy prior","L2 Logistic","Random Forest","XGBoost"),strict=True))
MODEL_COLOR = dict(zip(MODELS,("#6b7280","#176d79","#a45a29","#514a93"),strict=True))
METHOD_COLOR = {"original":"#717784","sigmoid":"#087e84","isotonic":"#554b95"}
LINETYPE = {"original":"-","sigmoid":"--","isotonic":":"}
SCOPE = "Development Validation · split_v1 · Baseline 001"


def draw_all(folder,result,cfg):
    folder.mkdir(parents=True,exist_ok=True)
    variants = {(r["model_id"],r["method"]):r for r in result["results"]}
    dca = pd.DataFrame(result["dca"])

    def start(title,subtitle=SCOPE,n=1,size=(9.5,5.2)):
        fig,axes = plt.subplots(1,n,figsize=size,squeeze=False)
        fig.subplots_adjust(left=.105,right=.965,bottom=.18,top=.79,wspace=.32)
        fig.text(.045,.97,title,va="top",fontsize=17,color="#17334d",weight="bold")
        fig.text(.045,.89,subtitle,va="top",fontsize=10,color="#4f6379")
        return fig,axes[0]

    def finish(fig,num,name):
        for extension in ("png","svg"):
            fig.savefig(folder/f"FIG{num:02d}_{name}.{extension}",dpi=180,bbox_inches="tight",pad_inches=.18)
        plt.close(fig)

    def style(ax,x,y):
        ax.set(xlabel=x,ylabel=y)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#8a9aaf",alpha=.24)

    def line(ax,item,label,color):
        bins = item["reliability"]
        ax.plot([v["mean_predicted"] for v in bins],[v["observed"] for v in bins],"o-",ms=4,color=color,
                label=label)

    def rel_scale(ax,items):
        largest = max(max(r["observed"],r["mean_predicted"]) for item in items for r in item["reliability"])
        cap = min(1,largest*1.13)
        ax.plot([0,cap],[0,cap],color="#8798a9",ls="--",lw=1)
        ax.set(xlim=(0,cap),ylim=(0,cap))
        style(ax,"Mean predicted probability","Observed rate")

    active = MODELS[1:]
    with plt.rc_context({"font.family":"DejaVu Sans","axes.spines.right":False,"axes.spines.top":False,
                         "svg.fonttype":"none","axes.labelcolor":"#203448"}):
        fig,axes = start("Original Calibration Curves")
        items = [variants[m,"original"] for m in MODELS]
        rel_scale(axes[0],items)
        for m,item in zip(MODELS,items,strict=True):
            line(axes[0],item,f"{NAMES[m]} ({item['effective_bins']} bins)",MODEL_COLOR[m])
        axes[0].legend(frameon=False,fontsize=9)
        finish(fig,1,"original_calibration_curves")

        for index,method in [(2,"sigmoid"),(3,"isotonic")]:
            fig,axes = start(f"{method.title()} Calibration Comparison",n=3,size=(13,4.7))
            for m,ax in zip(active,axes,strict=True):
                raw,item = variants[m,"original"],variants[m,method]
                rel_scale(ax,[raw,item])
                line(ax,raw,f"Original · {raw['effective_bins']} bins",METHOD_COLOR["original"])
                line(ax,item,f"{method.title()} · {item['effective_bins']} bins",METHOD_COLOR[method])
                ax.set_title(NAMES[m],fontsize=11,loc="left",pad=8)
                ax.legend(frameon=False,fontsize=8)
            finish(fig,index,f"{method}_comparison")

        fig,axes = start("Calibration Intercept and Slope",n=2,size=(11,5.1))
        for ax,metric,ideal in zip(axes,("intercept","slope"),(0,1),strict=True):
            ax.axhline(ideal,ls="--",color="#8798a9",lw=1,label="Ideal")
            for i,(method,color) in enumerate(METHOD_COLOR.items()):
                for j,m in enumerate(MODELS):
                    val = variants.get((m,method),{}).get(metric)
                    if val is not None:
                        ax.scatter(j+(i-1)*.18,val,color=color,s=42,
                                   label=method.title() if j==1 else None)
            ax.set_xticks(range(4),[NAMES[m] for m in MODELS],rotation=22,ha="right")
            style(ax,"",metric.title())
        axes[0].legend(frameon=False,fontsize=8)
        axes[1].text(.025,.02,"Dummy slope unavailable",transform=axes[1].transAxes,fontsize=8,color="#4f6379")
        finish(fig,4,"intercept_and_slope")

        for index,metric,title in [(5,"brier","Brier Score Comparison"),(6,"log_loss","Log Loss Comparison")]:
            fig,axes = start(title,SCOPE+" · lower is better")
            ax = axes[0]
            for offset,(method,color) in zip((-.24,0,.24),METHOD_COLOR.items(),strict=True):
                items = [(i,variants[m,method][metric]) for i,m in enumerate(MODELS) if (m,method) in variants]
                bar = ax.bar([i+offset for i,_ in items],[v for _,v in items],width=.23,color=color,
                             label=method.title())
                ax.bar_label(bar,fmt="%.5f",fontsize=8,padding=3)
            ax.set_ylim(0,max(item[metric] for item in variants.values())*1.2)
            ax.set_xticks(range(4),[NAMES[m] for m in MODELS])
            style(ax,"",title.removesuffix(" Comparison"))
            ax.legend(frameon=False,ncols=3)
            finish(fig,index,metric+"_comparison")

        fig,axes = start("Decision Curve Analysis",SCOPE+" · full exploratory grid · symmetric log y axis",
                         n=3,size=(14,5.1))
        for ax,method in zip(axes,METHOD_COLOR,strict=True):
            subset = dca[dca.method.eq(method)]
            references = subset.drop_duplicates("threshold")
            ax.plot(references.threshold,references.treat_all,color="#9e6c58",ls="--",lw=1.1,label="Treat all")
            ax.axhline(0,color="#728090",ls=":",lw=1.2,label="Treat none")
            for m,items in subset.groupby("model_id",sort=False):
                ax.plot(items.threshold,items.net_benefit,color=MODEL_COLOR[m],label=NAMES[m])
            ax.set_yscale("symlog",linthresh=.003)
            style(ax,"Exploratory threshold probability","Net benefit per encounter")
            ax.set_title(method.title(),loc="left",fontsize=11)
        axes[-1].legend(frameon=False,fontsize=8)
        finish(fig,7,"decision_curves_full")

        focus = dca.loc[dca.threshold.le(cfg["dca"]["focus_end_percent"]/100)]
        fig,axes = start("Net Benefit Comparison",SCOPE+" · exploratory zoom · calibration minus original",
                         n=3,size=(14,4.9))
        for ax,m in zip(axes,active,strict=True):
            wide = focus.loc[focus.model_id.eq(m)].pivot(index="threshold",columns="method",values="net_benefit")
            for method in ("sigmoid","isotonic"):
                ax.plot(wide.index,wide[method]-wide.original,color=METHOD_COLOR[method],label=method.title())
            ax.axhline(0,color="#8294a1",ls=":")
            ax.set_title(NAMES[m],loc="left",fontsize=11)
            style(ax,"Exploratory threshold probability","Change in net benefit")
        axes[-1].legend(frameon=False)
        finish(fig,8,"net_benefit_changes")

        fig,axes = start("Sensitivity and Specificity across Thresholds",SCOPE+" · 0.50 is a technical reference",
                         n=3,size=(14,5))
        for ax,m in zip(axes,active,strict=True):
            for method,items in dca.loc[dca.model_id.eq(m)].groupby("method",sort=False):
                ax.plot(items.threshold,items.sensitivity,color=METHOD_COLOR[method],lw=1.3)
                ax.plot(items.threshold,items.specificity,color=METHOD_COLOR[method],lw=1.3,ls="--")
            ax.axvline(cfg["reference_threshold"],color="#9ea7b0",ls=":")
            ax.set_title(NAMES[m],loc="left",fontsize=11)
            style(ax,"Probability threshold","Sensitivity or specificity")
        keys = [Line2D([0],[0],color=color,label=method.title()) for method,color in METHOD_COLOR.items()]
        keys += [Line2D([0],[0],color="#263548",ls=kind,label=label) for kind,label in
                 [("-","Sensitivity"),("--","Specificity")]]
        axes[-1].legend(handles=keys,frameon=False,fontsize=8,loc="center right")
        finish(fig,9,"sensitivity_specificity")

        fig,axes = start("Predicted Risk Distribution",SCOPE+" · fixed probability bin width 0.025",
                         n=4,size=(15,4.9))
        for ax,m in zip(axes,MODELS,strict=True):
            for method,color in METHOD_COLOR.items():
                if (m,method) in variants:
                    item = variants[m,method]
                    fractions = np.asarray(item["hist_count"])/result["validation_counts"]["records"]
                    ax.stairs(fractions,item["hist_edges"],color=color,ls=LINETYPE[method],label=method.title())
            ax.set_xlim(0,1)
            ax.set_title(NAMES[m],loc="left",fontsize=11)
            style(ax,"Predicted risk","Encounter proportion per bin")
        axes[-1].legend(frameon=False,fontsize=8)
        finish(fig,10,"predicted_risk_distribution")
