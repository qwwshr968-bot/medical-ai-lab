"""Generate 15 scientific figures from de-identified development aggregates."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .phase04_data import DUMMY, LR
from .phase05_data import RF, XGB

MODELS = [DUMMY, LR, RF, XGB]
LABELS = ["Dummy prior","L2 Logistic","Random Forest","XGBoost"]
COLORS = ["#737680","#096b76","#9b4d28","#424493"]
COLOR = dict(zip(MODELS,COLORS,strict=True))
CV_SCOPE = "Train · split_v1 · five fixed patient-grouped folds"
VAL_SCOPE = "Development Validation · split_v1 · 13,557 encounters"


def draw_all(path, comparison, folds, searches, evaluation):
    path.mkdir(parents=True, exist_ok=True)

    def start(title, scope, shape=(1,1)):
        fig, axes = plt.subplots(*shape, figsize=(9,5.3))
        fig.subplots_adjust(left=.13, right=.96, bottom=.15, top=.78, wspace=.37)
        fig.text(.055,.965,title,va="top",fontsize=17,color="#182e47",weight="bold")
        fig.text(.055,.885,scope,va="top",fontsize=10,color="#536781")
        return fig,axes

    def save(fig, index, slug):
        for extension in ("png","svg"):
            fig.savefig(path / f"FIG{index:02d}_{slug}.{extension}",dpi=200,bbox_inches="tight",pad_inches=.2)
        plt.close(fig)

    def grid(ax, ylabel, xlabel=""):
        ax.set(xlabel=xlabel,ylabel=ylabel)
        ax.grid(axis="y",alpha=.25)
        ax.set_axisbelow(True)

    def bars(ax, values, label, fmt="%.4f", log=False):
        shown = ax.bar(LABELS,values,color=COLORS,width=.58)
        if log:
            ax.set_yscale("log")
            ax.set_ylim(min(values)*.7,max(values)*3)
        else:
            ax.set_ylim(0,max(values)*1.20)
        ax.bar_label(shown,fmt=fmt,padding=4,fontsize=9)
        grid(ax,label)

    with plt.rc_context({"font.family":"DejaVu Sans","axes.spines.right":False,"axes.spines.top":False,
                         "svg.fonttype":"none","axes.labelcolor":"#233345"}):
        fig,ax = start("Ensemble Model Development Workflow","Baseline 001 · cohort_v1 · shared predictors")
        ax.axis("off")
        nodes = [(.12,.64,"Train\n63,303 encounters"),(.40,.64,"24 RF + 24 XGB\n5 patient folds each"),
                 (.72,.64,"Freeze both winners\nfrom Train mean AP"),(.72,.20,"Fit both on all Train\nEvaluate four models on Validation"),
                 (.12,.20,"Sealed Test\nIntegrity only")]
        for x,y,text in nodes:
            ax.text(x,y,text,ha="center",va="center",transform=ax.transAxes,
                    bbox={"boxstyle":"round,pad=.6","facecolor":"#edf4f4","edgecolor":"#87a4ac"})
        for left,right in [(.23,.28),(.53,.60)]:
            ax.annotate("",(right,.64),(left,.64),xycoords="axes fraction",
                        arrowprops={"arrowstyle":"->","color":COLORS[1]})
        ax.annotate("",(.72,.34),(.72,.50),xycoords="axes fraction",arrowprops={"arrowstyle":"->","color":COLORS[1]})
        save(fig,1,"ensemble_workflow")

        for number, family, mid, title in [(2,"rf",RF,"Random Forest Hyperparameter Search"),
                                           (3,"xgb",XGB,"XGBoost Hyperparameter Search")]:
            data = searches[family]
            fig,ax = start(title,f"{CV_SCOPE} · {mid}")
            x = np.arange(24)
            ax.errorbar(x,data["mean_cv_ap"],yerr=data["sd_cv_ap"],color=COLOR[mid],alpha=.63,
                        fmt="o",capsize=2,label="Mean ± 1 fold SD (descriptive)")
            chosen = int(data["selected"].to_numpy().nonzero()[0][0])
            ax.scatter([chosen],[data.iloc[chosen].mean_cv_ap],marker="D",color="#b33236",s=65,
                       label=f"Selected {data.iloc[chosen].trial}",zorder=5)
            ax.set_xticks(np.arange(0,24,2),data.trial.iloc[::2],rotation=32)
            grid(ax,"Average precision","Frozen trial order")
            ax.legend(frameon=False,fontsize=9)
            save(fig,number,f"{family}_search")

        for index,metric,title in [(4,"ap","Cross-validation AP Distribution"),
                                   (5,"auroc","Cross-validation AUROC Distribution")]:
            fig,ax = start(title,CV_SCOPE + " · selected trials")
            for number,mid in enumerate(MODELS):
                values = folds.loc[folds.model_id.eq(mid),metric]
                ax.scatter(number+np.linspace(-.14,.14,5),values,color=COLOR[mid])
                ax.hlines(values.mean(),number-.23,number+.23,color=COLOR[mid],lw=2)
            ax.set_xticks(range(4),LABELS)
            grid(ax,"Average precision" if metric=="ap" else "AUROC")
            save(fig,index,f"cv_{metric}_distribution")

        for index,kind,x,y,title,metric in [(6,"roc","fpr","tpr","Validation ROC Curves","auroc"),
            (7,"pr","recall","precision","Validation Precision-Recall Curves","ap")]:
            fig,ax = start(title,VAL_SCOPE)
            if kind == "roc":
                ax.plot([0,1],[0,1],"--",color="#a6aeb9",label="No-information diagonal")
                grid(ax,"True positive rate","False positive rate")
            else:
                prevalence = evaluation["models"][0]["validation"]["event_rate"]
                ax.axhline(prevalence,ls="--",color="#a6aeb9",zorder=4,label=f"Event prevalence {prevalence:.2%}")
                grid(ax,"Precision","Recall")
            for result in evaluation["models"]:
                d = result["validation"]
                model = result["model_id"]
                caption = f"{model} · {d[metric]:.4f}"
                if kind == "pr":
                    # Precision at the right endpoint weights the AP recall increment.
                    ax.step(d[kind][x][::-1], d[kind][y][::-1], where="pre", color=COLOR[model],
                            lw=1.8, label=caption)
                else:
                    ax.plot(d[kind][x],d[kind][y],color=COLOR[model],lw=1.8,label=caption)
            ax.legend(frameon=False,fontsize=8)
            save(fig,index,f"validation_{kind}")

        for i,column,title,label in [(8,"validation_ap","Validation AP Comparison","Average precision"),
                                      (9,"validation_brier","Validation Brier Score Comparison","Brier score")]:
            fig,ax = start(title,VAL_SCOPE)
            bars(ax,comparison[column],label)
            save(fig,i,column)

        fig,ax = start("Validation Calibration Curves",VAL_SCOPE + " · raw model probabilities")
        all_bins = [bin_ for m in evaluation["models"] for bin_ in m["validation"]["reliability"]]
        limit = max(max(r["observed"],r["mean_predicted"]) for r in all_bins)*1.12
        ax.plot([0,limit],[0,limit],"--",color="#a6aeb9",label="Perfect calibration")
        for result in evaluation["models"]:
            bins = result["validation"]["reliability"]
            model = result["model_id"]
            ax.plot([b["mean_predicted"] for b in bins],[b["observed"] for b in bins],"o-",
                    color=COLOR[model],label=f"{model} ({len(bins)} bins)")
        grid(ax,"Observed event proportion","Mean predicted probability")
        ax.legend(frameon=False,fontsize=8)
        save(fig,10,"validation_calibration")

        fig,ax = start("Predicted Risk Distributions",VAL_SCOPE + " · uncalibrated probabilities")
        for result in evaluation["models"]:
            h = result["validation"]["risk_histogram"]
            model = result["model_id"]
            ax.stairs(np.asarray(h["counts"])/evaluation["counts"]["records"],h["edges"],
                      label=model,color=COLOR[model],lw=1.7)
        grid(ax,"Share of Validation encounters per bin","Predicted risk")
        ax.legend(frameon=False,fontsize=8)
        save(fig,11,"validation_risk_distribution")

        fig,axes = start("Model Training Runtime Comparison", "Full Train and total locked CV search · estimator fit time",(1,2))
        for ax,column,label in zip(axes,("full_train_fit_seconds","total_cv_fit_seconds"),
                                    ("Full Train fit seconds","All CV fit seconds"),strict=True):
            bars(ax,comparison[column],label,fmt="%.3g",log=True)
            ax.tick_params(axis="x",rotation=30,labelsize=8)
        save(fig,12,"training_runtime")

        fig,axes = start("Model Size and Inference Runtime","Final model bytes · single observed Validation inference pass",(1,2))
        bars(axes[0],comparison.model_bytes/2**10,"Final classifier KiB",fmt="%.3g",log=True)
        bars(axes[1],comparison.validation_prediction_seconds*1000,"Validation inference milliseconds",fmt="%.3g",log=True)
        for ax in axes:
            ax.tick_params(axis="x",rotation=30,labelsize=8)
        save(fig,13,"size_and_inference")

        fig,ax = start("Hyperparameter Search Runtime",CV_SCOPE + " · summed five-fold fit seconds per trial")
        for family,mid in [("rf",RF),("xgb",XGB)]:
            ax.plot(range(24),searches[family].fit_seconds,"o-",ms=3,lw=1,color=COLOR[mid],label=mid)
        ax.set_xticks(np.arange(0,24,2))
        grid(ax,"Estimator fit seconds","Frozen trial index")
        ax.legend(frameon=False)
        save(fig,14,"search_runtime")

        fig,ax = start("Ensemble Performance versus Logistic Regression",VAL_SCOPE + " · tree − L2 Logistic")
        metrics = ["AP","AUROC","Brier"]
        x = np.arange(len(metrics))
        for model,offset in [(RF,-.18),(XGB,.18)]:
            row = comparison.loc[comparison.model_id.eq(model)].iloc[0]
            values = [row[f"validation_{m.lower()}_delta_vs_lr"] for m in metrics]
            ax.bar(x+offset,values,width=.32,label=model,color=COLOR[model])
        ax.axhline(0,color="#8c929e",lw=1)
        ax.set_xticks(x,metrics)
        grid(ax,"Paired-sample point difference")
        ax.legend(frameon=False)
        save(fig,15,"ensemble_vs_lr")
