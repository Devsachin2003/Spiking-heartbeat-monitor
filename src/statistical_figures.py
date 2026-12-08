"""Render report and supplementary figures from exported statistics."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, StrMethodFormatter
import numpy as np

MODELS = ("original_ann", "original_snn", "optimized_ann", "accuracy_snn", "efficiency_snn")
PRINCIPAL = MODELS[2:]
NAMES = dict(zip(MODELS, ("Original ANN", "Original SNN", "Optimized ANN", "Accuracy SNN", "Efficiency SNN")))
COLORS = dict(zip(MODELS, ("#0072B2", "#D55E00", "#00896B", "#AD4B86", "#BD7500")))
MARKERS = dict(zip(MODELS, ("o", "s", "D", "^", "P")))
STYLES = dict(zip(MODELS, ("-", "--", "-", "-.", ":")))
DEV, TEST = "#487D9A", "#CA6C33"
INK, GRID = "#22313D", "#DCE3E7"
GRAY = "#788995"
matplotlib.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": GRID, "axes.titleweight": "bold", "axes.spines.top": False,
    "axes.spines.right": False, "xtick.color": INK, "ytick.color": INK,
    "legend.frameon": False, "savefig.facecolor": "white",
    "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "phase10-5", "figure.dpi": 130,
})
LABELS = {"balanced_accuracy":"Balanced accuracy", "abnormal_recall":"Abnormal recall",
          "abnormal_f1":"Abnormal F1", "specificity":"Specificity"}
BEAT_TYPES = ("A", "L", "R", "V", "a", "Other")


def read(root, name):
    with (root/name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def figure(*args, title, **kwargs):
    fig, axes = plt.subplots(*args, layout="constrained", **kwargs)
    fig.suptitle(title, fontsize=15, fontweight="bold", ha="left", x=.035)
    return fig, axes


def ticks(ax, axis="x", limit=(0, 1)):
    if axis == "x":
        ax.set_xlim(*limit)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    else:
        ax.set_ylim(*limit)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=GRID, lw=.75)


def model_legend(fig):
    handles = [Line2D([], [], label=NAMES[m], color=COLORS[m], marker=MARKERS[m], ms=5) for m in MODELS]
    fig.legend(handles=handles, loc="outside lower center", ncol=5, columnspacing=1.5)


def export(fig, output, name, svg=False):
    """Omit export dates from vector metadata for reproducible comparisons."""
    for extension in ("png","pdf",*(("svg",) if svg else ())):
        file=output/f"{name}.{extension}"
        metadata = {"CreationDate": None, "ModDate": None} if extension == "pdf" else (
            {"Date": None} if extension == "svg" else None
        )
        fig.savefig(file, dpi=320, metadata=metadata)
    plt.close(fig)


def development(root, out):
    data={(r["model"],r["metric"]):r for r in read(root,"development_vs_locked.csv")}
    fig, axes=figure(1,3,figsize=(11,3.6),title="Development and locked-test performance")
    for ax, metric in zip(axes,("balanced_accuracy","abnormal_recall","abnormal_f1")):
        for j,m in enumerate(PRINCIPAL):
            a,b=(float(data[m,metric][k]) for k in ("development","locked"))
            color=COLORS[m]
            ax.hlines(j,b,a,color=color,lw=1.1,alpha=.55)
            ax.scatter(a,j,c="white",edgecolors=color,s=59,lw=1.8,zorder=3)
            ax.scatter(b,j,c=color,s=48,zorder=3)
            ax.annotate(f"{a:.1%}",(a,j),xytext=(4,7),textcoords="offset points",fontsize=8)
            ax.annotate(f"{b:.1%}",(b,j),xytext=(4,-12),textcoords="offset points",fontsize=8)
        ax.set_yticks(range(3),[NAMES[m] for m in PRINCIPAL] if ax is axes[0] else [])
        ax.set_ylim(2.52,-.55)
        ax.set_title(LABELS[metric],loc="left",fontsize=11)
        ticks(ax)
        ax.tick_params(axis="y",length=0)
    handles=[Line2D([],[],marker="o",ls="",markerfacecolor="white",markeredgecolor=INK,
                    label="Development | mean over three folds | two seeds"),
             Line2D([],[],marker="o",ls="",color=INK,label="Locked test | full-development fit")]
    fig.legend(handles=handles,loc="outside lower center",ncol=2)
    export(fig,out,"figure_01_development_vs_locked",True)


def locked_performance(root,out):
    data={r["model"]:r for r in read(root,"locked_metrics.csv")}
    fig,axes=figure(1,4,figsize=(13,4),title="Five fitted models on the same locked-test cohort")
    for i,(ax,key) in enumerate(zip(axes,("balanced_accuracy","abnormal_recall","specificity","abnormal_f1"))):
        vals=[float(data[m][key]) for m in MODELS]
        ax.barh(range(5),vals,color=[COLORS[m] for m in MODELS],height=.63)
        for j,val in enumerate(vals):
            ax.text(val-.02 if val>.82 else val+.025,j,f"{val:.1%}",va="center",
                    ha="right" if val>.82 else "left",color="white" if val>.82 else INK,fontsize=8)
        ax.set_yticks(range(5),[NAMES[m] for m in MODELS] if i==0 else [])
        ax.invert_yaxis()
        ax.set_title(LABELS[key],loc="left",fontsize=11)
        ticks(ax)
        ax.tick_params(axis="y",length=0)
    export(fig,out,"figure_02_locked_performance",True)


def confusion(root,out):
    """Use shared color scales for raw counts and fractions within true classes."""
    records={r["model"]:r for r in read(root,"locked_metrics.csv")}
    mats=[np.array([int(records[m][key]) for key in ("tn","fp","fn","tp")]).reshape(2,2) for m in MODELS]
    peak=max(matrix.max() for matrix in mats)
    fig,axes=figure(2,5,figsize=(13,5.6),title="Locked-test confusion matrices")
    for nrow in range(2):
        for idx,m in enumerate(MODELS):
            ax=axes[nrow,idx]
            raw=mats[idx]
            matrix=raw if nrow==0 else raw / raw.sum(axis=1,keepdims=True)
            vmax=peak if nrow==0 else 1
            plot=ax.pcolormesh(matrix,cmap="Blues",vmin=0,vmax=vmax,edgecolors="white",linewidth=1)
            for i in range(2):
                for j in range(2):
                    value=matrix[i,j]
                    ax.text(j+.5,i+.5,f"{value:,}" if nrow==0 else f"{value:.1%}",
                            color="white" if value>.58*vmax else INK,ha="center",va="center",
                            fontweight="bold")
            ax.set_xticks([.5,1.5],["Normal","Abnormal"])
            ax.set_yticks([.5,1.5],["Normal","Abnormal"] if idx==0 else [])
            ax.invert_yaxis()
            ax.set_aspect("equal")
            ax.tick_params(length=0)
            for spine in ax.spines.values():
                spine.set_visible(False)
            if nrow==0:
                ax.set_title(NAMES[m],color=COLORS[m],fontsize=10)
            if idx==0:
                ax.set_ylabel("True class\nCounts" if nrow==0 else "True class\nRow fractions")
            if nrow==1:
                ax.set_xlabel("Predicted class")
        bar=fig.colorbar(plot,ax=list(axes[nrow]),shrink=.84,pad=.015)
        if nrow==0:
            bar.ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
            bar.set_label("Beats")
        else:
            bar.ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
            bar.set_label("Share of true class")
    export(fig,out,"figure_03_confusion_matrices")


def distribution(root,out):
    rows=read(root,"distribution_categories.csv")
    binary=[r for r in rows if r["distribution"]=="binary_class"]
    abnormal=[r for r in rows if r["distribution"]=="abnormal_subtypes"]
    fig,axes=figure(1,3,figsize=(12.5,5.5),width_ratios=[1.10,1.75,.8],
                    title="Development-to-locked distribution shift")
    offsets=(-.18,.18)
    for ax, data, title in ((axes[0],binary,"Binary class prevalence"),
                             (axes[1],abnormal,"Subtype composition among abnormal beats")):
        for offset,key,color in zip(offsets,("development","locked"),(DEV,TEST)):
            vals=[float(r[f"{key}_share"]) for r in data]
            ax.barh(np.arange(len(vals))+offset,vals,color=color,height=.31,label=key.title())
            if ax is axes[0]:
                for i,val in enumerate(vals):
                    ax.text(val+.02,i+offset,f"{val:.1%}",fontsize=8,va="center")
        ax.set_yticks(range(len(data)),[r["category"] for r in data])
        ax.set_ylim(len(data)-.5,-.5)
        ticks(ax,limit=(0,1) if ax is axes[0] else (0,.7))
        ax.set_title(title,loc="left",fontsize=11)
        ax.set_xlabel("Fraction within partition" if ax is axes[0] else "Fraction of abnormal beats")
        ax.tick_params(axis="y",length=0)
    support=axes[2]
    support.axis("off")
    support.set_ylim(len(abnormal)-.5,-.5)
    support.text(.04,1.015,"Development",transform=support.transAxes,ha="left",fontsize=8,
                 fontweight="bold",color=DEV)
    support.text(.67,1.015,"Locked",transform=support.transAxes,ha="left",fontsize=8,
                 fontweight="bold",color=TEST)
    for i,r in enumerate(abnormal):
        support.text(.23,i,f"{int(r['development_n']):,}",ha="center",va="center",fontsize=8.5)
        support.text(.78,i,f"{int(r['locked_n']):,}",ha="center",va="center",fontsize=8.5)
    handles=[Line2D([],[],color=c,lw=6,label=l) for c,l in ((DEV,"Development"),(TEST,"Locked test"))]
    fig.legend(handles=handles,loc="outside lower center",ncol=2)
    export(fig,out,"figure_04_distribution_shift",True)


def performance_heatmap(root,out,filename,identity,score,name,title,support_col):
    """Mark undefined subgroup scores separately from measured zeros."""
    rows=read(root,filename)
    ids=list(dict.fromkeys(r[identity] for r in rows))
    lookup={(r[identity],r["model"]):r for r in rows}
    values=np.array([[val(lookup[t,m][score]) for m in MODELS] for t in ids])
    fig,ax=figure(figsize=(8.6,5.8 if identity=="symbol" else 5.2),title=title)
    cmap=plt.get_cmap("Blues").copy()
    cmap.set_bad("#E5E8EB")
    mesh=ax.pcolormesh(np.ma.masked_invalid(values),cmap=cmap,vmin=0,vmax=1,
                       edgecolor="white",linewidth=.9)
    for yi,item in enumerate(ids):
        if identity=="patient_id" and item in ("232","201+202"):
            from matplotlib.patches import Rectangle
            ax.add_patch(Rectangle((0,yi),5,1,fill=False,lw=1.6,edgecolor=INK,zorder=3))
        for xi,m in enumerate(MODELS):
            v=values[yi,xi]
            ax.text(xi+.5,yi+.5,f"{v:.1%}" if np.isfinite(v) else "NA",ha="center",va="center",
                    color="white" if np.isfinite(v) and v>.6 else INK,fontsize=8.5)
    ax.set_xticks(np.arange(5)+.5,[NAMES[m] for m in MODELS])
    for tick,m in zip(ax.get_xticklabels(),MODELS):
        tick.set_fontweight("bold")
        tick.set_color(COLORS[m])
    ax.set_yticks(np.arange(len(ids))+.5,[f"{item}  |  n={int(lookup[item,MODELS[0]][support_col]):,}"
                                       for item in ids])
    ax.invert_yaxis()
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cb=fig.colorbar(mesh,ax=ax,shrink=.95,pad=.03,format=PercentFormatter(1,decimals=0))
    cb.set_label("Abnormal recall" if identity=="patient_id" else "Conditional correct-class fraction")
    export(fig,out,name,True)


def probabilities(root,out):
    hist=read(root,"probability_histogram.csv")
    calibration=read(root,"calibration.csv")
    fig,axes=figure(2,2,figsize=(11,7.5),title="Abnormal-class score distributions and calibration")
    for ax,label in zip(axes[:,0],("normal","abnormal")):
        for m in MODELS:
            group=[r for r in hist if r["model"]==m and r["true_class"]==label]
            edges=[float(r["lower"]) for r in group]+[float(group[-1]["upper"])]
            ax.stairs([float(r["fraction_of_class"]) for r in group],edges,color=COLORS[m],ls=STYLES[m],lw=1.6)
        ax.axvline(.5,c=INK,ls="--",lw=1)
        ax.set_xlim(0,1)
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        n=sum(int(r["count"]) for r in group)
        ax.set_title(f"True {label} beats (n={n:,})",loc="left",fontsize=11)
        ax.set_ylabel("Fraction per 0.04 score bin")
        ax.set_xlabel("Saved abnormal-class score")
        ax.grid(axis="y",color=GRID,lw=.75)
    ymax=max(ax.get_ylim()[1] for ax in axes[:,0])
    for ax in axes[:,0]:
        ax.set_ylim(0,ymax)
    ax=axes[0,1]
    ax.plot([0,1],[0,1],color=GRAY,ls="--",lw=1,zorder=1)
    for m in MODELS:
        group=[r for r in calibration if r["model"]==m and int(r["n"])]
        ax.plot([float(r["mean_score"]) for r in group],
                [float(r["observed_abnormal_fraction"]) for r in group],
                marker=MARKERS[m],ms=3.5,lw=1.15,color=COLORS[m])
    reference=next(r for r in calibration if r["model"]=="always_normal" and r["n"]!="0")
    ax.scatter(0,float(reference["observed_abnormal_fraction"]),marker="x",color=INK,s=28,clip_on=False)
    ax.set(xlim=(0,1),ylim=(0,1),xlabel="Mean score within bin",ylabel="Observed abnormal fraction")
    ax.set_title("Reliability diagram | 10 equal-width bins",loc="left",fontsize=11)
    ticks(ax,axis="y")

    ax=axes[1,1]
    counts=np.array([[int(r["n"]) for r in calibration if r["model"]==m] for m in MODELS])
    cmap=plt.get_cmap("Blues").copy()
    cmap.set_bad("#E5E8EB")
    mesh=ax.pcolormesh(np.ma.masked_equal(counts,0),cmap=cmap,norm=LogNorm(vmin=1,vmax=counts.max()),
                       edgecolor="white",linewidth=.65)
    for i in range(5):
        for j in range(10):
            n=counts[i,j]
            ax.text(j+.5,i+.5,f"{n:,}",ha="center",va="center",
                    color="white" if n>400 else INK,fontsize=6.6)
    ax.set_yticks(np.arange(5)+.5,[NAMES[m] for m in MODELS],fontsize=8)
    ax.set_xticks([0,2,4,6,8,10],["0",".2",".4",".6",".8","1"])
    ax.set_xlabel("Abnormal-class score bin edges")
    ax.invert_yaxis()
    ax.tick_params(length=0)
    ax.set_title("Reliability bin support (beats)",loc="left",fontsize=11)
    fig.colorbar(mesh,ax=ax,shrink=.95,pad=.02).set_label("Beats, log scale")
    model_legend(fig)
    export(fig,out,"figure_07_probabilities_and_calibration")


def roc_precision_recall(root,out):
    """Show score rankings alongside the saved operating points."""
    curves=read(root,"roc_pr_curves.csv")
    point={r["model"]:r for r in read(root,"locked_metrics.csv")}
    fig,axes=figure(1,2,figsize=(11.7,6),title="Discrimination across thresholds and frozen operating points")
    axes[0].plot([0,1],[0,1],ls="--",color=GRAY,lw=1,label="No skill")
    axes[1].axhline(float(point["always_normal"]["average_precision"]),
                    ls="--",color=GRAY,lw=1,label=f"No skill | {float(point['always_normal']['average_precision']):.2%} prevalence")
    axes[0].scatter(0,0,marker="x",color=INK,s=40,clip_on=False,zorder=5,label="Always-normal operating point")
    for m in MODELS:
        group=[r for r in curves if r["model"]==m]
        row=point[m]
        x,y=[float(r["fpr"]) for r in group],[float(r["tpr"]) for r in group]
        axes[0].plot(x,y,lw=1.7,color=COLORS[m],ls=STYLES[m],label=f"{NAMES[m]} | {float(row['roc_auc']):.3f}")
        axes[0].scatter(float(row["operating_fpr"]),float(row["operating_tpr"]),
                        marker=MARKERS[m],s=42,c=COLORS[m],edgecolors="white",lw=.6,zorder=4)
        recall,precision=[float(r["recall"]) for r in group],[float(r["precision"]) for r in group]
        axes[1].step(recall,precision,where="pre",lw=1.6,color=COLORS[m],ls=STYLES[m],
                     label=f"{NAMES[m]} | {float(row['average_precision']):.3f}")
        axes[1].scatter(float(row["abnormal_recall"]),float(row["abnormal_precision"]),
                        marker=MARKERS[m],s=42,c=COLORS[m],edgecolors="white",lw=.6,zorder=4)
    for ax,title,xlabel,ylabel in zip(axes,("ROC | area under curve","Precision-recall | average precision"),
                                     ("False-positive rate","Abnormal recall"),
                                     ("Abnormal recall","Abnormal precision")):
        ax.set_title(title,loc="left",fontsize=11)
        ax.set(xlabel=xlabel,ylabel=ylabel,xlim=(0,1),ylim=(0,1))
        ax.grid(color=GRID,lw=.7)
        ax.set_aspect("equal")
        ax.legend(loc="lower right" if ax is axes[0] else "upper right",fontsize=8)
    export(fig,out,"figure_08_roc_and_precision_recall",True)


def sensitivity(root,out):
    entries=read(root,"leave_one_patient_out.csv")
    intervals=read(root,"patient_cluster_intervals.csv")
    fig,axes=figure(1,3,figsize=(13.4,5.1),width_ratios=[1.15,1,1],
                    title="Patient-level sensitivity and cluster-bootstrap uncertainty")
    patients=list(dict.fromkeys(r["omitted_patient"] for r in entries))
    ax=axes[0]
    for j,m in enumerate(MODELS):
        ci=next(r for r in intervals if r["model"]==m and r["scope"]=="pooled" and r["metric"]=="balanced_accuracy")
        rows=[r for r in entries if r["model"]==m and r["scope"]=="pooled" and r["metric"]=="balanced_accuracy"]
        x=[float(ci["estimate"])]+[val(next(r["estimate"] for r in rows if r["omitted_patient"]==p)) for p in patients]
        y=np.arange(len(patients)+1)+(j-2)*.115
        ax.scatter(x,y,c=COLORS[m],marker=MARKERS[m],s=21,alpha=.9)
    ax.set_yticks(range(len(patients)+1),["Full cohort",*patients])
    ax.set_title("Leave-one-patient-out BA",loc="left",fontsize=11)
    ax.set_xlabel("Pooled balanced accuracy")
    ax.set_ylim(len(patients)+.52,-.55)
    ticks(ax)
    for ax,key in zip(axes[1:],("balanced_accuracy","abnormal_recall")):
        for i,m in enumerate(MODELS):
            row=next(r for r in intervals if r["model"]==m and r["scope"]=="pooled" and r["metric"]==key)
            lo,hi,x=[float(row[k]) for k in ("lower_95","upper_95","estimate")]
            ax.hlines(i,lo,hi,color=COLORS[m],lw=2)
            ax.vlines((lo,hi),i-.085,i+.085,color=COLORS[m],lw=1.2)
            ax.scatter(x,i,c=COLORS[m],marker=MARKERS[m],s=35,edgecolors="white",lw=.5,zorder=3)
        ax.set_yticks(range(5),[NAMES[m] for m in MODELS] if ax is axes[1] else [])
        ax.set_ylim(4.55,-.5)
        ax.set_title(LABELS[key]+" | 95% interval",loc="left",fontsize=11)
        ax.set_xlabel("Pooled estimate")
        ticks(ax)
    model_legend(fig)
    export(fig,out,"figure_09_patient_sensitivity_and_intervals",True)


def computation(root,out):
    data={r["model"]:r for r in read(root,"computational_efficiency.csv")}
    fig,axes=figure(2,2,figsize=(11,6.3),title="Analytical costs and measured reference latency")
    panels=(("parameters","Trainable parameters","Parameters",False),
            ("dense_macs_per_beat","Dense projection work | analytical","Dense MACs / beat (log scale)",True),
            ("e2e_batch1_median_ms","Reference end-to-end latency | measured","Median batch-1 time (ms, log scale)",True),
            ("analytical_binary_event_synaptic_acs_per_beat","Binary event work | analytical","Synaptic additions / beat (SNN layers)",False))
    for i,(ax,(key,title,label,logscale)) in enumerate(zip(axes.flat,panels)):
        values=[val(data[m][key]) for m in PRINCIPAL]
        finite=[v for v in values if np.isfinite(v)]
        if logscale:
            ax.set_xscale("log")
            ax.set_xlim(min(finite)/2,max(finite)*2.45)
        else:
            ax.set_xlim(0,max(finite)*1.34)
            ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        for j,m in enumerate(PRINCIPAL):
            v=values[j]
            if np.isfinite(v):
                if logscale:
                    ax.scatter(v,j,color=COLORS[m],marker=MARKERS[m],s=62,zorder=3)
                else:
                    ax.barh(j,v,height=.48,color=COLORS[m])
                ax.annotate(f"{v:,.2f}" if key.startswith("e2e") else f"{v:,.0f}",(v,j),
                            xytext=(5,0),textcoords="offset points",ha="left",va="center",fontsize=8)
            else:
                ax.text(.03,j,"NA | no spiking layers",transform=ax.get_yaxis_transform(),
                        color=GRAY,va="center",fontsize=8)
        ax.set_yticks(range(3),[NAMES[m] for m in PRINCIPAL],fontsize=8.5)
        ax.set_ylim(2.52,-.5)
        ax.set_title(title,loc="left",fontsize=11)
        ax.set_xlabel(label)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color=GRID,lw=.75)
        ax.tick_params(axis="y",length=0)
    export(fig,out,"figure_10_computational_efficiency",True)


def beat_type_plot_data(root):
    """Return abnormal composition and recall with NaN for unsupported subtypes."""
    abnormal = {row["category"]: row for row in read(root, "distribution_categories.csv")
                if row["distribution"] == "abnormal_subtypes"}
    named = BEAT_TYPES[:-1]
    categories = [(symbol,) for symbol in named] + [sorted(abnormal.keys() - set(named))]
    counts = np.array([
        [sum(int(abnormal[symbol][field]) for symbol in symbols)
         for field in ("development_n", "locked_n")]
        for symbols in categories
    ])
    true_positives = {(row["symbol"], row["model"]): int(row["tp"])
                      for row in read(root, "subtype_metrics.csv")}
    # Pool correct classifications and support before calculating recall.
    recall = np.array([
        [sum(true_positives[symbol, model] for symbol in symbols) / support if support else np.nan
         for model in PRINCIPAL]
        for symbols, support in zip(categories, counts[:, 1])
    ])
    return counts / counts.sum(axis=0), recall


def patient_plot_data(root):
    """Return grouped patient IDs, abnormal support, and model-specific recall."""
    rows = read(root, "patient_metrics.csv")
    support = {row["patient_id"]: int(row["true_abnormal"]) for row in rows}
    patients = sorted(support, key=lambda patient: (-support[patient], patient))
    scores = {(row["patient_id"], row["model"]): val(row["abnormal_recall"]) for row in rows}
    recall = np.array([[scores[patient, model] for model in PRINCIPAL] for patient in patients])
    return patients, [support[patient] for patient in patients], recall


def recall_dots(ax, positions, recall):
    """Separate models vertically so equal recall values remain visible."""
    for i, (model, offset) in enumerate(zip(PRINCIPAL, (-.30, 0, .30))):
        ax.plot(recall[:, i], positions + offset, linestyle="none", marker=MARKERS[model],
                markersize=4.6, color=COLORS[model], markeredgecolor=INK, markeredgewidth=.4,
                label=NAMES[model])
    for row in positions[np.isnan(recall).all(axis=1)]:
        ax.text(.5, row, "No test beats", transform=ax.get_yaxis_transform(),
                ha="center", va="center", fontsize=8, color=INK)
    # Visual padding keeps the 0% and 100% markers away from the spines.
    ticks(ax, limit=(-.025, 1.025))
    ax.spines["left"].set_visible(False)
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.tick_params(axis="y", length=0)


def beat_type_shift_and_recall(root, out):
    shares, recall = beat_type_plot_data(root)
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.4, 2.65), sharey=True,
                                      layout="constrained", gridspec_kw={"wspace": .10})
    positions = np.arange(len(BEAT_TYPES))
    for column, (label, color, offset) in enumerate(
        (("Development", DEV, -.18), ("Reserved test", TEST, .18))
    ):
        left.barh(positions + offset, shares[:, column], height=.31, color=color, label=label)
    steps = int(np.ceil(shares.max() * 5))
    upper = steps / 5
    ticks(left, limit=(0, upper))
    left.set_xticks(np.linspace(0, upper, steps + 1))
    left.set_yticks(positions, BEAT_TYPES)
    left.set_ylim(len(positions) - .5, -.5)
    left.set_title("A  Beat-type composition", loc="left", fontsize=10)
    left.set_xlabel("Share of abnormal beats")
    left.tick_params(axis="y", length=0)

    recall_dots(right, positions, recall)
    right.set_title("B  Reserved-test recall", loc="left", fontsize=10)
    right.set_xlabel("Abnormal recall")
    left_handles, left_labels = left.get_legend_handles_labels()
    right_handles, right_labels = right.get_legend_handles_labels()
    fig.legend(left_handles + right_handles, left_labels + right_labels, loc="outside lower center",
               ncol=5, fontsize=8, handlelength=1.3, columnspacing=1.15)
    export(fig, out, "figure_11_beat_type_shift_and_recall", svg=True)


def patient_recall_by_support(root, out):
    patients, support, recall = patient_plot_data(root)
    fig, ax = plt.subplots(figsize=(6.4, 3.15), layout="constrained")
    positions = np.arange(len(patients))
    recall_dots(ax, positions, recall)
    ax.set_yticks(positions, [f"{patient}  (n={count:,})" for patient, count in zip(patients, support)])
    ax.set_ylim(len(positions) - .5, -.5)
    ax.set_xlabel("Reserved-test abnormal recall")
    ax.set_ylabel("Patient (abnormal beats)")
    fig.legend(loc="outside lower center", ncol=3, fontsize=8, handlelength=1.3)
    export(fig, out, "figure_12_patient_recall_by_support", svg=True)


def val(text):
    return float(text) if text else np.nan


def main():
    base=Path(__file__).resolve().parents[1] / "runs"
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=base/"statistics")
    parser.add_argument("--output",type=Path,default=base/"statistical-figures")
    args=parser.parse_args()
    root,out=args.data,args.output
    out.mkdir(parents=True)
    development(root,out)
    locked_performance(root,out)
    confusion(root,out)
    distribution(root,out)
    performance_heatmap(root,out,"patient_metrics.csv","patient_id","abnormal_recall",
                        "figure_05_patient_recall","Abnormal recall by patient","true_abnormal")
    performance_heatmap(root,out,"subtype_metrics.csv","symbol","accuracy",
                        "figure_06_subtype_recall","Conditional recall by heartbeat subtype","n")
    probabilities(root,out)
    roc_precision_recall(root,out)
    sensitivity(root,out)
    computation(root,out)
    beat_type_shift_and_recall(root,out)
    patient_recall_by_support(root,out)
    print("Rendered twelve figures as high-resolution PNG and vector PDF, with selected SVGs.")


if __name__=="__main__":
    main()
