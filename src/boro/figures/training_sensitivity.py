"""Reproduce Fig. 9a–i from the checked loss trajectories and test-set runs."""
import os
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import pandas as pd
from .loss_convergence import load_inputs, mean_trajectories
from boro.controlled.parameter_study.project import load_study, result_rows
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT = Path(os.environ.get("BORO_FIGURE_OUTPUT", ROOT / "results/figures"))
STEM = "training_sensitivity"
W, H = 179, 187
INK, RULE = "#20262b", "#d7dce0"
BERRY, DARK, BLUE, TEAL, GRAY = "#ae355f", "#842b4b", "#607b90", "#508176", "#797c83"
PARAMETERS = [
    ("Ranking temperature", r"$T$"), ("Boundary bandwidth", r"$\ell$"),
    ("Boundary amplification", r"$\alpha$"), ("Hard-negative budget", r"$K$"),
    ("Current-term weight", r"$\lambda_c$"), ("History-term weight", r"$\lambda_h$"),
]

def read_data():
    """Aggregate each observation once, reusing C000 wherever it appears."""
    loss_spec, records = load_inputs()
    trajectories = mean_trajectories(loss_spec, records)
    epoch = pd.DataFrame([
        {"Domain": domain, "Epoch": point["epoch"], "Mean": point["mean_training_loss"]}
        for domain, series in trajectories.items()
        for point in series
    ])
    study = load_study()
    results = {(row["config_id"], row["seed"]): row["test_r95"] for row in result_rows()}
    used = set()

    def recall(config_id):
        used.add(config_id)
        return 100 * np.mean([results[config_id, seed] for seed in study["seeds"]])

    core = study["figures"]["core_parameters"]
    focal = recall(core["focal_config_id"])
    names = dict(zip(
        ("soft_rank_temperature", "lower_band", "boundary_negative_weight",
         "current_hard_negatives", "current_pair_weight", "history_pair_weight"),
        (name for name, _ in PARAMETERS), strict=True,
    ))
    sweep = pd.DataFrame([
        {"Parameter": names[panel["field"]], "Parameter value": level,
         "Default setting": config == "C000", "Mean": recall(config)}
        for panel in core["panels"]
        for level, config in zip(panel["levels"], panel["config_ids"], strict=True)
    ])
    margin = study["figures"]["margin_learning_rates"]
    margins = pd.DataFrame([
        {"Margin update": mode, "Initial margin": level, "Mean": recall(config)}
        for mode, configs in margin["config_ids"].items()
        for level, config in zip(margin["contract"]["x_levels"], configs, strict=True)
    ])
    if used != {config for config, _ in results}:
        raise ValueError("Figure configurations differ from the supplied runs")
    if (len(epoch), len(sweep), len(margins)) != (73, 33, 20):
        raise ValueError("Incomplete Fig. 9 data")
    return epoch, sweep, focal, margins


def figure(output_dir):
    epoch, sweep, focal, margin = read_data()
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
        "font.size":7,"text.color":INK,"axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK,
        "axes.edgecolor":INK,"axes.spines.top":False,"axes.spines.right":False,
        "axes.linewidth":.65,"xtick.major.size":2.4,"ytick.major.size":2.4,
        "xtick.major.width":.6,"ytick.major.width":.6,"pdf.fonttype":42,"svg.fonttype":"none",
        "mathtext.fontset":"dejavusans","savefig.facecolor":"white","legend.frameon":False})
    fig=plt.figure(figsize=(W/25.4,H/25.4),facecolor="white")
    def text(x,y,value,**kw):
        return fig.text(x/W,1-y/H,value,va="center",**kw)
    def axes(x,y,w,h):
        return fig.add_axes([x/W,1-(y+h)/H,w/W,h/H])
    def heading(x,y,letter,title):
        text(x,y,letter,fontsize=10.5,fontweight="bold")
        text(x+7,y,title,fontsize=8.2,fontweight="bold")
    def recall_axis(ax,show_label):
        ax.set(ylim=(0,12),yticks=[0,4,8,12])
        ax.tick_params(pad=2,labelsize=6.7)
        if show_label: ax.set_ylabel("Test Recall@P95 (%)",labelpad=2.5,fontsize=6.9)
    def log_positions(ax,levels):
        x=np.asarray(levels,dtype=float)
        ax.set_xscale("log",base=2)
        ax.set_xlim(x.min()/1.21,x.max()*1.21)
        ax.set_xticks(x, [f"{k:g}" for k in x])
        ax.xaxis.set_minor_locator(NullLocator())
        return x
    for idx,(dom,title_str,x,w,yticks,ylim,xticks) in enumerate([
            ("ADE","ADE detection",13,71,[.65,.75,.85,.95],(.65,.96),[1,5,10,15,20,25,28]),
            ("Controlled","Controlled setting",105,70,[.6,.8,1,1.2,1.4],(.6,1.47),[1,10,20,30,40,45])]):
        heading(x-11,5,"ab"[idx],title_str)
        ax=axes(x,11,w,26)
        q=epoch[epoch.Domain==dom].sort_values("Epoch")
        ax.plot(q.Epoch,q.Mean,color=BERRY,lw=1.35,marker="o",ms=2.5,mec=DARK,mew=.38)
        ax.set(xlim=(.3,q.Epoch.max()+.7),xticks=xticks,ylim=ylim,yticks=yticks,xlabel="Epoch",
               ylabel="Mean training loss")
        ax.tick_params(pad=2,labelsize=6.7)
        ax.xaxis.labelpad=2
        ax.yaxis.labelpad=2
        ax.set_axisbelow(True)
        ax.grid(axis="y",color=RULE,linewidth=.42)

    fig.legend(handles=[
        Line2D([],[],marker="o",color=BERRY,lw=1.35,ms=3.3,label="BORO"),
        Line2D([],[],marker="o",mfc="none",mec=DARK,mew=1.25,ls="none",ms=6.5,label="BORO default"),
        Line2D([],[],color=BLUE,linestyle="--",lw=1.05,label="Focal")],
        ncol=3,loc="center",bbox_to_anchor=(.5,1-50/H),bbox_transform=fig.transFigure,
        handlelength=1.9,handletextpad=.5,columnspacing=2.5,borderpad=0)
    for idx,(name,symbol) in enumerate(PARAMETERS):
        col,row = idx%3,idx//3
        x,y,w = [13,73,132][col], [63,104][row],43
        heading(x-11,y-6,"cdefgh"[idx],f"{name}, {symbol}")
        ax=axes(x,y,w,25.5)
        g=sweep[sweep.Parameter==name].copy()
        assert (g["Default setting"]==True).sum()==1
        levels=list(g["Parameter value"])
        yvals=g.Mean.to_numpy()
        mask=g["Default setting"].to_numpy(dtype=bool)
        ax.axhline(focal,color=BLUE,lw=1.12,ls=(0,(3.3,1.8)),zorder=1)
        if name=="Hard-negative budget":
            positions=np.arange(len(levels))
            assert levels==[1,4,8,16,32,64,"all"]
            ax.set_xlim(-.29,len(levels)-.71)
            ax.set_xticks(positions,[str(k) for k in levels])
        elif name=="Current-term weight":
            assert levels[0]==0 and np.allclose(np.diff(np.log2(levels[1:])),1)
            # The isolated zero lies outside the equally spaced log2 sweep.
            positions=np.arange(len(levels),dtype=float)
            ax.set_xlim(-.30,len(levels)-.70)
            ax.set_xticks(positions,[f"{v:g}" for v in levels])
        else:
            positions=log_positions(ax,levels)
        style=dict(color=BERRY,marker="o",ms=3.5,mec=DARK,mew=.4,lw=1.35,zorder=3)
        if name=="Current-term weight":
            ax.plot(positions[1:],yvals[1:],**style)
            ax.plot(positions[:1],yvals[:1],**style)
            for cut in [.42,.53]:
                ax.plot([cut], [0], transform=ax.get_xaxis_transform(),marker=[(-.45,-1),(.45,1)],
                        ms=5,markeredgewidth=.8,mec=INK,color="white",ls="none",clip_on=False)
        else:
            ax.plot(positions,yvals,**style)
        ax.scatter(positions[mask],yvals[mask],s=56,facecolors="none",edgecolors=DARK,linewidths=1.15,zorder=4)
        recall_axis(ax,col==0)
        if name in ("Boundary bandwidth","History-term weight"): ax.tick_params(axis="x",labelsize=6.35)

    heading(2,142,"i","Margin initialization and learning rate")
    ax=axes(13,148,117,26.8)
    recall_axis(ax,True)
    ax.set(ylim=(8, 11), yticks=[8, 8.5, 9, 9.5, 10, 10.5, 11])
    levels=np.sort(margin["Initial margin"].unique())
    log_positions(ax,levels)
    ax.set_xlabel(r"Initial margin, $m_0$",labelpad=2.0)
    for mode,color,marker,linestyle,ms,fill,label in [
            ("fixed",GRAY,"s",(0,(3,1.5)),6.25,"none",r"Fixed $m$"),
            ("lr_1e-4",TEAL,"D","-",4.5,"none",r"$\eta_m=10^{-4}$"),
            ("lr_1e-5",BERRY,"^",(0,(6,1.4)),4.5,"none",r"$\eta_m=10^{-5}$"),
            ("lr_1e-6",BLUE,"o",(0,(1.1,1.4)),2.9,BLUE,r"$\eta_m=10^{-6}$")]:
        g=margin[margin["Margin update"]==mode].sort_values("Initial margin")
        np.testing.assert_array_equal(g["Initial margin"],levels)
        ax.plot(g["Initial margin"],g.Mean,color=color,marker=marker,ms=ms,mfc=fill,mec=color,
                mew=.9,lw=1.12,ls=linestyle,label=label)
    curves,labels=ax.get_legend_handles_labels()
    order=[1,2,3,0]
    ax.legend([curves[j] for j in order],[labels[j] for j in order],
                  loc="center left",bbox_to_anchor=(1.09,.53),handlelength=2.3,handletextpad=.6,
                  labelspacing=.68,borderaxespad=0,fontsize=7)
    output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "svg", "png"):
        fig.savefig(output_dir / f"{STEM}.{extension}", dpi=300)
    plt.close(fig)
    print(f"Verified {len(epoch)} epoch means, {len(sweep)} sensitivity means, "
          f"{len(margin)} margin means and Focal {focal:.3f}%.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    figure(parser.parse_args().output_dir)
