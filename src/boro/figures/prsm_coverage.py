"""Figure 5. Proteomic coverage and spectral support at 1% FDR."""

from pathlib import Path
import argparse
import numpy as np
from ._nc_source import blocks, SOURCE, save_figure
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cbook import boxplot_stats
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

STEM = "prsm_coverage"
W, H = 179, 170  # physical dimensions, millimetres
INK, RULE = "#20262b", "#d7dce0"
BERRY, PINK, PINK_DARK = "#ae355f", "#e5acbc", "#862c4e"
BLUE, BLUE_DARK = "#a5b7c9", "#466079"
METRICS = ["Matched peaks", "Matched fragments", "Normalized fragments"]
GROUPS = ["TopPIC-only", "BORO-only"]
PANELS = [
    ("b", "FB_TeO_3", "seen"),
    ("c", "AT_3", "unseen"),
    ("d", "Yeast_1", "unseen"),
    ("e", "TM_2", "unseen"),
]
ENTITIES = [
    ("Unique spectra", "Unique spectra", "Difference in unique spectra"),
    ("Proteoform signatures", "Unique proteoform signatures", "Difference in signatures"),
    ("Proteoform clusters", "Unique proteoform clusters", "Difference in clusters"),
]


def make_figure(source):
    coverage, pairs = blocks("Fig 5a", ("Entity", "Seed"), source)
    summaries, observations = blocks("Fig 5b-e", ("Panel",), source)
    assert (
        len(pairs) == 175 and pairs["Seed"].nunique() == 5 and pairs["Dataset ID"].nunique() == 35
    )
    assert not pairs.duplicated(["Seed", "Dataset ID"]).any()
    assert np.allclose(pairs["FDR threshold (fraction)"], 0.01)
    if len(observations) != 6006 or observations["Shown as a point"].eq(True).sum() != 1269:
        raise ValueError("Unexpected observation count or scatter mask for Fig. 5b–e")
    for letter, dataset, _ in PANELS:
        if set(observations.loc[observations["Panel"] == letter, "Dataset ID"]) != {dataset}:
            raise ValueError(f"Dataset mismatch in Fig. 5{letter}")
    coverage = coverage.set_index("Entity")
    summaries = summaries.set_index(["Dataset ID", "Group", "Metric"])
    observations = observations.groupby(["Dataset ID", "Group", "Metric"])
    assert len(summaries) == len(observations) == 24
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 7.4,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.edgecolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.65,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "legend.frameon": False,
            "savefig.facecolor": "white",
        }
    )
    fig = plt.figure(figsize=(W / 25.4, H / 25.4), facecolor="white")

    def label(x, y, txt, **kwargs):
        return fig.text(x / W, 1 - y / H, txt, va="center", **kwargs)

    def axes(x, y, w, h):
        return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])

    def heading(x, y, letter, title):
        label(x, y, letter, fontsize=10.5, fontweight="bold")
        label(x + 7, y, title, fontsize=8.2, fontweight="bold")

    def legend(handles, x, y, **kwargs):
        return fig.legend(
            handles=handles,
            loc="center left",
            bbox_to_anchor=(x / W, 1 - y / H),
            bbox_transform=fig.transFigure,
            borderaxespad=0,
            borderpad=0,
            ncol=len(handles),
            columnspacing=1.8,
            handletextpad=0.45,
            **kwargs,
        )

    heading(2, 5, "a", "Proteomic coverage at 1% FDR")
    legend(
        [
            Line2D(
                [],
                [],
                linestyle="none",
                marker="o",
                color="#8a949b",
                markersize=3,
                label="Seed–dataset pair",
            ),
            Line2D(
                [],
                [],
                color=PINK_DARK,
                marker="D",
                markerfacecolor=BERRY,
                markersize=3.7,
                lw=1.3,
                label="Mean and 95% CI",
            ),
        ],
        9,
        12,
    )
    label(137, 12, "Mean [95% CI]", fontsize=7.2, fontweight="bold")
    ax = axes(47, 18, 84, 33)
    ax.set(xlim=(-29, 164), ylim=(2.5, -0.5), yticks=[], xticks=[-20, 0, 40, 80, 120, 160])
    ax.spines["left"].set_visible(False)
    ax.axvline(0, color="#738087", lw=0.7, ls=(0, (3, 3)), zorder=1)
    ax.tick_params(axis="x", pad=2)
    ax.set_xlabel("Paired difference (BORO − pAUC)", labelpad=3.5)
    rng = np.random.default_rng(74011)
    for i, (key, title, column) in enumerate(ENTITIES):
        row, v = coverage.loc[key], pairs[column].to_numpy()
        mean, low, high = row["Mean"], row["Ci low"], row["Ci high"]
        positive, negative, zero = (int(row[k]) for k in ("Positive", "Negative", "Zero"))
        assert np.isclose(mean, v.mean())
        assert (positive, negative, zero) == ((v > 0).sum(), (v < 0).sum(), (v == 0).sum())
        jitter = rng.uniform(-0.22, 0.22, len(v))
        ax.scatter(v, i + jitter, s=5.2, color="#78848b", alpha=0.38, linewidths=0, zorder=2)
        ax.errorbar(
            mean,
            i,
            xerr=[[mean - low], [high - mean]],
            fmt="D",
            ms=5,
            color=PINK_DARK,
            mfc=BERRY,
            mec=PINK_DARK,
            capsize=2.8,
            elinewidth=1.55,
            markeredgewidth=0.9,
            zorder=4,
        )
        mid = 18 + (i + 0.5) * 11
        label(44.8, mid, title, ha="right", fontsize=7.2)
        label(137, mid, f"{mean:.2f} [{low:.2f}, {high:.2f}]", fontsize=7.4)

    label(W / 2 - 2, 66, "Target PrSMs at 1% FDR", ha="right", fontsize=7.4)
    legend(
        [
            Patch(facecolor=f, edgecolor=e, label=name)
            for name, f, e in zip(GROUPS, [BLUE, PINK], [BLUE_DARK, PINK_DARK])
        ],
        W / 2 + 1,
        66,
        handlelength=1.1,
    )

    for index, (letter, dataset, regime) in enumerate(PANELS):
        col, r = index % 2, index // 2
        x, y = (13, 104)[col], (80, 126)[r]
        heading(x - 11, y - 5.5, letter, f"{dataset} ({regime} species)")
        counts = [int(summaries.loc[(dataset, g, METRICS[0]), "N"]) for g in GROUPS]
        ax = axes(x, y, 71, 32)
        ax.set(ylim=(-0.8, 45), xlim=(-0.55, 2.55), xticks=[0, 1, 2], yticks=[0, 10, 20, 30, 40])
        ax.set_xticklabels(["Matched\npeaks", "Matched\nfragments", "Normalized\nfragments"])
        if r == 0:
            ax.tick_params(axis="x", labelbottom=False)
        if col == 0:
            ax.set_ylabel("Feature count", labelpad=2.3)
        ax.tick_params(axis="x", length=0, pad=3, labelsize=7)
        ax.tick_params(axis="y", pad=2)
        ax.set_axisbelow(True)
        ax.grid(axis="y", linestyle=(0, (3, 3)), color=RULE, linewidth=0.5)
        for j, metric in enumerate(METRICS):
            for h, (group, fc, ec) in enumerate(zip(GROUPS, [BLUE, PINK], [BLUE_DARK, PINK_DARK])):
                key = (dataset, group, metric)
                row = summaries.loc[key]
                raw = observations.get_group(key)
                assert len(raw) == row["N"] == counts[h]
                fields = ["Q1", "Median", "Q3", "Lower whisker", "Upper whisker"]
                keys = ["q1", "med", "q3", "whislo", "whishi"]
                stats = boxplot_stats(raw["Value"].to_numpy())[0]
                assert np.allclose([stats[k] for k in keys], row[fields].to_numpy(dtype=float))
                pos = j + (-0.17, 0.17)[h]
                ax.bxp(
                    [dict(zip(keys, row[fields]))],
                    positions=[pos],
                    widths=0.28,
                    showfliers=False,
                    manage_ticks=False,
                    patch_artist=True,
                    boxprops=dict(facecolor=fc, edgecolor=ec, linewidth=0.85, alpha=0.83),
                    medianprops=dict(color=ec, lw=1.35, zorder=5),
                    capprops=dict(color=ec, lw=0.85),
                    whiskerprops=dict(color=ec, lw=0.85),
                    zorder=2,
                )
                dots = raw.loc[raw["Shown as a point"].eq(True), "Value"].to_numpy()
                assert len(dots) <= 60 and min(dots) >= 0 and max(dots) < 45
                ax.scatter(
                    pos + rng.uniform(-0.095, 0.095, len(dots)),
                    dots,
                    s=4.4,
                    linewidths=0,
                    color=ec,
                    alpha=0.32,
                    zorder=3,
                )
    save_figure(fig, STEM)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE, help="Source Data workbook")
    make_figure(parser.parse_args().source)
