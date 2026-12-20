"""Figure 8. Matched controls and boundary ablations in ADE and PrSM."""

import argparse
from pathlib import Path
import numpy as np
from ._nc_source import blocks, SOURCE, save_figure
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

STEM = "boundary_controls"
W, H = 179, 126
INK = "#20262b"
FULL, BLUE, PALE, LOCAL, BCE = "#ae355f", "#607b90", "#dbaeb8", "#ad737e", "#87759a"
VARIANTS = [
    "Full BORO",
    "Uniform boundary weights",
    "Global hard-example mining",
    "Loss-scale-matched hard mining",
]
WOUT, LOC, BORO, MR = "BORO (w/o boundary)", "BORO (local boundary)", "BORO", "MR-SVM"
COLORS = {WOUT: PALE, LOC: LOCAL, BORO: FULL, MR: BLUE, "BCE": BCE}
STYLES = {WOUT: (0, (1.4, 1.1)), LOC: (0, (4, 1.3)), BORO: "-", MR: (0, (4, 1, 1, 1))}


def checked_means(raw, summary, key, field, repeats):
    g = raw.groupby(key)
    calc = g[field].mean()
    assert g.size().eq(repeats).all()
    np.testing.assert_allclose(calc, summary.set_index(key).loc[calc.index, "Mean"])
    return calc


def data(source):
    seeds, a_table, datasets, b_table = blocks("Fig 8a-b", ("Variant",), source)
    assert not seeds.duplicated(["Variant", "Seed"]).any() and seeds.Seed.nunique() == 5
    assert seeds.groupby("Variant").size().eq(5).all()
    a = seeds.groupby("Variant")[["R@P95", "R@P99", "AP", "Best F1"]].mean().loc[VARIANTS]
    np.testing.assert_allclose(a, a_table.set_index("Variant").loc[VARIANTS, a.columns])
    assert datasets.Seed.nunique() == 1 and datasets["Dataset ID"].nunique() == 35
    assert not datasets.duplicated(["Variant", "Dataset ID"]).any()
    np.testing.assert_array_equal(
        datasets["Targets"] - datasets["TopPIC targets"], datasets["Additional targets"]
    )
    b = checked_means(datasets, b_table, "Variant", "Additional targets", 35).loc[VARIANTS]

    curves, ap_seeds, ap_means, counts, count_seeds, count_raw, curve_raw = blocks(
        "Fig 8c-e", ("Method",), source
    )
    if [len(table) for table in (seeds, datasets, curve_raw, ap_seeds, count_raw)] != [
        20,
        140,
        6420,
        20,
        700,
    ]:
        raise ValueError("Unexpected number of underlying observations for Fig. 8a–e")
    assert ap_seeds.Seed.nunique() == 5 and count_raw.Seed.nunique() == 5
    assert not ap_seeds.duplicated(["Method", "Seed"]).any()
    ap = checked_means(ap_seeds, ap_means, "Method", "AP (%)", 5)
    assert not count_raw.duplicated(["Method", "Seed", "Dataset"]).any()
    assert count_raw.Dataset.nunique() == 35
    np.testing.assert_array_equal(
        count_raw.Targets - count_raw["TopPIC targets"], count_raw["Additional targets"]
    )
    by_seed = count_raw.groupby(["Method", "Seed"])
    assert by_seed.size().eq(35).all()
    av = by_seed["Additional targets"].mean().rename("Additional targets per dataset")
    np.testing.assert_allclose(av, count_seeds.set_index(["Method", "Seed"]).loc[av.index, av.name])
    prsm = checked_means(av.reset_index(), counts, "Method", av.name, 5)

    # MR-SVM has a coarser native precision grid. Keep each original grid.
    for df in (curves, curve_raw):
        df["threshold"] = df["Precision (%)"].round(6)
    assert not curve_raw.duplicated(["Method", "Seed", "threshold"]).any()
    assert curve_raw.Seed.nunique() == 5
    group = curve_raw.groupby(["Method", "threshold"])
    assert group.size().eq(5).all()
    curve = group["Recall (%)"].mean()
    np.testing.assert_allclose(
        curve, curves.set_index(["Method", "threshold"]).loc[curve.index, "Mean"]
    )
    return a, b, curve, ap, prsm


def make(source):
    a, b, curve, ap, prsm = data(source)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 7,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.edgecolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
            "xtick.major.size": 2.4,
            "ytick.major.size": 2.4,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
        }
    )
    fig = plt.figure(figsize=(W / 25.4, H / 25.4), facecolor="white")

    def text(x, y, s, **kw):
        return fig.text(x / W, 1 - y / H, s, va="center", **kw)

    def ax_at(x, y, w, h):
        return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])

    def heading(x, y, letter, title):
        text(x, y, letter, fontsize=10.5, fontweight="bold")
        text(x + 7, y, title, fontsize=8.2, fontweight="bold")

    def axis_break(ax, y):
        ax.plot(
            [0],
            [y],
            transform=ax.transAxes,
            marker=[(-1, -0.8), (1, 0.8)],
            markersize=5,
            markeredgewidth=0.7,
            lw=0,
            color=INK,
            clip_on=False,
            zorder=8,
        )

    heading(2, 5, "a", "ADE matched controls")
    heading(135, 5, "b", "PrSM matched controls")

    titles = ["Recall at P ≥ 95%", "Recall at P ≥ 99%", "AP", "Best F1"]
    variant_names = [
        "Full BORO",
        "Uniform boundary\nweights",
        "Global hard-\nexample mining",
        "Loss-scale-matched\nhard mining",
    ]
    rowcol = [FULL, BLUE, BLUE, BLUE]

    def horizontal(ax, values, colors, limit, steps, format_string):
        ax.set_xlim(0, limit)
        ax.set_ylim(3.55, -0.55)
        ax.set_yticks([])
        ax.set_xticks(steps)
        ax.tick_params(axis="x", labelsize=6.15, pad=2)
        ax.barh(range(4), values, color=colors, height=0.63, edgecolor="none")
        for j, (value, color) in enumerate(zip(values, colors)):
            ax.text(
                value - limit * 0.035,
                j,
                format(value, format_string),
                ha="right",
                va="center",
                fontsize=6.7,
                color=INK if color in ("#cbd2d6", "#dfb2bf") else "white",
            )

    for i, (metric, title) in enumerate(zip(a.columns, titles)):
        x = 29 + i * 26.7
        ax = ax_at(x, 18, 22.4, 27)
        limit, ticks = (0.13, [0, 0.06, 0.12]) if i < 2 else (0.75, [0, 0.35, 0.70])
        colors = rowcol if i < 2 else ["#dfb2bf", "#cbd2d6", "#cbd2d6", "#cbd2d6"]
        horizontal(ax, a[metric], colors, limit, ticks, ".3f")
        ax.set_xticklabels([f"{t:.2f}" for t in ticks])
        text(x + 11.2, 13, title, ha="center", fontsize=6.9, linespacing=1.04)
        if i == 0:
            for j, label in enumerate(variant_names):
                ax.text(
                    -0.075,
                    j,
                    label,
                    transform=ax.get_yaxis_transform(),
                    ha="right",
                    va="center",
                    fontsize=6.55,
                    color=FULL if j == 0 else INK,
                    fontweight="bold" if j == 0 else "normal",
                    linespacing=1.04,
                )
    ax = ax_at(138, 18, 38, 27)
    horizontal(ax, b, rowcol, 40, [0, 10, 20, 30, 40], ".2f")
    ax.set_xlabel("Mean additional target PrSMs\nat 1% FDR", fontsize=6.7, labelpad=2)

    handles = [
        Line2D([], [], lw=1.6, color=COLORS[m], linestyle=STYLES[m], label=m)
        for m in (WOUT, LOC, BORO, MR)
    ]
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.5, 1 - 62 / H),
        bbox_transform=fig.transFigure,
        ncol=4,
        frameon=False,
        handlelength=2,
        columnspacing=1.8,
        handletextpad=0.5,
        fontsize=6.7,
    )
    heading(2, 71, "c", "ADE high-precision recall")
    heading(80, 71, "d", "ADE average precision")
    heading(129, 71, "e", "PrSM yield at 1% FDR")
    top, height = 77, 34
    ax = ax_at(10, top, 62, height)
    for m in (WOUT, LOC, MR, BORO):
        vals = curve.loc[m].sort_index()
        ax.step(
            vals.index,
            vals,
            where="post",
            color=COLORS[m],
            linestyle=STYLES[m],
            lw=1.8 if m == BORO else 1.35,
            zorder=4 if m == BORO else 3,
        )
    ax.set(
        xlim=(94.85, 99.15),
        ylim=(0, 15.5),
        xticks=[95, 96, 97, 98, 99],
        yticks=[0, 5, 10, 15],
        xlabel="Minimum required precision (%)",
        ylabel="Recall (%)",
    )
    ax.tick_params(pad=2)
    for x, dx, ha in [(95, 0, "left"), (99, 0, "right")]:
        vals = curve.xs(x, level="threshold")
        gain = 100 * (vals[BORO] / vals.drop(BORO).max() - 1)
        ax.annotate(
            f"+{gain:.1f}%",
            (x, vals[BORO]),
            xytext=(dx, 4 if x == 95 else 12),
            textcoords="offset points",
            ha=ha,
            va="bottom",
            fontsize=7.35,
            fontweight="bold",
            color=FULL,
        )

    order = [WOUT, LOC, MR, BORO]
    tick_names = {WOUT: "w/o\nboundary", LOC: "local\nboundary", MR: MR, BORO: BORO, "BCE": "BCE"}

    def categories(ax, order):
        ax.set_xticks(
            range(4),
            [tick_names[m] for m in order],
            rotation=31,
            ha="right",
            rotation_mode="anchor",
            fontsize=6.45,
            linespacing=0.96,
        )
        for t, m in zip(ax.get_xticklabels(), order):
            if m == BORO:
                t.set_color(FULL)
                t.set_fontweight("bold")
        ax.tick_params(axis="x", pad=3)

    ax = ax_at(88, top, 34, height)
    ax.set(xlim=(-0.52, 3.52), ylim=(64.5, 68), yticks=[65, 66, 67, 68], ylabel="AP (%)")
    ax.tick_params(axis="y", pad=2)
    ax.yaxis.labelpad = 2
    ax.bar(
        range(4),
        [ap[m] - 64.5 for m in order],
        bottom=64.5,
        width=0.67,
        color=[COLORS[m] for m in order],
    )
    for j, m in enumerate(order):
        ax.text(j, ap[m] + 0.055, f"{ap[m]:.2f}", ha="center", va="bottom", fontsize=6.4)
    categories(ax, order)
    axis_break(ax, 0.025)

    # Split the numeric scale so the negative mean is plotted at its real value.
    # The separate visible intervals are labelled on the left of panel e.
    order = [WOUT, LOC, "BCE", BORO]
    upper = ax_at(139, top, 37, 25.5)
    lower = ax_at(139, top + 27.7, 37, height - 27.7)
    for axis in (upper, lower):
        axis.set_xlim(-0.55, 3.55)
        axis.bar(range(4), [prsm[m] for m in order], width=0.64, color=[COLORS[m] for m in order])
        axis.tick_params(axis="y", labelsize=6, pad=1.4)
    upper.set_ylim(-3.5, 46)
    upper.set_yticks([0, 20, 40])
    upper.axhline(0, color=INK, lw=0.55)
    upper.tick_params(axis="x", bottom=False, labelbottom=False)
    upper.spines["bottom"].set_visible(False)
    lower.set_ylim(-972, -890)
    lower.set_yticks([-950])
    categories(lower, order)
    for j, m in enumerate(order):
        val = prsm[m]
        if val > 0:
            upper.text(j, val + 1.0, f"{val:.2f}", ha="center", va="bottom", fontsize=6.4)
        else:
            lower.text(
                j,
                val - 3,
                f"−{abs(val):.2f}",
                ha="center",
                va="top",
                fontsize=6.35,
                bbox=dict(fc="white", ec="none", pad=0.02),
            )
    axis_break(upper, 0)
    axis_break(lower, 1)
    # Draw break marks across the interrupted bar as well as on the axis.
    for axis, yfrac in [(upper, 0), (lower, 1)]:
        axis.plot(
            [0.73, 1.27],
            [yfrac, yfrac],
            transform=axis.get_xaxis_transform(),
            marker=None,
            color=INK,
            lw=0.5,
            clip_on=False,
        )
    text(127, top + height / 2, "Additional target PrSMs", rotation=90, ha="center", fontsize=6.6)
    save_figure(fig, STEM)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE, help="Source Data workbook")
    make(parser.parse_args().source)
