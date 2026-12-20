"""Supplementary Fig. 2. PrSM rescoring under shared Adam updates."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, FixedLocator
from matplotlib.text import Text
import numpy as np
import pandas as pd

from ._nc_source import blocks, SOURCE, save_figure

STEM = "supp_prsm_shared_adam"
METHODS = ["BCE", "Focal", "Class-Balanced", "pAUC", "IMMAX", "STACO", "BORO"]
SEEDS = [1729, 3407, 4969, 7919, 8256]
LOW_SEEDS = [4969, 7919]
COLORS = dict(
    zip(METHODS, ["#9B6A9A", "#B69AC5", "#AFC2D6", "#78AFC7", "#5E9E8D", "#71879C", "#D74370"])
)
SPECIES = ["Human", "FB_TeO", "PS", "TM", "AH", "AT", "Yeast"]
DISPLAY = {
    "Human": "Human (seen)",
    "FB_TeO": "FB–TeO (seen)",
    "PS": "PS (unseen)",
    "TM": "TM (unseen)",
    "AH": "AH (unseen)",
    "AT": "AT (unseen)",
    "Yeast": "Yeast (unseen)",
    "Overall": "Overall",
    "Seen": "Seen-species held-out",
    "Unseen": "Unseen-species transfer",
}
BAND = "#FBF0F4"
H, W = 214, 180


def seed_means(source):
    """Recompute each plotted mean using only the shared-Adam file-level counts."""
    a, b, c, raw = blocks("Supplementary Fig 2", ("Method",), source)
    if [len(t) for t in (a, b, c, raw)] != [245, 105, 105, 3675]:
        raise ValueError("Unexpected size of the shared-Adam tables")
    threshold = "FDR threshold (fraction)"
    if raw.duplicated(["Method", "Seed", "Dataset ID", threshold]).any():
        raise ValueError("Duplicate method, seed, dataset and FDR combination")
    diff = raw["Targets"] - raw["TopPIC targets"]
    np.testing.assert_array_equal(diff, raw["Additional targets"])
    raw = raw.rename(columns={"Method": "method", "Seed": "seed", threshold: "fdr"})
    if not raw.groupby(["method", "seed", "fdr"])["Dataset ID"].nunique().eq(35).all():
        raise ValueError("Incomplete dataset coverage")
    by_species = raw.assign(group=raw["Species"])
    by_group = raw.assign(
        group=raw["Regime"].map(
            {"species-represented held-out": "Seen", "unseen-species transfer": "Unseen"}
        )
    )
    if by_group.group.isna().any():
        raise ValueError("Unrecognized held-out dataset group")
    joint = pd.concat([by_species, by_group, raw.assign(group="Overall")])
    keys = ["group", "method", "seed", "fdr"]
    means = joint.groupby(keys)["Additional targets"].agg(
        n_files="size", mean_additional_targets="mean"
    )
    published = pd.concat([a, b, c]).rename(
        columns={"Group": "group", "Method": "method", "Seed": "seed", threshold: "fdr"}
    )
    # The overall 1% FDR observations are shown in both panels b and c.
    for table in (a, b, c):
        if table.duplicated(["Group", "Method", "Seed", threshold]).any():
            raise ValueError("Duplicate method, seed, group and FDR within a panel")
    check = means.loc[pd.MultiIndex.from_frame(published[keys])]
    np.testing.assert_array_equal(check.n_files.to_numpy(), published.Datasets.to_numpy())
    np.testing.assert_allclose(
        check.mean_additional_targets.to_numpy(),
        published["Mean additional targets"].to_numpy(),
        rtol=0,
        atol=1e-9,
    )
    return means.reset_index()


def make(source):
    df = seed_means(source)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 6.5,
            "axes.labelsize": 6.7,
            "axes.titlesize": 6.7,
            "xtick.labelsize": 5.8,
            "ytick.labelsize": 5.8,
            "legend.fontsize": 6.5,
            "axes.linewidth": 0.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2,
            "ytick.major.size": 0,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "text.color": "#262626",
            "axes.labelcolor": "#262626",
            "xtick.color": "#555E65",
            "ytick.color": "#555E65",
        }
    )
    assert set(df.method) == set(METHODS)
    assert set(df.seed) == set(SEEDS)
    assert df.groupby(["group", "fdr", "method"]).size().eq(5).all()
    assert df.mean_additional_targets.notna().all()
    assert np.isfinite(df.mean_additional_targets).all()
    fig = plt.figure(figsize=(W / 25.4, H / 25.4), dpi=200)
    export_rows = []

    def axes(x, y, w, h):
        return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])

    def text(x, y, s, **kw):
        return fig.text(x / W, 1 - y / H, s, **kw)

    def clean(ax):
        for sp in ["left", "bottom"]:
            ax.spines[sp].set_color("#929AA1")
            ax.spines[sp].set_linewidth(0.5)
        ax.tick_params(axis="both", pad=2)

    def values(sub, m):
        z = sub[sub.method.eq(m)].sort_values("seed")
        assert z.seed.tolist() == SEEDS
        return z.mean_additional_targets.to_numpy(dtype=float)

    def draw_box(ax, vals, pos, method, horizontal):
        result = ax.boxplot(
            [vals],
            positions=[pos],
            vert=not horizontal,
            widths=0.50 if horizontal else 0.20,
            patch_artist=True,
            manage_ticks=False,
            showfliers=False,
            whis=1.5,
            boxprops=dict(
                facecolor=COLORS[method],
                edgecolor=COLORS[method],
                linewidth=0.65,
                alpha=1 if horizontal else 0.65,
            ),
            medianprops=dict(color="#333333", linewidth=0.80 if horizontal else 0.7),
            whiskerprops=dict(color="#707780", linewidth=0.6),
            capprops=dict(color="#707780", linewidth=0.6),
        )
        actual = (
            result["medians"][0].get_xdata() if horizontal else result["medians"][0].get_ydata()
        )
        assert np.allclose(actual, np.median(vals))

    def break_x(left, right):
        # Mark the omitted x interval along the bottom axis only.
        for ax, edge in [(left, 1), (right, 0)]:
            for yy in [0]:
                ax.plot(
                    [edge - 0.024, edge + 0.024],
                    [yy - 0.012, yy + 0.012],
                    transform=ax.transAxes,
                    color="#707780",
                    lw=0.65,
                    clip_on=False,
                    zorder=8,
                )

    def break_y(top, bottom):
        for ax, edge in [(top, 0), (bottom, 1)]:
            for xx in [0, 1]:
                ax.plot(
                    [xx - 0.004, xx + 0.004],
                    [edge - 0.045, edge + 0.045],
                    transform=ax.transAxes,
                    color="#707780",
                    lw=0.65,
                    clip_on=False,
                    zorder=8,
                )

    def inside(vals, lim):
        return (vals >= lim[0]) & (vals <= lim[1])

    def horizontal(x, y, w, h, group, labels=False):
        sub = df[df.group.eq(group) & np.isclose(df.fdr, 0.01)].copy()
        assert len(sub) == 35
        lowmask = sub.method.eq("pAUC") & sub.seed.isin(LOW_SEEDS)
        tails = sub.loc[lowmask, "mean_additional_targets"].to_numpy()
        body = sub.loc[~lowmask, "mean_additional_targets"].to_numpy()
        lowpad = max(1.5, 0.025 * abs(tails.mean()), 0.3 * np.ptp(tails))
        bodypad = max(0.8, 0.09 * np.ptp(body))
        lowlim = (float(tails.min() - lowpad), float(tails.max() + lowpad))
        hilim = (float(body.min() - bodypad), float(body.max() + bodypad))
        assert lowlim[1] < hilim[0]
        gap = 2.0
        lw = (w - gap) * 0.21
        left = axes(x, y, lw, h)
        right = axes(x + lw + gap, y, w - lw - gap, h)
        for ax, lim in [(left, lowlim), (right, hilim)]:
            clean(ax)
            ax.axhspan(-0.5, 0.5, color=BAND, zorder=0)
            ax.set_xlim(*lim)
            ax.set_ylim(-0.6, 6.6)
            ax.set_yticks(range(7))
        left.set_yticklabels(
            [m.replace("Class-Balanced", "Class-\nBalanced") for m in METHODS[::-1]]
            if labels
            else [""] * 7
        )
        if labels:
            left.get_yticklabels()[0].set_color(COLORS["BORO"])
            left.get_yticklabels()[0].set_weight("bold")
        left.tick_params(axis="y", pad=3, length=0)
        right.set_yticklabels([""] * 7)
        right.spines["left"].set_visible(False)
        left.xaxis.set_major_locator(FixedLocator([float(np.round(tails.mean()))]))
        right.xaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
        right.set_xticks([v for v in right.get_xticks() if hilim[0] <= v <= hilim[1]])
        count = 0
        for i, m in enumerate(METHODS):
            v = values(sub, m)
            pos = 6 - i
            lm, hm = inside(v, lowlim), inside(v, hilim)
            assert ((lm.astype(int) + hm.astype(int)) == 1).all(), (group, m, v, lowlim, hilim)
            jitter = pos + np.linspace(-0.16, 0.16, 5)
            for ax, visible in [(left, lm), (right, hm)]:
                draw_box(ax, v, pos, m, True)
                # Plot each point on exactly one axis; never omit or duplicate a seed.
                ax.scatter(
                    v[visible],
                    jitter[visible],
                    s=6.8,
                    facecolor="white",
                    edgecolor="#65717C",
                    linewidth=0.4,
                    zorder=5,
                )
            count += int(lm.sum() + hm.sum())
        break_x(left, right)
        assert count == 35
        export_rows.append(sub.assign(figure_panel="a" if group in SPECIES else "b"))
        return sub

    # a: seven species; the eighth grid cell contains only the common method legend.
    for j, g in enumerate(SPECIES):
        row, col = divmod(j, 4)
        x = 22 + col * 40
        y = 13 + row * 42
        horizontal(x, y, 34, 28, g, col == 0)
        text(x + 17, y - 5, DISPLAY[g], ha="center", va="center", fontsize=6.7)
    text(4, 6, "a", fontsize=9, fontweight="bold", va="center")
    text(
        99, 90, "Additional target PrSMs per file at 1% FDR", ha="center", va="center", fontsize=6.8
    )
    legend = axes(147, 53, 29, 31)
    legend.axis("off")
    legend.legend(
        handles=[Patch(facecolor=COLORS[m], edgecolor=COLORS[m], label=m) for m in METHODS],
        loc="upper left",
        fontsize=6.4,
        handlelength=1.35,
        handleheight=0.75,
        labelspacing=0.46,
        borderaxespad=0,
        handletextpad=0.65,
    )

    # b: annotated effects are differences between five-seed means, versus the best mean baseline.
    for j, g in enumerate(["Overall", "Seen", "Unseen"]):
        x = 22 + j * 52.5
        sub = horizontal(x, 112, 48.5, 29, g, j == 0)
        text(x + 24.25, 100, DISPLAY[g], ha="center", va="center", fontsize=7)
        means = sub.groupby("method").mean_additional_targets.mean()
        baseline = means.drop("BORO").idxmax()
        delta = float(means["BORO"] - means[baseline])
        pct = float(100 * delta / means[baseline])
        text(
            x + 24.25,
            106,
            f"{delta:+.2f} ({pct:+.1f}%)",
            ha="center",
            va="center",
            fontsize=6.6,
            fontweight="bold",
            color=COLORS["BORO"],
        )
    text(4, 100, "b", fontsize=9, fontweight="bold", va="center")
    text(
        99,
        149,
        "Additional target PrSMs per file at 1% FDR",
        ha="center",
        va="center",
        fontsize=6.8,
    )

    # c: a vertical broken axis retains the low pAUC seeds at each FDR.
    csub = df[df.group.eq("Overall")].copy()
    lowmask = csub.method.eq("pAUC") & csub.seed.isin(LOW_SEEDS)
    lows = csub.loc[lowmask, "mean_additional_targets"].to_numpy()
    body = csub.loc[~lowmask, "mean_additional_targets"].to_numpy()
    lo = (float(lows.min() - 15), float(lows.max() + 15))
    hi = (float(max(0, body.min() - 4)), float(body.max() + 4))
    assert lo[1] < hi[0]
    top = axes(22, 161, 153.5, 25)
    bottom = axes(22, 188.5, 153.5, 9)
    for ax, lim in [(top, hi), (bottom, lo)]:
        clean(ax)
        ax.set_xlim(-1.15, 7.15)
        ax.set_ylim(*lim)
        for xx in [1.5, 4.5]:
            ax.axvline(xx, color="#E3E6E9", lw=0.5, zorder=0)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
        ax.set_yticks([v for v in ax.get_yticks() if lim[0] <= v <= lim[1]])
    top.spines["bottom"].set_visible(False)
    top.set_xticks([])
    bottom.set_xticks([0, 3, 6], ["0.5", "1", "2"])
    bottom.set_xlabel("Target–decoy FDR (%)", labelpad=3)
    centers = np.arange(3) * 3
    offsets = np.linspace(-0.85, 0.85, 7)
    boro_x, boro_y = [], []
    for j, t in enumerate([0.005, 0.01, 0.02]):
        sub = csub[np.isclose(csub.fdr, t)]
        assert len(sub) == 35
        for i, m in enumerate(METHODS):
            v = values(sub, m)
            pos = centers[j] + offsets[i]
            lm, hm = inside(v, lo), inside(v, hi)
            assert ((lm.astype(int) + hm.astype(int)) == 1).all()
            jitter = pos + np.linspace(-0.045, 0.045, 5)
            for ax, visible in [(bottom, lm), (top, hm)]:
                draw_box(ax, v, pos, m, False)
                ax.scatter(
                    jitter[visible],
                    v[visible],
                    s=6.8,
                    marker="D",
                    facecolor=COLORS[m],
                    edgecolor="#424B53",
                    linewidth=0.3,
                    zorder=5,
                )
            if m == "BORO":
                boro_x.append(pos)
                boro_y.append(float(np.median(v)))
        export_rows.append(sub.assign(figure_panel="c"))
    top.plot(boro_x, boro_y, color=COLORS["BORO"], lw=1, zorder=3)
    break_y(top, bottom)
    text(4, 159, "c", fontsize=9, fontweight="bold", va="center")
    text(
        6,
        179,
        "Additional target PrSMs\n(per file)",
        ha="center",
        va="center",
        rotation=90,
        fontsize=6.5,
    )

    # Match the points in all three panels to the submitted per-seed tables.
    plotted = pd.concat(export_rows, ignore_index=True)
    assert len(plotted) == 455
    assert plotted.groupby(["figure_panel", "group", "fdr", "method"]).size().eq(5).all()
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    outside = []
    for artist in fig.findobj(Text):
        if artist.get_visible() and artist.get_text().strip():
            b = artist.get_window_extent(renderer)
            if (
                b.x0 < -0.5
                or b.y0 < -0.5
                or b.x1 > fig.bbox.width + 0.5
                or b.y1 > fig.bbox.height + 0.5
            ):
                outside.append(artist.get_text())
    assert not outside, outside
    save_figure(fig, STEM)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE, help="Source Data workbook")
    make(parser.parse_args().source)
