import numpy as np
import pandas as pd
from scipy.stats import t

def draw_regional_panel(fig, root, axes_mm, quiet, title, colors, styles, markers, band):
    source = root / 'data/source/controlled'
    stats = pd.read_csv(source / 'regional_gradient_mean_ci.csv', float_precision='round_trip')
    raw = pd.read_csv(root / 'data/source/controlled/score_gradient_per_dataset.csv', float_precision='round_trip')
    records = []
    for (seed, method), g in raw.groupby(['seed', 'method']):
        curve = g.set_index('nearest_sample_percent')['cumulative_absolute_gradient_percent'].sort_index()
        shares = np.diff(curve.loc[list(range(0, 101, 10))].to_numpy())
        np.testing.assert_allclose(shares.sum(), 100, rtol=0, atol=1e-10)
        records.extend(((seed, method, lo, share) for lo, share in zip(range(0, 100, 10), shares)))
    bins = pd.DataFrame(records, columns=['seed', 'method', 'region_start_percent', 'share'])
    expected = bins.groupby(['method', 'region_start_percent']).share.agg(['mean', 'std', 'count'])
    for row in stats.itertuples():
        check = expected.loc[row.method, row.region_start_percent]
        assert check['count'] == row.count == 20
        half = t.ppf(0.975, 19) * check['std'] / np.sqrt(20)
        np.testing.assert_allclose([row.mean, row.ci95_low, row.ci95_high], [check['mean'], check['mean'] - half, check['mean'] + half], rtol=0, atol=1e-11)
    main = axes_mm(fig, 15, 63, 84, 42)
    quiet(main)
    title(fig, 15, 109, 'c', 'Score-gradient allocation')
    labels = [f'{lo}–{lo + 10}' for lo in range(0, 100, 10)]
    plotted = []
    main.axvspan(-0.49, 0.49, color=band, zorder=0)
    for method in ['BORO', 'BCE', 'Focal']:
        s = stats.loc[stats.method.eq(method)].sort_values('region_start_percent')
        x = np.arange(10, dtype=float)
        y = s['mean'].to_numpy()
        err = np.vstack([y - s.ci95_low.to_numpy(), s.ci95_high.to_numpy() - y])
        obj = main.errorbar(x, y, yerr=err, color=colors[method], linestyle=styles[method], linewidth=1.15, marker=markers[method], markersize=3.3, markeredgewidth=0.55, markerfacecolor='white', elinewidth=0.65, capsize=1.3, capthick=0.65, zorder=4 if method == 'BORO' else 3)
        np.testing.assert_array_equal(obj.lines[0].get_ydata(), y)
        for row in s.itertuples():
            plotted.append(dict(panel='line', method=method, lower_percentile=row.region_start_percent, upper_percentile=row.region_end_percent, mean=row.mean, ci95_low=row.ci95_low, ci95_high=row.ci95_high))
    main.set(xlim=(-0.65, 9.65), ylim=(0, 45), yticks=[0, 10, 20, 30, 40], xticks=range(10), xticklabels=labels, xlabel='Distance to boundary (percentile)', ylabel='Gradient contribution (%)')
    approved = pd.read_csv(source / 'regional_gradient_plotted_values.csv', float_precision='round_trip')
    approved = approved.loc[approved.panel.eq('line')].reset_index(drop=True)
    pd.testing.assert_frame_equal(pd.DataFrame(plotted), approved, check_exact=True)
    gradient10 = stats.loc[stats.region_start_percent.eq(0)].set_index('method')['mean'].to_dict()
    return (gradient10, {})
