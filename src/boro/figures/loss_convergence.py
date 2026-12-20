from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import statistics
import tempfile

ROOT = Path(__file__).resolve().parents[3]


def load_inputs():
    config = json.loads((ROOT / 'experiments/loss_convergence.json').read_text(encoding='utf-8'))
    source = ROOT / config['data']['path']
    if hashlib.sha256(source.read_bytes()).hexdigest() != config['data']['sha256']:
        raise ValueError('Training-loss data checksum mismatch')
    with source.open(newline='', encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != config['data']['rows']:
        raise ValueError('Unexpected number of training-loss rows')
    expected = {
        (domain, seed, epoch)
        for domain, spec in config['series'].items()
        for seed, length in zip(spec['seeds'], spec['epochs_per_seed'])
        for epoch in range(1, length + 1)
    }
    observed = set()
    for row in rows:
        row['seed'] = int(row['seed'])
        row['epoch'] = int(row['epoch'])
        row['average_training_loss'] = float(row['average_training_loss'])
        key = (row['domain'], row['seed'], row['epoch'])
        if key in observed or key not in expected:
            raise ValueError('Unexpected or duplicate epoch record')
        observed.add(key)
        spec = config['series'][row['domain']]
        if (not math.isfinite(row['average_training_loss'])
                or int(row['updates']) != spec['updates_per_epoch']
                or row['aggregation'] != spec['epoch_aggregation']):
            raise ValueError('Invalid loss record or epoch aggregation')
    if observed != expected:
        raise ValueError('Missing epoch records')
    return config, rows


def mean_trajectories(config, rows):
    trajectories = {}
    for domain, spec in config['series'].items():
        trajectory = []
        for epoch in range(1, max(spec['epochs_per_seed']) + 1):
            values = [r['average_training_loss'] for r in rows
                      if r['domain'] == domain and r['epoch'] == epoch]
            trajectory.append({'epoch': epoch, 'n_seeds': len(values),
                               'mean_training_loss': statistics.mean(values)})
        trajectories[domain] = trajectory
    return trajectories


def make_figure(config, trajectories):
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    style = config['figure']
    ink = style['ink']
    mpl.rcParams.update({
        'font.family': 'serif', 'font.serif': [style['font_family'], 'STIXGeneral', 'DejaVu Serif'], 'font.size': style['font_size_pt'],
        'axes.labelsize': style['label_size_pt'], 'xtick.labelsize': style['tick_size_pt'],
        'ytick.labelsize': style['tick_size_pt'], 'axes.linewidth': style['spine_width_pt'],
        'mathtext.fontset': 'stix', 'svg.fonttype': 'none', 'pdf.fonttype': 42,
        'svg.hashsalt': 'boro-loss-convergence', 'axes.unicode_minus': False,
        'text.color': ink, 'axes.labelcolor': ink, 'axes.edgecolor': ink,
        'xtick.color': ink, 'ytick.color': ink, 'figure.facecolor': 'white',
        'axes.facecolor': 'white', 'savefig.facecolor': 'white',
    })
    width, height = style['dimensions_mm']
    fig, axes = plt.subplots(1, 2, figsize=(width / 25.4, height / 25.4))
    fig.subplots_adjust(**style['layout'])
    for ax, panel in zip(axes, style['panels']):
        points = trajectories[panel['domain']]
        ax.set_title(panel['title'], fontsize=style['title_size_pt'], pad=5)
        ax.set_xlabel(style['x_label'], labelpad=2)
        ax.set(xlim=panel['x_limits'], ylim=panel['y_limits'],
               xticks=panel['x_ticks'], yticks=panel['y_ticks'])
        ax.grid(False)
        ax.tick_params(direction='in', top=True, right=True,
                       width=style['tick_width_pt'], length=2.5, pad=2)
        ax.plot([p['epoch'] for p in points], [p['mean_training_loss'] for p in points],
                color=style['colors'][panel['domain']], lw=style['line_width_pt'],
                marker='o', ms=style['marker_size_pt'], mew=style['marker_edge_width_pt'])
    axes[0].set_ylabel(style['y_label'], labelpad=3)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for item in fig.findobj(mpl.text.Text):
        if item.get_visible() and item.get_text():
            box = item.get_window_extent(renderer)
            if not (box.x0 >= -1 and box.y0 >= -1
                    and box.x1 <= fig.bbox.width + 1 and box.y1 <= fig.bbox.height + 1):
                raise ValueError('Text outside figure: ' + item.get_text())
    return fig


def render():
    config, rows = load_inputs()
    trajectories = mean_trajectories(config, rows)
    style = config['figure']
    with tempfile.TemporaryDirectory(prefix='boro_loss_plot_') as cache:
        os.environ['MPLCONFIGDIR'] = cache
        os.environ['MPLBACKEND'] = 'Agg'
        import matplotlib.pyplot as plt
        with plt.rc_context():
            fig = make_figure(config, trajectories)
            outputs = {}
            for extension in ('pdf', 'svg', 'png'):
                if extension == 'pdf':
                    metadata = {'Creator': None, 'Producer': None, 'CreationDate': None}
                elif extension == 'svg':
                    metadata = {'Creator': None, 'Date': None, 'Format': None, 'Type': None}
                else:
                    metadata = {'Software': None}
                stream = io.BytesIO()
                fig.savefig(stream, format=extension, dpi=style['dpi'], metadata=metadata)
                outputs[style['stem'] + '.' + extension] = stream.getvalue()
            plt.close(fig)
    return outputs, trajectories


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--overwrite', action='store_true', help='Replace the existing figure exports')
    args = parser.parse_args()
    config, _ = load_inputs()
    destination = Path(os.environ.get('BORO_FIGURE_OUTPUT', str(ROOT / 'results/figures')))
    if not args.overwrite and any((destination / (config['figure']['stem'] + '.' + ext)).exists()
                                 for ext in ('pdf', 'svg', 'png')):
        parser.error('Use --overwrite to replace the existing figure exports')
    outputs, _ = render()
    destination.mkdir(parents=True, exist_ok=True)
    for name, data in outputs.items():
        (destination / name).write_bytes(data)
    print('Generated ADE and Controlled mean loss curves: PDF, SVG and PNG.')


if __name__ == '__main__':
    main()
