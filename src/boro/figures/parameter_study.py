from __future__ import annotations
import argparse
import io
import re
import math
import os
from pathlib import Path
import statistics as st
import tempfile
from boro.controlled.parameter_study.project import path, load_study, result_rows

def require(ok, message):
    if not ok:
        raise ValueError(message)

def coordinates(study, rows):
    values = {(r['config_id'], r['seed']): r['test_r95'] for r in rows}
    seeds = study['seeds']
    def mean(config_id):
        return 100 * st.mean(values[(config_id, seed)] for seed in seeds)
    core = study['figures']['core_parameters']
    focal = mean(core['focal_config_id'])
    a = [dict(axis_field=p['field'], panel_label=p['panel_label'],
              levels=p['levels'], mean_percent=[mean(cid) for cid in p['config_ids']],
              Focal_mean_percent=focal, default=p['default'], x_scale=p['x_scale'])
         for p in core['panels']]
    margin = study['figures']['margin_learning_rates']
    b = [dict(condition=condition, initial_margin=margin['contract']['x_levels'],
              R95_mean_percent=[mean(cid) for cid in margin['config_ids'][condition]], independent_N=5)
         for condition in margin['contract']['conditions']]
    return a, b

LABELS={'lr_1e-6':r'$\eta_m=10^{-6}$','lr_1e-5':r'$\eta_m=10^{-5}$','lr_1e-4':r'$\eta_m=10^{-4}$','fixed':r'Fixed $m$'}
MARKERS={'lr_1e-6':'o','lr_1e-5':'^','lr_1e-4':'D','fixed':'s'}

def draw_core(d, coordinates):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullLocator
    from matplotlib.patches import ConnectionPatch
    style = d['style']
    ink = style['ink']
    mpl.rcParams.update({'font.family': 'serif', 'font.serif': [style['font_family'], 'STIXGeneral', 'DejaVu Serif'], 'font.size': 7.2,
        'mathtext.fontset': 'stix', 'axes.linewidth': .5, 'axes.labelsize': 7.5,
        'xtick.labelsize': 7, 'ytick.labelsize': 7, 'pdf.fonttype': 42,
        'svg.fonttype': 'none', 'axes.unicode_minus': False,
        'text.color': ink, 'axes.labelcolor': ink, 'axes.edgecolor': ink,
        'xtick.color': ink, 'ytick.color': ink})
    width, height = d['main_dimensions_mm']
    layout = d['layout']
    fig = plt.figure(figsize=(width/25.4, height/25.4), facecolor='white')
    grid = fig.add_gridspec(layout['rows'], layout['columns'], left=layout['left'],
        right=layout['right'], bottom=layout['bottom_margin_mm']/height,
        top=1-layout['top_margin_mm']/height, wspace=layout['wspace'], hspace=layout['hspace'])
    panel_axes, cells, physical_sizes = [], [], []

    def base_axis(ax, left_labels):
        ax.set_ylim(0, 12)
        ax.set_yticks(range(0, 13, 2))
        ax.tick_params(direction='in', top=True, right=True, labelleft=left_labels,
                       length=2.5, width=.45, pad=3)
        ax.grid(False)
        ax.set_facecolor('white')
        for spine in ax.spines.values():
            spine.set_color(ink)
            spine.set_linewidth(.5)
            spine.set_visible(True)

    def positive_axis(ax, levels, values, default):
        ax.set_xscale('log', base=2)
        ax.set_xlim(min(levels)/1.2, max(levels)*1.2)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticks(levels, [f'{q:g}' for q in levels])
        ax.plot(levels, values, color=style['BORO'], lw=.6, marker='o', ms=2.2, mew=.45)
        k = levels.index(default)
        ax.scatter([levels[k]], [values[k]], s=4.4**2, facecolors='none',
                   edgecolors=style['BORO'], linewidths=.45, zorder=5)

    for i, (panel, coordinate) in enumerate(zip(d['panels'], coordinates)):
        cell = grid[i//2, i%2]
        bounds = cell.get_position(fig)
        cells.append(bounds)
        size = [bounds.width*width, bounds.height*height]
        physical_sizes.append(size)
        require(all(abs(a-b)<1e-9 for a,b in zip(size, layout['reference_panel_mm'])),
                'Panel physical size differs from the configured layout')
        if panel['x_scale'] == 'zero_linear_then_log2':
            split = cell.subgridspec(1, 2, width_ratios=[.16, .84], wspace=.12)
            zero = fig.add_subplot(split[0])
            positive = fig.add_subplot(split[1], sharey=zero)
            base_axis(zero, True)
            base_axis(positive, False)
            zero.set_xlim(-.5, .5)
            zero.set_xticks([0], ['0'])
            zero.plot([0], [coordinate['mean_percent'][0]], color=style['BORO'],
                      ls='none', marker='o', ms=2.2, mew=.45)
            positive_axis(positive, panel['levels'][1:], coordinate['mean_percent'][1:], panel['default'])
            zero.spines['right'].set_visible(False)
            zero.tick_params(right=False)
            positive.spines['left'].set_visible(False)
            positive.tick_params(left=False)
            for ax, x in [(zero, 1), (positive, 0)]:
                for y in (0, 1):
                    ax.plot([x], [y], transform=ax.transAxes, marker=[(-1,-.6),(1,.6)],
                            ms=4, mew=.45, color=ink, ls='none', clip_on=False)
            focal = coordinate['Focal_mean_percent']
            for endpoints, color, linestyle, order in [
                (((0, coordinate['mean_percent'][0]), (panel['levels'][1], coordinate['mean_percent'][1])),
                 style['BORO'], '-', 4),
                (((zero.get_xlim()[0], focal), (positive.get_xlim()[1], focal)),
                 style['Focal'], (0, (4, 2.5)), 3)]:
                fig.add_artist(ConnectionPatch(xyA=endpoints[0], xyB=endpoints[1],
                    coordsA='data', coordsB='data', axesA=zero, axesB=positive,
                    arrowstyle='-', connectionstyle='arc3,rad=0', shrinkA=0, shrinkB=0,
                    color=color, linewidth=.6, linestyle=linestyle, clip_on=False,
                    zorder=order, capstyle='butt'))
            zero.set_ylabel('Recall@P95 (%)', labelpad=4)
            zero.set_title(panel['panel_label']+'  '+panel['title'], loc='left',
                           fontsize=7.5, fontweight='bold', pad=6)
            positive.set_title(panel['fixed_condition'], loc='right', fontsize=7.5, pad=6)
            positive.set_xlabel(r'Current-term weight, $\lambda_c$', fontsize=9, labelpad=5)
            positive.xaxis.label.set_x((bounds.x0+bounds.width/2-positive.get_position().x0)
                                      /positive.get_position().width)
            panel_axes.append([zero, positive])
        else:
            ax = fig.add_subplot(cell)
            base_axis(ax, i%2==0)
            levels = panel['levels']
            if panel['x_scale'] == 'ordered_categories_connected':
                x = list(range(len(levels)))
                ax.set_xlim(-.35, len(x)-.65)
                ax.set_xticks(x, [q if q=='all' else f'{q:g}' for q in levels])
                ax.plot(x, coordinate['mean_percent'], color=style['BORO'], lw=.6,
                        marker='o', ms=2.2, mew=.45)
                k = levels.index(panel['default'])
                ax.scatter([x[k]], [coordinate['mean_percent'][k]], s=4.4**2,
                           facecolors='none', edgecolors=style['BORO'], linewidths=.45, zorder=5)
            else:
                positive_axis(ax, levels, coordinate['mean_percent'], panel['default'])
            if panel['field'] == 'lower_band':
                plt.setp(ax.get_xticklabels(), rotation=25, ha='right', rotation_mode='anchor')
            ax.axhline(coordinate['Focal_mean_percent'], color=style['Focal'], lw=.6,
                       ls=(0, (4, 2.5)))
            ax.set_ylabel('Recall@P95 (%)' if i%2==0 else '', labelpad=4)
            ax.set_xlabel(r'History-term weight, $\lambda_h$' if panel['field']=='history_pair_weight'
                          else panel['symbol'], fontsize=9, labelpad=5)
            ax.set_title(panel['panel_label']+'  '+panel['title'], loc='left',
                         fontsize=7.5, fontweight='bold', pad=6)
            if 'fixed_condition' in panel:
                ax.set_title(panel['fixed_condition'], loc='right', fontsize=7.5, pad=6)
            require(list(ax.lines[0].get_ydata())==coordinate['mean_percent'], 'Drawn coordinates differ')
            panel_axes.append([ax])
    handles = [Line2D([0],[0], color=style['BORO'], lw=.6, marker='o', ms=2.2, label='BORO'),
        Line2D([0],[0], color=style['Focal'], lw=.6, ls=(0,(4,2.5)), label='Focal (fixed)'),
        Line2D([0],[0], color=style['BORO'], ls='none', marker='o', mfc='none',
               ms=4.4, mew=.45, label='BORO default')]
    legend = fig.legend(handles=handles, loc='upper center',
        bbox_to_anchor=(.53, 1-layout['legend_top_margin_mm']/height), ncol=3,
        fontsize=7.5, columnspacing=1.8, handlelength=2.3, frameon=True)
    frame = legend.get_frame()
    frame.set_boxstyle('square', pad=.15)
    frame.set_linewidth(.45)
    frame.set_edgecolor(ink)
    frame.set_facecolor('white')
    frame.set_alpha(1)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for text in fig.findobj(mpl.text.Text):
        if text.get_visible() and text.get_text():
            b = text.get_window_extent(renderer)
            require(b.x0>=-1 and b.y0>=-1 and b.x1<=fig.bbox.width+1 and b.y1<=fig.bbox.height+1,
                    'Text clipped: '+text.get_text())
    for axes in panel_axes:
        for ax in axes:
            require(not legend.get_window_extent(renderer).overlaps(ax.get_tightbbox(renderer)),
                    'Legend overlaps panel')
    require(len(fig.axes)==7 and len(fig.artists)==2, 'Unexpected axes or zero-axis connectors')
    fig._boro_panel_axes = panel_axes
    fig._boro_panel_cells = cells
    return fig, dict(passed=True, dimensions_mm=[width,height], panels=6, physical_axes=7,
        mean_points=33, layout='3x2', panel_outer_dimensions_mm=physical_sizes,
        original_four_panel_mm_preserved=True, added_weight_panel_mm_equal=True,
        y_limits_percent=[0,12], K64_to_all_connected=True, alpha_zero_omitted=True,
        current_zero_separate_linear_axis=True, current_zero_to_positive_connected=True,
        Focal_across_zero_axis_connected=True, initial_margin_panel_present=False,
        legend_outside_panels=True, text_bounds_passed=True,
        grid=False, CI=False, inset=False, smoothing=False, footer=False)


def draw_margin(contract,coordinates):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator
    ink=contract['ink']
    mpl.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','STIXGeneral','DejaVu Serif'],'font.size':7.2,'mathtext.fontset':'stix','axes.labelsize':8,
        'xtick.labelsize':7,'ytick.labelsize':7,'axes.linewidth':.5,'pdf.fonttype':42,'svg.fonttype':'none','axes.unicode_minus':False,
        'text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':ink,
        'xtick.color':ink,'ytick.color':ink})
    fig,ax=plt.subplots(figsize=(110/25.4,70/25.4),facecolor='white');fig.subplots_adjust(left=.14,right=.98,bottom=.19,top=.80)
    levels=contract['x_levels'];ax.set_xscale('log',base=2);ax.set_xlim(min(levels)/1.20,max(levels)*1.20)
    ax.set_xticks(levels,[f'{v:g}' for v in levels]);ax.xaxis.set_minor_locator(NullLocator())
    peak=max(v for c in coordinates for v in c['R95_mean_percent']);upper=12 if peak<12 else 2*(math.floor(peak/2)+2)
    require(contract['y_limits_percent']==[0,12] and contract['y_upper_extension']=='if max(mean)>=12: upper=2*(floor(max(mean)/2)+2)','Unregistered y extension rule')
    ax.set_ylim(0,upper);ax.set_yticks(range(0,int(upper)+1,2));ax.set_xlabel(r'Initial margin, $m_0$',labelpad=4);ax.set_ylabel('Recall@P95 (%)',labelpad=4)
    for c in coordinates:
        condition=c['condition'];ax.plot(levels,c['R95_mean_percent'],color=contract['colors'][condition],
            linestyle=(0,(4,2.5)) if condition=='fixed' else '-',marker=MARKERS[condition],
            linewidth=contract['line_width_pt'],markersize=contract['marker_size_pt'],markeredgewidth=.45,label=LABELS[condition])
    ax.set_facecolor('white');ax.grid(False,which='both');ax.tick_params(direction='in',top=True,right=True,length=2.5,width=.45,pad=3)
    for spine in ax.spines.values():spine.set_linewidth(.5);spine.set_color(ink)
    handles,labels=ax.get_legend_handles_labels();legend=fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.55,.995),ncol=2,
        fontsize=7.2,frameon=True,columnspacing=1.8,handlelength=2.3,handletextpad=.7)
    frame=legend.get_frame();frame.set_boxstyle('square',pad=.15);frame.set_edgecolor(ink);frame.set_facecolor('white');frame.set_alpha(1);frame.set_linewidth(.45)
    fig.canvas.draw();renderer=fig.canvas.get_renderer()
    for text in fig.findobj(mpl.text.Text):
        if text.get_visible() and text.get_text():
            b=text.get_window_extent(renderer);require(b.x0>=-1 and b.y0>=-1 and b.x1<=fig.bbox.width+1 and b.y1<=fig.bbox.height+1,'Text outside figure: '+text.get_text())
    require(not legend.get_window_extent(renderer).overlaps(ax.get_window_extent(renderer)),'Legend overlaps data axes')
    require(len(fig.axes)==1 and len(ax.lines)==4 and not ax.collections and not ax.child_axes,'Unexpected interval/band/inset artists')
    for line,c in zip(ax.lines,coordinates):
        require(list(line.get_xdata())==levels and list(line.get_ydata())==c['R95_mean_percent'],'Drawn point coordinates differ')
        require(all(0<=v<upper for v in c['R95_mean_percent']),'Y limits clip an observed mean')
    return fig,dict(dimensions_mm=[110,70],x_scale='log2_actual_values',x_limits=list(ax.get_xlim()),x_ticks=levels,
        y_limits_percent=[0,upper],y_extension_used=upper!=12,line_count=4,point_count=20,
        grid=False,inset=False,smoothing=False,CI=False,legend_outside_axes=True,canvas_text_bounds_passed=True,
        fixed_line='gray dashed squares',Focal=False)

def main():
    parser = argparse.ArgumentParser(description='Reproduce the two final test-set parameter figures.')
    parser.add_argument('--overwrite', action='store_true', help='Replace existing figures')
    args = parser.parse_args()
    study = load_study()
    rows = result_rows()
    core, margin = coordinates(study, rows)
    output = Path(os.environ.get('BORO_FIGURE_OUTPUT', str(path('results/figures'))))
    with tempfile.TemporaryDirectory(prefix='boro_plot_') as cache:
        os.environ['MPLCONFIGDIR'] = cache
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        corefig, corechecks = draw_core(study['figures']['core_parameters'], core)
        highest = max(max(c['mean_percent']+[c['Focal_mean_percent']]) for c in core)
        upper = 12 if highest < 12 else 2*(math.floor(highest/2)+2)
        for ax in corefig.axes:
            ax.set_ylim(0, upper)
            ax.set_yticks(range(0, int(upper)+1, 2))
            if ax.get_ylabel():
                ax.set_ylabel('Test Recall@P95 (%)', labelpad=4)
        corechecks['y_limits_percent'] = [0, upper]
        marginfig, marginchecks = draw_margin(study['figures']['margin_learning_rates']['contract'], margin)
        marginfig.axes[0].set_ylabel('Test Recall@P95 (%)', labelpad=4)
        figures = [(corefig, study['figures']['core_parameters']['stem']),
                   (marginfig, study['figures']['margin_learning_rates']['stem'])]
        payload = {}
        for fig, stem in figures:
            fig.canvas.draw()
            renderer=fig.canvas.get_renderer()
            for item in fig.findobj(mpl.text.Text):
                if item.get_visible() and item.get_text():
                    b=item.get_window_extent(renderer)
                    require(b.x0>=-1 and b.y0>=-1 and b.x1<=fig.bbox.width+1 and b.y1<=fig.bbox.height+1,
                            'Text outside figure: '+item.get_text())
            for extension in ('pdf', 'svg', 'png'):
                metadata = ({'Title': None, 'Subject': None, 'Author': None, 'Keywords': None,
                             'Creator': None, 'Producer': None, 'CreationDate': None, 'ModDate': None}
                            if extension=='pdf' else {'Date': None, 'Creator': None, 'Format': None, 'Type': None}
                            if extension=='svg' else {'Software': None})
                stream = io.BytesIO()
                fig.savefig(stream, format=extension, dpi=450, facecolor='white', metadata=metadata)
                target = output/(stem+'.'+extension)
                if target.exists() and not args.overwrite:
                    raise FileExistsError('Use --overwrite to replace existing figures: '+target.name)
                contents = stream.getvalue()
                if extension == 'svg':
                    contents = re.sub(r'<!--.*?-->', '', contents.decode('utf-8'), flags=re.S).encode('utf-8')
                payload[target] = contents
        output.mkdir(parents=True, exist_ok=True)
        for target, contents in payload.items():target.write_bytes(contents)
        plt.close('all')
    print('Generated both final test figures (PDF/SVG/PNG)')


if __name__ == '__main__':
    main()
