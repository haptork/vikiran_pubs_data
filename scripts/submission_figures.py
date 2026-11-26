"""Render manuscript plots at journal width from the existing saved results.

Only presentation is changed. Figures 2--4 reuse the original panel functions
and cached DataFrames; Figure 5 reads the existing loop-barrier summary table.
Run with the existing kanad Python environment. No raw data are reprocessed.
"""
from pathlib import Path
import hashlib
import json
import os
import pickle
import sys

os.environ.setdefault('MPLCONFIGDIR', '/tmp/wmddpa-matplotlib')
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PLOTS = HERE.parent / 'new_plots'
sys.path.insert(0, str(PLOTS))
import make_paper_figs as M
import make_spread_fig as S
P = M.P


def format_figure(fig):
    """Keep labels readable at approximately 17 cm publication width."""
    for text in fig.findobj(Text):
        text.set_text(text.get_text().replace('DnD', 'DND-BN'))
        text.set_fontsize(max(8.5, text.get_fontsize()))
    for ax in fig.axes:
        ax.tick_params(axis='both', which='major', labelsize=8.5)
        ax.xaxis.label.set_fontsize(9)
        ax.yaxis.label.set_fontsize(9)
        ax.title.set_fontsize(9)
        ax.xaxis.get_offset_text().set_fontsize(8.5)
        ax.yaxis.get_offset_text().set_fontsize(8.5)


def legend(fig):
    handles = [Line2D([0], [0], color=P.COND_STYLE[k]['color'],
               ls=P.COND_STYLE[k]['ls'], marker=P.COND_STYLE[k]['marker'],
               markersize=4, lw=1.3,
               label=P.COND_STYLE[k]['label'].replace('DnD', 'DND-BN'))
               for k in P.COND_ORDER]
    fig.legend(handles=handles, loc='upper center', ncol=4, fontsize=8.5,
               frameon=False, bbox_to_anchor=(0.52, 1),
               columnspacing=1.2, handlelength=2)


def save(fig, name):
    format_figure(fig)
    for suffix in ['pdf', 'png']:
        destination = HERE / 'figs' / f'{name}.{suffix}'
        temporary = destination.with_name(destination.stem + '.tmp.' + suffix)
        fig.savefig(temporary, bbox_inches='tight', pad_inches=.04,
                    dpi=300, format=suffix)
        # Replace the local symlink rather than overwriting its shared target.
        temporary.replace(destination)
    plt.close(fig)


def main():
    cache = PLOTS / 'paper_figs' / 'dfs_cache.pkl'
    summary_path = HERE / 'hardening_bridge/publication/case_summary.csv'
    inputs = {str(p.relative_to(HERE) if p.is_relative_to(HERE) else p):
              hashlib.sha256(p.read_bytes()).hexdigest()
              for p in [cache, summary_path]}
    with cache.open('rb') as stream:
        mean_snap, cond_loop, morph_dfs = pickle.load(stream)
    plt.rcParams.update({'font.size':9, 'axes.labelsize':9,
        'axes.titlesize':9, 'xtick.labelsize':8.5, 'ytick.labelsize':8.5,
        'legend.fontsize':8.5, 'pdf.fonttype':42, 'ps.fonttype':42})

    fig, axs = plt.subplots(2, 2, figsize=(7.1, 6.1))
    fig.subplots_adjust(left=.10, right=.99, bottom=.14, top=.88,
                        wspace=.36, hspace=.60)
    M.panel_total(axs[0, 0], mean_snap)
    P.panel_c(axs[0, 1], cond_loop)
    M.panel_bv_fraction(axs[1, 0], cond_loop)
    M.panel_mobility(axs[1, 1], morph_dfs)
    titles = ['(a) Total defect concentration', '(b) Loop diameter',
              r'(c) $\frac{1}{2}\langle111\rangle$ loop fraction',
              '(d) Loop mobility']
    for ax, title in zip(axs.flat, titles):
        ax.set_title(title, pad=8)
        ax.set_xlabel('Dose (dpa)', labelpad=4)
    mobility = axs[1, 1]
    mobility.set_xticklabels(['DND-BN\n20 keV', 'DND-BN\n50 keV',
                             'SNAP\n20 keV', 'SNAP\n50 keV'])
    mobility.tick_params(axis='x', which='major', pad=4)
    mobility.tick_params(axis='x', which='minor', bottom=False, labelbottom=False)
    mobility.set_xlabel('0.01 dpa (left); 0.2 dpa (right)', labelpad=7)
    count_texts = [t for t in mobility.texts if t.get_text().startswith('n=')]
    for group in range(4):
        pair = count_texts[2*group:2*group+2]
        counts = [t.get_text().split('=')[1] for t in pair]
        for text in pair:
            text.remove()
        mobility.text(group, 1.03, 'n='+'/'.join(counts), ha='center',
                      va='bottom', fontsize=8.5, color='#555555')
    replacements = {'Glissile (isolated)':'Glissile',
                    'Obstructed (ring attached)':'Obstructed',
                    'Pinned (multi-loop complex)':'Pinned',
                    'Ring-dominated / unclassified':'Ring / unclassified'}
    for text in mobility.get_legend().get_texts():
        text.set_text(replacements.get(text.get_text(), text.get_text()))
    legend(fig)
    save(fig, 'fig_modeldep')

    fig, axs = plt.subplots(1, 3, figsize=(7.1, 3.1))
    fig.subplots_adjust(left=.10, right=.99, bottom=.20, top=.78,
                        wspace=.55)
    M.panel_boundary(axs[0], mean_snap)
    M.panel_clusters(axs[1], mean_snap)
    P.panel_b(axs[2], mean_snap)
    axs[0].set_title('(a) Boundary defects', pad=8)
    axs[1].set_title('(b) Cluster number', pad=8)
    axs[2].set_title('(c) TEM-visible loops', pad=8)
    for ax in axs:
        ax.set_xlabel('Dose (dpa)', labelpad=4)
    # Case styles are already in the shared legend.
    handles, labels = axs[2].get_legend_handles_labels()
    idx = labels.index('Yi et al. (2016) TEM')
    axs[2].legend([handles[idx]], ['Yi et al. (2016)'], fontsize=8.5,
                  loc='upper left', framealpha=.85, handlelength=1)
    # Keep the PAS dose interval but put its label outside the data.
    for text in axs[0].texts:
        if 'PAS saturation' in text.get_text():
            text.set_text('PAS interval')
            text.set_position((.36, .97))
            text.set_rotation(90)
            text.set_ha('left')
            text.set_va('top')
    legend(fig)
    save(fig, 'fig_converge')

    fig, axs = plt.subplots(1, 2, figsize=(7.1, 3.25))
    fig.subplots_adjust(left=.10, right=.99, bottom=.19, top=.86,
                        wspace=.36)
    for frame in mean_snap.values():
        frame['bnd_conc'] = frame['n_boundary_mean']
    grid = np.logspace(np.log10(.005), np.log10(.2), 40)
    for column, label, color, linestyle in S.OBS:
        arr = np.array([S.interp_on_grid(mean_snap[k], column, grid)
                        for k in P.COND_ORDER if k in mean_snap])
        valid = np.all(np.isfinite(arr) & (arr > 0), axis=0)
        spread = np.nanmax(arr, axis=0) / np.nanmin(arr, axis=0)
        axs[0].plot(grid[valid], spread[valid], color=color, ls=linestyle,
                    lw=1.5, label=label)
    axs[0].axhline(1, color='#999', lw=.8)
    axs[0].set_ylim(.9, 5)
    axs[0].set_title('(a) Spread across the four cases', pad=8)
    axs[0].set_ylabel('Largest / smallest case mean')
    axs[0].legend(fontsize=8.5, loc='upper left', framealpha=.85)
    for key in P.COND_ORDER:
        frame = mean_snap[key]
        style = P.COND_STYLE[key]
        fraction = frame.n_boundary_mean / (frame.defect_conc_mean * P.N_ATOMS)
        valid = np.isfinite(fraction) & (frame.dpa > 0)
        axs[1].plot(frame.dpa[valid], fraction[valid], color=style['color'],
            ls=style['ls'], marker=style['marker'], markersize=3, lw=1.3,
            label=style['label'])
    axs[1].set_ylim(0, 1.05)
    axs[1].set_title('(b) Boundary fraction', pad=8)
    axs[1].set_ylabel('Boundary / total')
    axs[1].legend(fontsize=8.5, loc='lower left', framealpha=.85)
    for ax in axs:
        ax.set_xscale('log')
        ax.set_xlabel('Dose (dpa)', labelpad=4)
        ax.grid(True, which='both', ls='--', alpha=.25)
    save(fig, 'fig_spread')

    summary = pd.read_csv(summary_path)
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 3.25))
    fig.subplots_adjust(left=.10, right=.99, bottom=.19, top=.79,
                        wspace=.36)
    for key in P.COND_ORDER:
        q = summary[summary.case == key].sort_values('dpa_target')
        st = P.COND_STYLE[key]
        for ax, column, divisor in zip(axs, ['B_m2', 'conditional_sigma_GPa'],
                                       [1e15, 1]):
            ax.errorbar(q.dpa_mean, q[column + '_mean']/divisor,
                yerr=q[column + '_std']/divisor, color=st['color'],
                marker=st['marker'], ls=st['ls'], capsize=2, ms=3.5, lw=1.2)
    axs[0].set_ylabel(r'$B_{\rm loop}$ ($10^{15}$ m$^{-2}$)')
    axs[0].set_title('(a) Loop barrier measure', pad=8)
    axs[1].set_title('(b) Loop-only strengthening', pad=8)
    axs[1].set_ylabel(r'$\Delta\sigma_{\rm loop}$ (GPa)')
    axs[1].set_ylim(bottom=0)
    for ax in axs:
        ax.set_xscale('log')
        ax.set_xlim(.009, .22)
        ax.set_xlabel('Dose (dpa)', labelpad=4)
        ax.grid(True, alpha=.2)
    legend(fig)
    save(fig, 'fig_loop_barrier')

    report = {'inputs_sha256': inputs, 'presentation_only': True,
              'figure_width_inches':7.1, 'minimum_font_points':8.5,
              'data_reprocessed':False, 'figure_1':'Original image retained'}
    (HERE / 'figs/submission_figure_render.json').write_text(
        json.dumps(report, indent=2)+'\n')
    print('Regenerated Figures 2--5 from unchanged saved results.')


if __name__ == '__main__':
    main()
