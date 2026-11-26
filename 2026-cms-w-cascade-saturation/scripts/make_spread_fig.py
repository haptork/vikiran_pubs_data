#!/usr/bin/env python3
"""
Across-case spread of each observable versus dose.

For each observable, interpolate the four case means onto a common dpa
grid and plot (max/min across cases) versus dpa. Also plot each
case's boundary fraction (boundary / total) versus dose.

Uses the DataFrame cache written by make_paper_figs.py.
"""
import pickle
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import plot_dpa_4cond as P

V_BOX_M3 = (316.5e-10) ** 3

OBS = [
    ('defect_conc_mean',        'Total defect conc.',        '#333333', '-'),
    ('bnd_conc',                'Boundary-defect conc.',     '#1565C0', '-'),
    ('n_clusters_mean',         'Cluster number density',    '#2E7D32', '--'),
]


def interp_on_grid(df, col, grid):
    x = df['dpa'].values
    y = df[col].values / P.N_ATOMS if col == 'bnd_conc' else df[col].values
    ok = np.isfinite(y) & (y > 0)
    if ok.sum() < 3:
        return np.full_like(grid, np.nan)
    out = np.interp(np.log10(grid), np.log10(x[ok]), y[ok],
                    left=np.nan, right=np.nan)
    return out


def main():
    out = Path('paper_figs')
    mean_snap, _, _ = pickle.load(open(out / 'dfs_cache.pkl', 'rb'))
    for k, df in mean_snap.items():
        df['bnd_conc'] = df['n_boundary_mean']

    grid = np.logspace(np.log10(0.005), np.log10(0.2), 40)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.9))
    fig.subplots_adjust(wspace=0.3)

    # (a) spread = max/min across the four cases
    ax = axes[0]
    for col, label, color, ls in OBS:
        curves = []
        for k in P.COND_ORDER:
            df = mean_snap.get(k)
            if df is None or df.empty:
                continue
            curves.append(interp_on_grid(df, col, grid))
        arr = np.array(curves)
        valid = np.all(np.isfinite(arr) & (arr > 0), axis=0)
        spread = np.nanmax(arr, axis=0) / np.nanmin(arr, axis=0)
        ax.plot(grid[valid], spread[valid], color=color, ls=ls, lw=1.8,
                label=label)
    ax.axhline(1.0, color='#999', lw=0.8)
    ax.set_xscale('log')
    ax.set_ylim(0.9, 5)
    ax.set_title('(a) Spread across the four cases', fontsize=9, pad=6)
    ax.set_xlabel('Dose (dpa)', labelpad=4)
    ax.set_ylabel('max / min of the four case means')
    ax.grid(True, which='both', ls='--', alpha=0.25)
    ax.legend(fontsize=6.5, loc='upper left', framealpha=0.85)

    # (b) boundary fraction per case
    ax = axes[1]
    for k in P.COND_ORDER:
        df = mean_snap.get(k)
        if df is None or df.empty:
            continue
        st = P.COND_STYLE[k]
        frac = df['n_boundary_mean'] / (df['defect_conc_mean'] * P.N_ATOMS)
        ok = np.isfinite(frac) & (df['dpa'] > 0)
        ax.plot(df['dpa'][ok], frac[ok], color=st['color'], ls=st['ls'],
                marker=st['marker'], markersize=3, lw=1.4, label=st['label'])
    ax.set_xscale('log')
    ax.set_ylim(0, 1.05)
    ax.set_title('(b) Boundary fraction of all defects', fontsize=9, pad=6)
    ax.set_xlabel('Dose (dpa)', labelpad=4)
    ax.set_ylabel('Boundary / total')
    ax.grid(True, which='both', ls='--', alpha=0.25)
    ax.legend(fontsize=6.5, loc='lower left', framealpha=0.85)

    for sfx in ['.pdf', '.png']:
        fig.savefig(out / f'fig_spread{sfx}', bbox_inches='tight',
                    dpi=300 if sfx == '.pdf' else 150)
    print('Saved', out / 'fig_spread.pdf')

    # print spread at milestones for the text
    for col, label, _, _ in OBS:
        arr = np.array([interp_on_grid(mean_snap[k], col, grid)
                        for k in P.COND_ORDER if k in mean_snap])
        for t in [0.01, 0.05, 0.1, 0.2]:
            i = np.argmin(np.abs(grid - t))
            print(f'{label:26s} dpa={grid[i]:.3f} spread={np.nanmax(arr[:, i])/np.nanmin(arr[:, i]):.2f}')


if __name__ == '__main__':
    main()
