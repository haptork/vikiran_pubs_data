#!/usr/bin/env python3
"""
Paper figures from the 4-case baseline (v_all_mar13 data).

  fig_modeldep.pdf   : what diverges across the four cases
                       (a) total defect concentration
                       (b) loop diameter at dose milestones
                       (c) 1/2<111> Burgers-vector fraction
                       (d) 1/2<111> loop mobility classes
  fig_converge.pdf   : what converges across the four cases
                       (a) boundary-defect concentration + TGS + PAS interval
                       (b) defect-cluster number density
                       (c) TEM-visible loop areal density

The total concentration lives in fig_modeldep so that the Results section can
present the diverging quantities (Fig. 2) before the converging ones (Fig. 3)
without a forward reference.

Reuses the panel functions of plot_dpa_4cond.py. DataFrames are cached in
paper_figs/dfs_cache.pkl so re-plotting does not reload the pickles.

Usage:
    python make_paper_figs.py [--data_dir DIR] [--prefix v2_disl_all] [--out paper_figs]
"""
import argparse
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import blended_transform_factory

import plot_dpa_4cond as P


def panel_total(ax, mean_snap):
    """Total defect concentration vs dose — the quantity that keeps growing."""
    for key in P.COND_ORDER:
        df = mean_snap.get(key)
        if df is None or df.empty:
            continue
        P._band_err(ax, df, 'defect_conc', P.COND_STYLE[key])
    ax.set_xscale('log')
    ax.set_ylabel('Defects per atom')
    ax.grid(True, which='both', ls='--', alpha=0.25)


def panel_boundary(ax, mean_snap):
    """Boundary-defect concentration vs dose, with the experimental markers.

    The PAS result of Hollingsworth et al. is a saturation *dose interval*,
    so it is drawn on the dose axis as a vertical span — not as a horizontal
    concentration band, which the measurement does not provide.
    """
    tgs_x = [0.1, 0.06, 0.03, 0.02, 0.01, 0.003, 0.001]
    tgs_y = [.00225, 0.0019, 0.0018, 0.00155, 0.00125, 0.0007, 0.00025]

    ax.axvspan(0.085, 0.425, color='#9467bd', alpha=0.10, zorder=0)
    tf = blended_transform_factory(ax.transData, ax.transAxes)
    ax.text(0.092, 0.97, 'PAS saturation\ninterval', fontsize=5.5,
            color='#7B52A1', va='top', transform=tf)

    for key in P.COND_ORDER:
        df = mean_snap.get(key)
        if df is None or df.empty or 'n_boundary_mean' not in df.columns:
            continue
        st = P.COND_STYLE[key]
        dpa = df['dpa'].values
        mean = df['n_boundary_mean'].values / P.N_ATOMS
        std = df['n_boundary_std'].values / P.N_ATOMS
        m = np.isfinite(mean) & (mean > 0)
        ax.errorbar(dpa[m], mean[m], yerr=std[m], fmt=st['marker'],
                    color=st['color'], ls=st['ls'], markersize=3, lw=1.4,
                    capsize=2.5, capthick=0.8, elinewidth=0.8,
                    label=st['label'])

    ax.plot(tgs_x, tgs_y, 'x', color='#5D4037', markersize=6,
            markeredgewidth=1.6, zorder=5)

    handles = [Line2D([0], [0], color='#5D4037', ls='none', marker='x',
                      markersize=6, markeredgewidth=1.6,
                      label='TGS (Reza 2020)')]
    ax.legend(handles=handles, fontsize=6, loc='upper left', framealpha=0.85)
    ax.set_xscale('log')
    ax.set_ylabel('Boundary defects per atom')
    ax.grid(True, which='both', ls='--', alpha=0.25)


def panel_clusters(ax, mean_snap):
    """Defect-cluster number density (per m^3) vs dpa, mean ± std over trials."""
    v_box_m3 = (316.5e-10) ** 3
    for key in P.COND_ORDER:
        df = mean_snap.get(key)
        if df is None or df.empty or 'n_clusters_mean' not in df.columns:
            continue
        st = P.COND_STYLE[key]
        dpa = df['dpa'].values
        mean = df['n_clusters_mean'].values / v_box_m3
        std = df['n_clusters_std'].values / v_box_m3
        mask = np.isfinite(mean) & (mean > 0)
        ax.errorbar(dpa[mask], mean[mask], yerr=std[mask], fmt=st['marker'],
                    color=st['color'], ls=st['ls'], markersize=3, lw=1.4,
                    capsize=2.5, capthick=0.8, elinewidth=0.8, label=st['label'])
    ax.set_xscale('log')
    ax.set_ylabel(r'Clusters per m$^{3}$')
    ax.grid(True, which='both', ls='--', alpha=0.25)


# ── 1/2<111> loop mobility ────────────────────────────────────────────────────
# All four categories of _build_111_morph are drawn, so every bar reaches 1.0.
# plot_dpa_4cond.panel_f stacks only three and silently drops sessile_ring.
MOB_CATS = ['glissile', 'obstructed', 'pinned', 'sessile_ring']
MOB_COLORS = {'glissile': '#2CA02C', 'obstructed': '#FF7F0E',
              'pinned': '#D62728', 'sessile_ring': '#9E9E9E'}
MOB_LABELS = {'glissile': 'Glissile (isolated)',
              'obstructed': 'Obstructed (ring attached)',
              'pinned': 'Pinned (multi-loop complex)',
              'sessile_ring': 'Ring-dominated / unclassified'}
MOB_DOSES = [0.01, 0.20]


def panel_mobility(ax, morph_dfs, doses=MOB_DOSES):
    """100% stacked bars: mobility mix at a low and a high dose, per case.

    Case is read off the x axis and class off the colour, so nothing is
    encoded twice; the old panel used hatching for case on top of colour for
    class, which made twenty bars illegible at panel size. Milestone frames
    are picked per trial and then averaged, the same way the milestone dump
    does it, so the values here match the numbers quoted in the text.
    """
    agg = P._aggregate_milestone(P._per_trial_morphology_rows(morph_dfs))
    # _aggregate_milestone leaves the group columns as ('condition', '') tuples
    agg.columns = [c[0] if isinstance(c, tuple) and c[1] == ''
                   else ('_'.join(c) if isinstance(c, tuple) else c)
                   for c in agg.columns]
    width = 0.34
    centers, majors, minors, minor_labels = [], [], [], []

    for gi, key in enumerate(P.COND_ORDER):
        lab = P.COND_STYLE[key]['label']
        centers.append(gi)
        majors.append(lab)
        for pi, target in enumerate(doses):
            x = gi + (pi - 0.5) * (width * 1.08)
            minors.append(x)
            minor_labels.append(f'{target:g}')
            sel = agg[(agg['condition'] == lab)
                      & (np.isclose(agg['dpa_target'], target))]
            if sel.empty:
                continue
            row = sel.iloc[0]
            bottom = 0.0
            for cat in MOB_CATS:
                val = float(np.nan_to_num(row.get(f'frac_{cat}_mean', 0.0)))
                if val > 0:
                    ax.bar(x, val, width=width, bottom=bottom,
                           color=MOB_COLORS[cat], edgecolor='white',
                           linewidth=0.6)
                    bottom += val
            gl = float(np.nan_to_num(row.get('frac_glissile_mean', 0.0)))
            gl_s = float(np.nan_to_num(row.get('frac_glissile_std', 0.0)))
            if gl > 0:
                ax.errorbar(x, gl, yerr=gl_s, fmt='none', ecolor='#333333',
                            capsize=2, capthick=0.7, elinewidth=0.7, zorder=6)
            ax.text(x, 1.03, f"n={float(row['n_111_loops_mean']):.0f}",
                    ha='center', va='bottom', fontsize=4.8, color='#666666')

    ax.set_xticks(minors, minor=True)
    ax.set_xticklabels(minor_labels, minor=True, fontsize=6)
    ax.set_xticks(centers)
    ax.set_xticklabels(majors, fontsize=7)
    ax.tick_params(axis='x', which='major', length=0, pad=13)
    ax.tick_params(axis='x', which='minor', length=2, pad=2)
    ax.set_xlim(-0.55, len(P.COND_ORDER) - 0.45)
    ax.set_ylim(0, 1.45)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel(r'Fraction of $\frac{1}{2}\langle111\rangle$ loops')
    ax.grid(True, axis='y', ls='--', alpha=0.25)
    ax.legend(handles=[Patch(facecolor=MOB_COLORS[c], label=MOB_LABELS[c])
                       for c in MOB_CATS],
              fontsize=5.2, loc='upper center', ncol=2, framealpha=0.9,
              handlelength=1.4, columnspacing=1.0)


def build_mean_snapdf_by_dpa(conds, rel_tol=0.10):
    """Mean +/- std per case, matching trials by DOSE instead of by snapshot index.

    load_full_cascades.build_mean_snapdf averages the i-th snapshot of every
    trial, which is only valid when all trials have the same number of frames.
    SNAP-50keV trial 3 has 18 frames against 21 for the others (it is missing
    0.0059-0.0098), so from index 7 on its value belongs to a higher dose: at
    index 17, plotted at 0.08 dpa, it contributed its 0.2 dpa frame. Matching
    on dpa keeps every trial at the dose it actually has.
    """
    from load_full_cascades import MEAN_COLS, _split_by_trial
    from load_dpa_cascades import build_snapshot_df
    out = {}
    for key, cascades in conds.items():
        tdfs = {}
        for t, cs in sorted(_split_by_trial(cascades).items()):
            d = build_snapshot_df(cs).reset_index(drop=True)
            if not d.empty:
                tdfs[t] = d
        if not tdfs:
            out[key] = pd.DataFrame()
            continue
        ref = max(tdfs, key=lambda t: len(tdfs[t]))
        rows = []
        for d_ref in tdfs[ref]['dpa'].values:
            row = {'dpa': d_ref, 'n_trials': 0}
            vals = {c: [] for c in MEAN_COLS}
            tol = max(rel_tol * float(d_ref), 1e-4)
            for d in tdfs.values():
                dd = d['dpa'].values
                j = int(np.argmin(np.abs(dd - d_ref)))
                if abs(dd[j] - d_ref) > tol:
                    continue
                row['n_trials'] += 1
                for c in MEAN_COLS:
                    if c in d.columns:
                        vals[c].append(d[c].iloc[j])
            for c in MEAN_COLS:
                v = np.asarray(vals[c], dtype=float)
                v = v[np.isfinite(v)]
                if v.size:
                    row[f'{c}_mean'] = v.mean()
                    row[f'{c}_std'] = v.std(ddof=1) if v.size > 1 else 0.0
            rows.append(row)
        out[key] = pd.DataFrame(rows)
    return out


def _sigfig(x, n=2):
    """Round to n significant figures, so 0.0997/0.0999/0.1008 share a bin
    while 0.0059 and 0.0069 stay apart."""
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    nz = x > 0
    mag = np.floor(np.log10(x[nz]))
    out[nz] = [round(v, int(n - 1 - m)) for v, m in zip(x[nz], mag)]
    return out


def panel_bv_fraction(ax, cond_loop, x_start=0.005, ndp=3):
    """1/2<111> Burgers-vector fraction vs dose, mean +/- std over trials.

    plot_dpa_4cond.panel_d groups on the exact dpa float, so trials that differ
    in the fourth decimal (0.079661 vs 0.079887) fall into separate groups and
    are drawn as single-trial points with zero error bar. Rounding the dose to
    `ndp` decimals puts them back together.
    """
    for key in P.COND_ORDER:
        df = cond_loop.get(key)
        if df is None or df.empty:
            continue
        st = P.COND_STYLE[key]
        d = df[df['dpa'] >= x_start].copy()
        if d.empty:
            continue
        d['dpa_bin'] = _sigfig(d['dpa'].values, 2)
        xs, means, stds = [], [], []
        for b, g in d.groupby('dpa_bin'):
            fracs = [(t['bv_type'] == '111').sum() / len(t)
                     for _, t in g.groupby('trial') if len(t) > 0]
            if not fracs:
                continue
            xs.append(g['dpa'].mean())
            means.append(np.mean(fracs))
            stds.append(np.std(fracs, ddof=1) if len(fracs) > 1 else 0.0)
        if not xs:
            continue
        ax.errorbar(xs, means, yerr=stds, fmt=st['marker'], color=st['color'],
                    ls=st['ls'], markersize=3, lw=1.4, capsize=2.5,
                    capthick=0.8, elinewidth=0.8, label=st['label'])
    ax.set_xscale('log')
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(r'$\frac{1}{2}\langle111\rangle$ fraction')
    ax.grid(True, which='both', ls='--', alpha=0.25)


def shared_legend(fig, y=1.03):
    handles = [Line2D([0], [0], color=P.COND_STYLE[k]['color'],
                      ls=P.COND_STYLE[k]['ls'], marker=P.COND_STYLE[k]['marker'],
                      markersize=5, lw=1.4, label=P.COND_STYLE[k]['label'])
               for k in P.COND_ORDER]
    fig.legend(handles=handles, loc='upper center', ncol=4, fontsize=8,
               frameon=True, bbox_to_anchor=(0.5, y))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', default='/media/utkarsh/data/dpa/dpa_runs/pickles')
    ap.add_argument('--prefix', default='v2_disl_all')
    ap.add_argument('--out', default='paper_figs')
    ap.add_argument('--exclude', default='',
                    help="drop trials before aggregating, e.g. "
                         "'SNAP-50keV:3' or 'SNAP-50keV:3,5;DND-20keV:1'")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    exclude = {}
    for part in filter(None, (p.strip() for p in args.exclude.split(';'))):
        cond, _, trials = part.partition(':')
        exclude[cond.strip()] = {int(t) for t in trials.split(',') if t.strip()}
    # a different exclusion is a different dataset, so it gets its own cache
    slug = '_'.join(f"{k}-{'.'.join(map(str, sorted(v)))}"
                    for k, v in sorted(exclude.items()))
    cache = out / (f'dfs_cache_ex_{slug}.pkl' if slug else 'dfs_cache.pkl')

    if cache.exists():
        print(f'Using cached DataFrames: {cache}')
        mean_snap, cond_loop, morph_dfs = pickle.load(open(cache, 'rb'))
    else:
        conds = P.load_conditions_streaming(args.data_dir, prefix=args.prefix,
                                            conds=set(P.COND_ORDER))
        for key, bad in exclude.items():
            if key in conds:
                n0 = len(conds[key])
                conds[key] = [c for c in conds[key] if c.get('trial') not in bad]
                print(f'  excluded trial(s) {sorted(bad)} from {key}: '
                      f'{n0} -> {len(conds[key])} frames')
        mean_snap = build_mean_snapdf_by_dpa(conds)
        cond_loop = P.build_condition_loopdf(conds)
        morph_dfs = P._build_111_morph(conds)
        del conds
        pickle.dump((mean_snap, cond_loop, morph_dfs), open(cache, 'wb'))
        print(f'Cached DataFrames to {cache}')

    # Figure 2: what diverges across the four cases
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.8))
    fig.subplots_adjust(wspace=0.26, hspace=0.50)
    ax = axes.ravel()
    panel_total(ax[0], mean_snap)
    P.panel_c(ax[1], cond_loop)
    panel_bv_fraction(ax[2], cond_loop)
    panel_mobility(ax[3], morph_dfs)
    titles = ['(a) Total defect concentration',
              '(b) Loop diameter at dose milestones',
              r'(c) $\frac{1}{2}\langle111\rangle$ Burgers-vector fraction',
              r'(d) $\frac{1}{2}\langle111\rangle$ loop mobility']
    xlabels = ['Dose (dpa)', 'Dose (dpa)', 'Dose (dpa)',
               'Dose (dpa) within each case']
    for a, t, xl in zip(ax, titles, xlabels):
        a.set_title(t, fontsize=9, pad=6)
        a.set_xlabel(xl, labelpad=4)
    ax[3].set_xlabel(xlabels[3], labelpad=16)
    shared_legend(fig, y=1.04)
    for sfx in ['.pdf', '.png']:
        fig.savefig(out / f'fig_modeldep{sfx}', bbox_inches='tight',
                    dpi=300 if sfx == '.pdf' else 150)
    plt.close(fig)

    # Figure 3: what converges across the four cases
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    fig.subplots_adjust(wspace=0.32)
    panel_boundary(axes[0], mean_snap)
    panel_clusters(axes[1], mean_snap)
    P.panel_b(axes[2], mean_snap)
    for a, t in zip(axes, ['(a) Boundary-defect concentration',
                           '(b) Defect-cluster number density',
                           r'(c) TEM-visible loop areal density ($\geq$2 nm)']):
        a.set_title(t, fontsize=9, pad=6)
        a.set_xlabel('Dose (dpa)', labelpad=4)
    shared_legend(fig)
    for sfx in ['.pdf', '.png']:
        fig.savefig(out / f'fig_converge{sfx}', bbox_inches='tight',
                    dpi=300 if sfx == '.pdf' else 150)
    plt.close(fig)
    print('Saved', out / 'fig_modeldep.pdf', 'and', out / 'fig_converge.pdf')


if __name__ == '__main__':
    main()
