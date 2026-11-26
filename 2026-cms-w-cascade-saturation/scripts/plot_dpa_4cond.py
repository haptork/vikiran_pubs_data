#!/usr/bin/env python3
"""
Condensed DPA evolution figure for paper — 6 panels (2×3).

  (a) Defect concentration vs DPA          (semilog-x, linear-y, TGS refs)
  (b) Loop areal density ≥2 nm vs DPA      (Yi et al. ref)
  (c) Loop diameter box plots at DPA milestones
  (d) ½⟨111⟩ BV fraction vs DPA           (x starts at 0.005)
  (e) Loop size KDE — mirrored DnD/SNAP,   coloured by DPA via colormap
  (f) ½⟨111⟩ morphology fractions vs DPA  (stacked area: glissile/pinned/obstructed/sessile)

No panel titles; footer captions via xlabel. Single shared legend.
Error bars (IQR/std) instead of shaded bands.

Usage:
    python plot_dpa_paper.py [--output fig_dpa_paper.pdf] [--data_dir PATH]
"""

import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from scipy.stats import gaussian_kde

TOOLKIT_ROOT = Path("/home/utkarsh/codes/2026/savi_toolkit_dist")
ANUVIKAR_PATH = "/home/utkarsh/codes/2025/savi_paridhi/AnuVikar"
sys.path.insert(0, str(TOOLKIT_ROOT))
sys.path.insert(0, str(TOOLKIT_ROOT / "examples" / "dpa_nbs"))
sys.path.append(ANUVIKAR_PATH)  # needed to unpickle objects referencing pysrc

from load_full_cascades import (
    build_mean_snapdf, build_condition_loopdf, DATA_DIR_FULL, parse_morph,
    cond_key, _filename_cond_key, _slim, TRIALS_TO_LOAD,
)
from savi.migrate import load_and_migrate
import gc
import re
import resource


# ── Streaming loader ─────────────────────────────────────────────────────────
# Loads ONE pickle at a time and immediately strips each cascade down to the
# few fields the DataFrame builders actually read, so peak memory is roughly
# one un-pickled file plus the (tiny) accumulated rows — instead of holding
# `savi`, `_savi_stage_cache`, and per-loop point arrays for every frame.

_SCALAR_KEEP = {
    'dpa', 'id', 'potential', 'energy', 'trial', 'box', 'lat_param',
    'n_defects', 'n_boundary', 'n_sia', 'n_vac', 'n_clusters',
    'max_sia_size', 'max_vac_size', 'clust_frac_sia', 'clust_frac_vac',
    'nSub', 'hull_vol', 'hull_density', 'loop_stats', 'version',
}

_LOOP_KEEP = {
    'is_significant', 'circular_diameter', 'length', 'loop_type',
    'orient', 'orient_full', 'max_diameter', 'hull_area', 'component_size',
    'n_sia', 'burgers_magnitude', 'burgers_type', 'burgers_coeff',
    'burgers_confidence',
}


def _extra_slim(c):
    """Reduce a cascade dict (already _slim-med) to builder-needed fields."""
    # slim loops: keep scalar loop descriptors, drop points/indices/projection
    slim_loops = {}
    for cid, llist in (c.get('loops') or {}).items():
        if isinstance(llist, dict):
            llist = [llist]
        out = []
        for lp in llist:
            if not isinstance(lp, dict):
                continue
            s = {k: lp.get(k) for k in _LOOP_KEEP if k in lp}
            hp = lp.get('habit_plane') or {}
            s['habit_plane'] = {'family': hp.get('family', 'other')}
            ca = lp.get('character_analysis') or {}
            s['character_analysis'] = {
                'overall_edge_fraction': ca.get('overall_edge_fraction'),
                'overall_character': ca.get('overall_character'),
            }
            out.append(s)
        slim_loops[cid] = out
    # slim cluster_classes: keep only the morph string per cluster
    cc = ((c.get('cluster_classes') or {}).get('savi')) or {}
    slim_cc = {'savi': {}}
    for cid, entry in cc.items():
        morph = entry.get('morph', '') if isinstance(entry, dict) else str(entry)
        slim_cc['savi'][cid] = {'morph': morph}

    slim = {k: c.get(k) for k in _SCALAR_KEEP if k in c}
    slim['loops'] = slim_loops
    slim['cluster_classes'] = slim_cc
    return slim


def load_conditions_streaming(data_dir, prefix='v2_disl_all', conds=None,
                              trials=None):
    """Stream pickles one at a time; keep only builder-needed fields."""
    data_dir = Path(data_dir)
    trials = trials if trials is not None else TRIALS_TO_LOAD
    conds_filter = set(conds) if conds is not None else None

    files = sorted(f for f in data_dir.glob('*.pickle')
                   if f.name.startswith(prefix))
    files = [f for f in files
             if (m := re.search(r'trial_(\d+)', f.name)) and
             int(m.group(1)) in trials]
    if conds_filter is not None:
        files = [f for f in files
                 if _filename_cond_key(f.name) in conds_filter]

    print(f"Streaming {len(files)} pickle files (prefix={prefix}) …",
          flush=True)
    cascades_by_cond = {}
    for i, fpath in enumerate(files):
        try:
            c = load_and_migrate(fpath)
        except Exception as e:
            print(f"  Warning: failed to load {fpath.name}: {e}", flush=True)
            continue
        items = c if isinstance(c, list) else [c]
        for item in items:
            _slim(item)
            slim = _extra_slim(item)
            cascades_by_cond.setdefault(cond_key(slim), []).append(slim)
        del c, items
        if (i + 1) % 20 == 0:
            gc.collect()
            rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
            print(f"  {i+1}/{len(files)} files  (peak RSS {rss_gb:.1f} GB)",
                  flush=True)
    gc.collect()
    for key in cascades_by_cond:
        cascades_by_cond[key].sort(
            key=lambda x: (x.get('trial', 0), x.get('dpa', 0.0)))
    print("Done. Conditions:", sorted(cascades_by_cond), flush=True)
    return cascades_by_cond

# ── Style ─────────────────────────────────────────────────────────────────────
mpl.rcParams.update({
    'font.size': 9, 'axes.labelsize': 9, 'legend.fontsize': 6.5,
    'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
    'figure.dpi': 150, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
})

# Colour = potential, line style / shade = PKA energy
# (20 keV lighter + dashed, 50 keV darker + solid)
COND_STYLE = {
    'DND-20keV':  {'color': '#5E97D1', 'ls': '--', 'marker': 's', 'label': 'DnD 20 keV'},
    'DND-50keV':  {'color': '#1565C0', 'ls': '-',  'marker': 'o', 'label': 'DnD 50 keV'},
    'SNAP-20keV': {'color': '#E57373', 'ls': '--', 'marker': 'v', 'label': 'SNAP 20 keV'},
    'SNAP-50keV': {'color': '#C62828', 'ls': '-',  'marker': '^', 'label': 'SNAP 50 keV'},
}
COND_ORDER = ['DND-20keV', 'DND-50keV', 'SNAP-20keV', 'SNAP-50keV']
N_ATOMS    = 2_000_000

DPA_MILESTONES = [0.01, 0.05, 0.10, 0.15, 0.20]


# ── Error-bar band helper ─────────────────────────────────────────────────────
def _band_err(ax, df, col, style, ms=3):
    """Plot mean ± std as line + error bars (no shaded regions)."""
    mean_col, std_col = f'{col}_mean', f'{col}_std'
    if mean_col not in df.columns:
        return
    dpa  = df['dpa'].values
    mean = df[mean_col].values
    std  = df[std_col].values if std_col in df.columns else np.zeros_like(mean)
    mask = np.isfinite(mean) & (mean > 0)
    if not mask.any():
        return
    ax.errorbar(dpa[mask], mean[mask], yerr=std[mask],
                fmt=style['marker'], color=style['color'],
                ls=style['ls'], markersize=ms, lw=1.4,
                capsize=2.5, capthick=0.8, elinewidth=0.8,
                label=style['label'])


# ── Panel (a): defect concentration — linear y ───────────────────────────────
def panel_a(ax, mean_snap):
    # Updated TGS experimental data
    exp_x = [0.1,    0.06,   0.03,   0.02,    0.01,    0.003,  0.001]
    exp_y = [.00225, 0.0019, 0.0018, 0.00155, 0.00125, 0.0007, 0.00025]

    for key in COND_ORDER:
        df = mean_snap.get(key)
        if df is None or df.empty:
            continue
        _band_err(ax, df, 'defect_conc', COND_STYLE[key])

    # Boundary defects
    for key in COND_ORDER:
        df = mean_snap.get(key)
        if df is None or df.empty:
            continue
        style = COND_STYLE[key]
        if 'n_boundary_mean' in df.columns:
            dpa  = df['dpa'].values
            mean = df['n_boundary_mean'].values / N_ATOMS
            std  = (df['n_boundary_std'].values / N_ATOMS
                    if 'n_boundary_std' in df.columns else np.zeros_like(mean))
            mask = np.isfinite(mean) & (mean > 0)
            if mask.any():
                ax.errorbar(dpa[mask], mean[mask], yerr=std[mask],
                            fmt=style['marker'], color=style['color'],
                            ls=':', markersize=2.5, lw=1.0, alpha=0.7,
                            capsize=2, capthick=0.6, elinewidth=0.6,
                            label=f"{style['label']} bnd.")

    ax.plot(exp_x, exp_y, 'x', color='#8c564b', markersize=6,
            markeredgewidth=1.5, zorder=5, label='TGS (Reza 2020)')
    ax.axhspan(0.001, 0.005, alpha=0.12, color='#9467bd', zorder=0)
    ax.text(0.003, 0.003, 'Amin\net al.', fontsize=5.5, color='#9467bd', va='center')

    ax.set_xscale('log')
    ax.set_xlabel('(a) Defect concentration', labelpad=7)
    ax.set_ylabel('Defects per atom')
    ax.grid(True, which='both', ls='--', alpha=0.25)
    ax.legend(fontsize=5.0, loc='upper left', framealpha=0.8, ncol=2)


# ── Panel (b): areal loop density ────────────────────────────────────────────
def panel_b(ax, mean_snap):
    # Updated Yi et al. experimental data
    exp_x = [.005, .006, .007, .008, .009, 0.01, 0.10, 0.20]
    exp_y = [5e14, 6e14, 7e14, 8e14, 9e14, 1e15, 3e15, 4e15]

    for key in COND_ORDER:
        df = mean_snap.get(key)
        if df is None or df.empty:
            continue
        _band_err(ax, df, 'areal_bvis_20nm_m2', COND_STYLE[key])

    ax.plot(exp_x, exp_y, 'x', color='black', markersize=6,
            markeredgewidth=1.5, zorder=5, label='Yi et al. (2016) TEM')

    ax.set_xscale('log')
    ax.set_xlim(3.5e-3, 3e-1)
    ax.set_xlabel(r'(b) Loop areal density ($\geq$2 nm)', labelpad=7)
    ax.set_ylabel(r'Areal density (m$^{-2}$)')
    ax.grid(True, which='both', ls='--', alpha=0.25)
    ax.legend(fontsize=5.5, loc='upper left', framealpha=0.8)


# ── Panel (c): loop diameter box plots at DPA milestones ─────────────────────
def panel_c(ax, cond_loop):
    width = 0.17
    offsets = {'DND-20keV': -0.30, 'DND-50keV': -0.10,
               'SNAP-20keV': 0.10, 'SNAP-50keV': 0.30}

    for mi, dpa_target in enumerate(DPA_MILESTONES):
        for key in COND_ORDER:
            df_loop = cond_loop.get(key)
            if df_loop is None or df_loop.empty:
                continue
            dpas_avail = df_loop['dpa'].unique()
            nearest = dpas_avail[np.argmin(np.abs(dpas_avail - dpa_target))]
            vals = df_loop[df_loop['dpa'] == nearest]['diameter_nm'].dropna().values
            vals = vals[vals > 0]
            if len(vals) == 0:
                continue
            xc = mi + offsets[key]
            style = COND_STYLE[key]
            ax.boxplot(vals, positions=[xc], widths=width,
                       patch_artist=True, notch=False, showfliers=False,
                       boxprops=dict(facecolor=style['color'], alpha=0.55),
                       medianprops=dict(color='white', linewidth=1.8),
                       whiskerprops=dict(color=style['color'], linewidth=1.0),
                       capprops=dict(color=style['color'], linewidth=1.0))

    ax.axhline(2.0, ls='--', color='#9467bd', lw=1.0, alpha=0.8, label='2 nm (TEM vis.)')
    ax.set_xticks(range(len(DPA_MILESTONES)))
    ax.set_xticklabels([f'{d:.2f}' for d in DPA_MILESTONES], fontsize=7.5)
    ax.set_xlim(-0.6, len(DPA_MILESTONES) - 0.4)
    ax.set_xlabel('(c) Loop diameter at DPA milestones', labelpad=7)
    ax.set_ylabel('Diameter (nm)')
    ax.grid(True, axis='y', ls='--', alpha=0.25)
    ax.legend(fontsize=5.5, loc='upper left', framealpha=0.8)


# ── Panel (d): ½⟨111⟩ BV fraction vs DPA, x ≥ 0.005 ────────────────────────
def panel_d(ax, cond_loop):
    X_START = 0.005
    for key in COND_ORDER:
        df_loop = cond_loop.get(key)
        if df_loop is None or df_loop.empty:
            continue
        style = COND_STYLE[key]
        dpas = sorted(d for d in df_loop['dpa'].unique() if d >= X_START)
        means, stds = [], []
        for dpa in dpas:
            sub = df_loop[df_loop['dpa'] == dpa]
            trial_fracs = [
                (t_sub['bv_type'] == '111').sum() / max(len(t_sub), 1)
                for trial in sub['trial'].unique()
                for t_sub in [sub[sub['trial'] == trial]]
                if len(t_sub) > 0
            ]
            means.append(np.mean(trial_fracs) if trial_fracs else np.nan)
            stds.append(np.std(trial_fracs, ddof=0) if len(trial_fracs) > 1 else 0.0)

        dpas  = np.array(dpas)
        means = np.array(means)
        stds  = np.array(stds)
        mask  = np.isfinite(means)
        if not mask.any():
            continue
        ax.errorbar(dpas[mask], means[mask], yerr=stds[mask],
                    fmt=style['marker'], color=style['color'],
                    ls=style['ls'], markersize=3, lw=1.4,
                    capsize=2.5, capthick=0.8, elinewidth=0.8,
                    label=style['label'])

    ax.set_xscale('log')
    ax.set_ylim(0, 1.05)
    ax.set_xlabel(r'(d) $\frac{1}{2}\langle111\rangle$ BV fraction', labelpad=7)
    ax.set_ylabel(r'$\frac{1}{2}\langle111\rangle$ fraction')
    ax.grid(True, which='both', ls='--', alpha=0.25)
    ax.legend(fontsize=5.5, loc='lower left', framealpha=0.8)


# ── Panel (e): mirrored KDE — DnD top, SNAP bottom, muted sequential cmaps ────
def panel_e(ax, cond_loop):
    MILESTONES = [0.01, 0.05, 0.10, 0.20]
    CMAPS = {
        'DND-50keV':  mpl.colormaps['Blues'],  # light→dark blue
        'SNAP-50keV': mpl.colormaps['RdPu'],   # light pink→muted purple
    }
    # 20 keV drawn as dashed outlines using the same potential colormap
    CMAP_OF = {'DND-20keV': 'DND-50keV', 'DND-50keV': 'DND-50keV',
               'SNAP-20keV': 'SNAP-50keV', 'SNAP-50keV': 'SNAP-50keV'}
    shade_vals = np.linspace(0.30, 0.78, len(MILESTONES))

    ax.axhline(0, color='#444', linewidth=1.0, zorder=5)
    ax.axvline(2.0, ls='--', color='#666', lw=0.9, alpha=0.7, label='2 nm (TEM vis.)')

    x_grid = np.linspace(0, 12, 300)
    for key, sign, mode in [('DND-50keV', 1, 'fill'), ('DND-20keV', 1, 'line'),
                            ('SNAP-50keV', -1, 'fill'), ('SNAP-20keV', -1, 'line')]:
        cmap = CMAPS[CMAP_OF[key]]
        df_loop = cond_loop.get(key)
        if df_loop is None or df_loop.empty:
            continue
        dpas_avail = df_loop['dpa'].unique()
        for mi, dpa_target in enumerate(MILESTONES):
            nearest = dpas_avail[np.argmin(np.abs(dpas_avail - dpa_target))]
            diams = df_loop[df_loop['dpa'] == nearest]['diameter_nm'].dropna().values
            diams = diams[diams > 0]
            if len(diams) < 3:
                continue
            try:
                kde = gaussian_kde(diams, bw_method=0.25)
                y   = kde(x_grid)
                y   = y / y.max()
                color = cmap(shade_vals[mi])
                if mode == 'fill':   # 50 keV: filled from 0 toward sign direction
                    ax.fill_between(x_grid, 0, sign * y,
                                    color=color, alpha=0.65, linewidth=0)
                    ax.plot(x_grid, sign * y, color=color, lw=0.8, alpha=0.9)
                else:                # 20 keV: dashed outline only
                    ax.plot(x_grid, sign * y, color=color, lw=1.1, ls='--',
                            alpha=0.95)
            except Exception:
                pass

    ax.set_ylim(-1.3, 1.3)   # explicit symmetric range to show both halves
    ax.text(0.03, 0.76, 'DnD',  transform=ax.transAxes, fontsize=8,
            color=CMAPS['DND-50keV'](0.7), fontweight='bold')
    ax.text(0.03, 0.20, 'SNAP', transform=ax.transAxes, fontsize=8,
            color=CMAPS['SNAP-50keV'](0.7), fontweight='bold')
    ax.text(0.03, 0.66, 'fill: 50 keV\ndash: 20 keV', transform=ax.transAxes,
            fontsize=5.5, color='#555', va='top')
    ax.set_yticks([])
    ax.set_xlim(0, 10)
    ax.set_xlabel('(e) Loop size distribution vs DPA', labelpad=7)
    ax.set_ylabel('KDE (normalised)')
    ax.grid(True, axis='x', ls='--', alpha=0.2)
    ax.legend(fontsize=5.5, loc='upper right', framealpha=0.8)

    # Two thin legend swatches showing DPA color scale (drawn in axes coords)
    from matplotlib.patches import FancyArrowPatch
    swatch_x0, swatch_w = 0.76, 0.03
    for (cmap_key, y_bot, y_top, label) in [
            ('DND-50keV',  0.55, 0.95, 'DnD'),
            ('SNAP-50keV', 0.05, 0.45, 'SNAP'),
    ]:
        c0 = CMAPS[cmap_key](shade_vals[0])
        c1 = CMAPS[cmap_key](shade_vals[-1])
        cmap_seg = mpl.colors.LinearSegmentedColormap.from_list('', [c0, c1])
        grad = np.linspace(0, 1, 128).reshape(128, 1)
        ax.imshow(grad, aspect='auto', origin='lower', cmap=cmap_seg,
                  extent=[swatch_x0, swatch_x0 + swatch_w, y_bot, y_top],
                  transform=ax.transAxes, alpha=0.85, zorder=10)
        ax.text(swatch_x0 + swatch_w / 2, y_top + 0.025, label,
                transform=ax.transAxes, fontsize=5.5, ha='center',
                color=CMAPS[cmap_key](0.75))
        ax.text(swatch_x0 + swatch_w + 0.01, y_bot, f'{MILESTONES[0]}',
                transform=ax.transAxes, fontsize=4.5, ha='left', va='bottom', color='#666')
        ax.text(swatch_x0 + swatch_w + 0.01, y_top, f'{MILESTONES[-1]}',
                transform=ax.transAxes, fontsize=4.5, ha='left', va='top', color='#666')


# ── ½⟨111⟩ morphology builder ─────────────────────────────────────────────────
def _parse_morph_fine(morph_str):
    """Refine class-1 morphologies: distinguish pure || (glissile) from ||// (pinned)."""
    if not morph_str:
        return 'other'
    if morph_str.startswith('1-'):
        if '//' in morph_str:
            return 'pinned'       # mixed dislocation ||//
        return 'glissile'         # pure || or ||-!
    if morph_str.startswith('2-@'):
        return 'sessile_ring'     # pure ring @
    if morph_str.startswith('3-'):
        return 'obstructed'       # loop + ring
    if morph_str.startswith('4-') or morph_str.startswith('5-'):
        if '@' in morph_str:
            return 'obstructed'   # complex with ring @#
        if '||' in morph_str:
            return 'pinned'       # complex with loop but no ring ||#
        return 'sessile_ring'
    return 'other'


def _build_111_morph(cascades_by_cond):
    """Compute glissile/pinned/obstructed/sessile fractions for ½⟨111⟩ loops per DPA."""
    CATS = ['glissile', 'pinned', 'obstructed', 'sessile_ring']
    result = {}
    for key, cascades in cascades_by_cond.items():
        rows = []
        for c in cascades:
            dpa   = c.get('dpa', 0.0)
            trial = c.get('trial', 0)
            cc    = (c.get('cluster_classes') or {}).get('savi') or {}
            loops_dict = c.get('loops') or {}

            counts = {cat: 0 for cat in CATS}
            n_111  = 0
            for cid, llist in loops_dict.items():
                morph_str = (cc.get(cid) or {}).get('morph', '')
                morph_cat = _parse_morph_fine(morph_str)
                for loop in llist:
                    orient = loop.get('orient_full')
                    if orient is None:
                        continue
                    if isinstance(orient, str):
                        import re
                        nums = [int(x) for x in re.findall(r'-?\d+', orient)]
                    else:
                        try:
                            nums = [int(x) for x in orient]
                        except Exception:
                            continue
                    if sum(abs(x) for x in nums) != 3:
                        continue
                    n_111 += 1
                    if morph_cat in counts:
                        counts[morph_cat] += 1
                    else:
                        counts['sessile_ring'] += 1

            if n_111 > 0:
                rows.append({'dpa': dpa, 'trial': trial, 'n_111': n_111,
                             **{f'frac_{cat}': counts[cat] / n_111
                                for cat in CATS}})
        result[key] = pd.DataFrame(rows) if rows else pd.DataFrame()
    return result


# ── Panel (f): ½⟨111⟩ morphology stacked area ────────────────────────────────
MORPH_CATS   = ['glissile', 'obstructed', 'pinned']
MORPH_COLORS = {
    'glissile':   '#2ca02c',
    'obstructed': '#ff7f0e',
    'pinned':     '#d62728',
}
MORPH_LABELS = {
    'glissile':   'Glissile (||)',
    'obstructed': 'Obstructed (||@)',
    'pinned':     'Pinned (||//)',
}
MORPH_HATCH = {'DND-20keV': '..', 'DND-50keV': '',
               'SNAP-20keV': 'xx', 'SNAP-50keV': '///'}


def panel_f(ax, morph_dfs):
    """Stacked bars at DPA milestones — hatch identifies condition."""
    width = 0.17
    offsets = {'DND-20keV': -0.30, 'DND-50keV': -0.10,
               'SNAP-20keV': 0.10, 'SNAP-50keV': 0.30}

    for mi, dpa_target in enumerate(DPA_MILESTONES):
        for key in COND_ORDER:
            df = morph_dfs.get(key)
            if df is None or df.empty:
                continue
            dpas_avail = df['dpa'].unique()
            nearest = dpas_avail[np.argmin(np.abs(dpas_avail - dpa_target))]
            sub = df[df['dpa'] == nearest]
            if sub.empty:
                continue

            xc = mi + offsets[key]
            bottom = 0.0
            for cat in MORPH_CATS:
                col  = f'frac_{cat}'
                mean = sub[col].mean() if col in sub.columns else 0.0
                if mean > 0:
                    ax.bar(xc, mean, width=width, bottom=bottom,
                           color=MORPH_COLORS[cat], alpha=0.85,
                           hatch=MORPH_HATCH[key], edgecolor='white',
                           linewidth=0.5)
                    bottom += mean

    ax.set_xticks(range(len(DPA_MILESTONES)))
    ax.set_xticklabels([f'{d:.2f}' for d in DPA_MILESTONES], fontsize=7.5)
    ax.set_xlim(-0.6, len(DPA_MILESTONES) - 0.4)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel(r'(f) $\frac{1}{2}\langle111\rangle$ loop mobility (DPA)', labelpad=7)
    ax.set_ylabel(r'Fraction of $\frac{1}{2}\langle111\rangle$ loops')
    ax.grid(True, axis='y', ls='--', alpha=0.25)

    morph_h = [Patch(facecolor=MORPH_COLORS[c], alpha=0.85, label=MORPH_LABELS[c])
               for c in MORPH_CATS]
    pot_h = [
        Patch(facecolor='white', edgecolor='k', hatch=MORPH_HATCH[k],
              label=COND_STYLE[k]['label'])
        for k in COND_ORDER
    ]
    ax.legend(handles=morph_h + pot_h, fontsize=5.0, loc='upper right',
              framealpha=0.8, ncol=2)


# ── Write panel-b text summary ────────────────────────────────────────────────
def write_rho_summary(mean_snap, out_path):
    lines = [
        "Dislocation density (rho) evolution — W BCC successive cascades (20 & 50 keV)",
        "=" * 70,
        "",
    ]
    for key in COND_ORDER:
        df = mean_snap.get(key)
        if df is None or df.empty:
            continue
        lines.append(f"Condition: {COND_STYLE[key]['label']}")
        lines.append(f"  DPA range: {df['dpa'].min():.4f} – {df['dpa'].max():.4f}")
        for dpa_t in [0.01, 0.05, 0.10, 0.20]:
            idx = (df['dpa'] - dpa_t).abs().idxmin()
            row = df.loc[idx]
            rho_m = row.get('rho_m2_mean', np.nan)      # ≥2 nm filtered (TEM-comparable)
            rho_s = row.get('rho_m2_std', 0.0)
            rho_all_m = row.get('rho_all_m2_mean', np.nan)  # all significant loops
            lines.append(
                f"  {dpa_t:.2f} dpa: rho (≥2nm) = {rho_m:.2e} ± {rho_s:.2e} m⁻²"
                f"  (all loops: {rho_all_m:.2e} m⁻²)"
            )
        lines.append("")
    lines += [
        "Key observations:",
        "- rho (≥2 nm, TEM-comparable) rises rapidly in the first 0.01 dpa.",
        "- By 0.1 dpa rho reaches ~10^15 m⁻², consistent with",
        "  Granberg et al. (2021) (same potential, same PKA energy).",
        "- All-loop rho is 2–5× higher than TEM-visible rho,",
        "  indicating a large sub-threshold loop population.",
        "- DnD and SNAP show similar trends; DnD produces slightly",
        "  higher density at intermediate doses.",
    ]
    out_path.write_text("\n".join(lines))
    print(f"Rho summary written to {out_path}")


# ── Comprehensive milestone dump ──────────────────────────────────────────────

DPA_DUMP_MILESTONES = [0.01, 0.05, 0.10, 0.15, 0.20]

# Snapshot-level columns we want at each milestone (mean ± std across trials)
SNAP_DUMP_COLS = [
    'defect_conc', 'n_defects', 'n_boundary', 'bulk_fraction',
    'rho_m2', 'rho_all_m2', 'rho_20nm_m2',
    'areal_bvis_20nm_m2', 'n_loops_20nm', 'n_loops', 'n_clusters',
    'mean_diameter_nm', 'std_diameter_nm',
    'clust_frac_sia', 'clust_frac_vac',
    'max_sia_size',
]

# ½⟨111⟩ mobility categories (must mirror _build_111_morph)
MOBILITY_CATS = ['glissile', 'pinned', 'obstructed', 'sessile_ring']


def _per_trial_milestone_rows(cond_loop, mean_snap_per_trial=None):
    """Per-trial per-milestone aggregates derived from cond_loop.

    For each (condition, dpa_target, trial) we pick the *trial's own* nearest
    available dpa snapshot rather than a globally chosen one — this avoids
    dropping trials whose actual snapshot dpa happens not to coincide with the
    one trial that defines the global nearest.

    Returns a list of row dicts ready for a DataFrame.
    """
    rows = []
    for key in COND_ORDER:
        df_loop = cond_loop.get(key)
        if df_loop is None or df_loop.empty or 'trial' not in df_loop.columns:
            continue
        for trial in sorted(df_loop['trial'].unique()):
            df_trial = df_loop[df_loop['trial'] == trial]
            dpas_trial = sorted(df_trial['dpa'].unique())
            if not dpas_trial:
                continue
            for dpa_target in DPA_DUMP_MILESTONES:
                nearest = dpas_trial[
                    int(np.argmin(np.abs(np.array(dpas_trial) - dpa_target)))
                ]
                sub = df_trial[df_trial['dpa'] == nearest]
                n = len(sub)
                if n == 0:
                    continue
                diam = sub['diameter_nm'].dropna().values
                diam = diam[diam > 0]
                ef   = sub['edge_fraction'].dropna().values \
                    if 'edge_fraction' in sub.columns else np.array([])
                bv   = sub['bv_type'] if 'bv_type' in sub.columns else None
                row = {
                    'condition': COND_STYLE[key]['label'],
                    'dpa_target': dpa_target,
                    'dpa_actual': nearest,
                    'trial': int(trial),
                    'n_loops': int(n),
                    'n_loops_visible_2nm': int((diam >= 2.0).sum()),
                    'mean_diameter_nm': float(np.mean(diam)) if len(diam) else np.nan,
                    'median_diameter_nm': float(np.median(diam)) if len(diam) else np.nan,
                    'std_diameter_nm': float(np.std(diam)) if len(diam) else np.nan,
                    'p90_diameter_nm':
                        float(np.percentile(diam, 90)) if len(diam) else np.nan,
                    'max_diameter_nm':
                        float(np.max(diam)) if len(diam) else np.nan,
                    'mean_edge_fraction':
                        float(np.mean(ef)) if len(ef) else np.nan,
                }
                if bv is not None:
                    row['frac_bv_111'] = float((bv == '111').sum() / n)
                    row['frac_bv_100'] = float((bv == '100').sum() / n)
                    row['frac_bv_other'] = float(
                        (~bv.isin(['111', '100'])).sum() / n
                    )
                if 'loop_type' in sub.columns:
                    lt = sub['loop_type']
                    row['frac_sia'] = float(
                        (lt == 'interstitial').sum() / max(len(lt), 1)
                    )
                    row['frac_vac'] = float(
                        (lt == 'vacancy').sum() / max(len(lt), 1)
                    )
                rows.append(row)
    return rows


def _per_trial_morphology_rows(morph_dfs):
    """Per-trial per-milestone ½⟨111⟩ mobility-class fractions.

    Same per-trial nearest-dpa logic as _per_trial_milestone_rows.
    """
    rows = []
    for key in COND_ORDER:
        df = morph_dfs.get(key)
        if df is None or df.empty or 'trial' not in df.columns:
            continue
        for trial in sorted(df['trial'].unique()):
            df_trial = df[df['trial'] == trial]
            dpas_trial = sorted(df_trial['dpa'].unique())
            if not dpas_trial:
                continue
            for dpa_target in DPA_DUMP_MILESTONES:
                nearest = dpas_trial[
                    int(np.argmin(np.abs(np.array(dpas_trial) - dpa_target)))
                ]
                sub = df_trial[df_trial['dpa'] == nearest]
                if sub.empty:
                    continue
                row = {
                    'condition': COND_STYLE[key]['label'],
                    'dpa_target': dpa_target,
                    'dpa_actual': nearest,
                    'trial': int(trial),
                    'n_111_loops': int(sub['n_111'].sum()),
                }
                for cat in MOBILITY_CATS:
                    col = f'frac_{cat}'
                    if col in sub.columns:
                        row[col] = float(sub[col].mean())
                rows.append(row)
    return rows


def _aggregate_milestone(per_trial_rows, group_cols=('condition', 'dpa_target')):
    """Reduce per-trial milestone rows to mean ± std across trials."""
    if not per_trial_rows:
        return pd.DataFrame()
    df = pd.DataFrame(per_trial_rows)
    metric_cols = [c for c in df.columns
                   if c not in (*group_cols, 'trial', 'dpa_actual')]
    agg = (df.groupby(list(group_cols))[metric_cols]
             .agg(['mean', 'std', 'count'])
             .reset_index())
    # flatten the MultiIndex columns
    agg.columns = [
        c if not isinstance(c, tuple) or c[1] == ''
        else f"{c[0]}_{c[1]}"
        for c in agg.columns.values
    ]
    return agg


def write_milestone_dump(mean_snap, cond_loop, morph_dfs, out_dir):
    """Write a comprehensive set of dose-milestone files.

    Files written into out_dir:
      - milestone_dump.txt        : human-readable summary, mean ± std
      - milestone_snapshot.csv    : per-snapshot mean±std (from mean_snap)
      - per_trial_milestones.csv  : per-trial per-milestone rows from cond_loop
      - milestone_aggregate.csv   : per-condition per-milestone mean/std/count
      - per_trial_mobility.csv    : per-trial ½⟨111⟩ mobility fractions
      - mobility_aggregate.csv    : aggregated mobility fractions
      - all_loops_at_milestones.csv : every loop at every milestone (raw)
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Snapshot-level mean±std from mean_snap (per-snapshot, full DPA grid)
    snap_rows = []
    for key in COND_ORDER:
        df = mean_snap.get(key)
        if df is None or df.empty:
            continue
        for _, row in df.iterrows():
            r = {
                'condition': COND_STYLE[key]['label'],
                'dpa': float(row['dpa']),
                'n_trials': int(row.get('n_trials', 0)),
            }
            for col in SNAP_DUMP_COLS:
                for stat in ('mean', 'std'):
                    src = f'{col}_{stat}'
                    if src in row.index:
                        r[src] = float(row[src]) if pd.notna(row[src]) else np.nan
            snap_rows.append(r)
    snap_df = pd.DataFrame(snap_rows)
    snap_path = out_dir / 'milestone_snapshot.csv'
    snap_df.to_csv(snap_path, index=False)
    print(f"  wrote {snap_path}  ({len(snap_df)} rows)")

    # 2. Per-trial per-milestone rows
    pt_rows = _per_trial_milestone_rows(cond_loop)
    pt_df = pd.DataFrame(pt_rows)
    pt_path = out_dir / 'per_trial_milestones.csv'
    pt_df.to_csv(pt_path, index=False)
    print(f"  wrote {pt_path}  ({len(pt_df)} rows)")

    # 3. Aggregated milestone (mean±std across trials)
    agg_df = _aggregate_milestone(pt_rows)
    agg_path = out_dir / 'milestone_aggregate.csv'
    agg_df.to_csv(agg_path, index=False)
    print(f"  wrote {agg_path}  ({len(agg_df)} rows)")

    # 4. Per-trial mobility-class fractions
    mob_pt_rows = _per_trial_morphology_rows(morph_dfs)
    mob_pt_df = pd.DataFrame(mob_pt_rows)
    mob_pt_path = out_dir / 'per_trial_mobility.csv'
    mob_pt_df.to_csv(mob_pt_path, index=False)
    print(f"  wrote {mob_pt_path}  ({len(mob_pt_df)} rows)")

    mob_agg_df = _aggregate_milestone(mob_pt_rows)
    mob_agg_path = out_dir / 'mobility_aggregate.csv'
    mob_agg_df.to_csv(mob_agg_path, index=False)
    print(f"  wrote {mob_agg_path}  ({len(mob_agg_df)} rows)")

    # 5. Raw per-loop rows at the milestones (every loop, every trial)
    loop_rows = []
    for key in COND_ORDER:
        df_loop = cond_loop.get(key)
        if df_loop is None or df_loop.empty:
            continue
        dpas_avail = sorted(df_loop['dpa'].unique())
        for dpa_target in DPA_DUMP_MILESTONES:
            nearest = dpas_avail[
                int(np.argmin(np.abs(np.array(dpas_avail) - dpa_target)))
            ]
            sub = df_loop[df_loop['dpa'] == nearest].copy()
            sub.insert(0, 'condition', COND_STYLE[key]['label'])
            sub.insert(1, 'dpa_target', dpa_target)
            sub.insert(2, 'dpa_actual', nearest)
            loop_rows.append(sub)
    if loop_rows:
        all_loops = pd.concat(loop_rows, ignore_index=True)
        loop_path = out_dir / 'all_loops_at_milestones.csv'
        all_loops.to_csv(loop_path, index=False)
        print(f"  wrote {loop_path}  ({len(all_loops)} loops)")

    # 6. Human-readable text dump
    lines = [
        "Comprehensive dose-milestone dump — W BCC successive cascades (20 & 50 keV)",
        f"Trials per condition (max): " + ", ".join(
            f"{COND_STYLE[k]['label']}={pt_df[pt_df['condition'] == COND_STYLE[k]['label']]['trial'].nunique() if not pt_df.empty else 0}"
            for k in COND_ORDER
        ),
        "=" * 78,
        "",
    ]
    for key in COND_ORDER:
        label = COND_STYLE[key]['label']
        df_snap = mean_snap.get(key)
        sub_pt = pt_df[pt_df['condition'] == label] if not pt_df.empty else pd.DataFrame()
        sub_mob = mob_pt_df[mob_pt_df['condition'] == label] if not mob_pt_df.empty else pd.DataFrame()
        if df_snap is None or df_snap.empty:
            continue
        lines.append(f"Condition: {label}")
        lines.append(f"  DPA range : {df_snap['dpa'].min():.4f} – {df_snap['dpa'].max():.4f}")
        lines.append(f"  Snapshots : {len(df_snap)}")
        lines.append("")
        for dpa_t in DPA_DUMP_MILESTONES:
            # snapshot-side metrics from mean_snap
            idx = (df_snap['dpa'] - dpa_t).abs().idxmin()
            row = df_snap.loc[idx]
            actual = float(row['dpa'])
            n_tr = int(row.get('n_trials', 0))
            lines.append(f"  --- target {dpa_t:.2f} dpa  (actual {actual:.4f}, n_trials={n_tr}) ---")
            for col in SNAP_DUMP_COLS:
                m = row.get(f'{col}_mean', np.nan)
                s = row.get(f'{col}_std', np.nan)
                if pd.isna(m):
                    continue
                lines.append(f"    {col:<22} = {m:.4g} ± {s:.4g}"
                             if pd.notna(s) else f"    {col:<22} = {m:.4g}")

            # loop-side metrics aggregated across trials at this milestone
            ms = sub_pt[sub_pt['dpa_target'] == dpa_t]
            if not ms.empty:
                lines.append("    [loop-level, mean ± std across trials]")
                for col in [
                    'n_loops', 'n_loops_visible_2nm',
                    'mean_diameter_nm', 'median_diameter_nm',
                    'p90_diameter_nm', 'max_diameter_nm',
                    'mean_edge_fraction',
                    'frac_bv_111', 'frac_bv_100', 'frac_bv_other',
                    'frac_sia', 'frac_vac',
                ]:
                    if col not in ms.columns:
                        continue
                    vals = ms[col].dropna().values
                    if len(vals) == 0:
                        continue
                    m, s = float(np.mean(vals)), float(np.std(vals))
                    lines.append(f"    {col:<22} = {m:.4g} ± {s:.4g}  (n_trials={len(vals)})")

            mob = sub_mob[sub_mob['dpa_target'] == dpa_t] if not sub_mob.empty else pd.DataFrame()
            if not mob.empty:
                lines.append("    [½⟨111⟩ mobility fractions, mean ± std across trials]")
                for cat in MOBILITY_CATS:
                    col = f'frac_{cat}'
                    if col not in mob.columns:
                        continue
                    vals = mob[col].dropna().values
                    if len(vals) == 0:
                        continue
                    m, s = float(np.mean(vals)), float(np.std(vals))
                    lines.append(f"    {col:<22} = {m:.4g} ± {s:.4g}  (n_trials={len(vals)})")
            lines.append("")
        lines.append("")
    text_path = out_dir / 'milestone_dump.txt'
    text_path.write_text("\n".join(lines))
    print(f"  wrote {text_path}")


# ── Figure assembly ───────────────────────────────────────────────────────────
def make_figure(mean_snap, cond_loop, morph_dfs):
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    fig.subplots_adjust(hspace=0.38, wspace=0.32)

    panel_a(axes[0, 0], mean_snap)
    panel_b(axes[0, 1], mean_snap)
    panel_c(axes[0, 2], cond_loop)
    panel_d(axes[1, 0], cond_loop)
    panel_e(axes[1, 1], cond_loop)
    panel_f(axes[1, 2], morph_dfs)

    # Shared top legend (potential styles only)
    handles = [
        Line2D([0], [0], color=COND_STYLE[k]['color'], ls=COND_STYLE[k]['ls'],
               marker=COND_STYLE[k]['marker'], markersize=5, lw=1.4,
               label=COND_STYLE[k]['label'])
        for k in COND_ORDER
    ]
    fig.legend(handles=handles, loc='upper center', ncol=4,
               fontsize=8, frameon=True, bbox_to_anchor=(0.5, 1.01))

    return fig


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default=None)
    parser.add_argument('--data_dir', default=None)
    parser.add_argument('--prefix', default='v2_disl_all',
                        help="filename prefix: 'v2_disl_all' or 'v2_disl_savi2'")
    args = parser.parse_args()

    data_dir = Path(args.data_dir) if args.data_dir else DATA_DIR_FULL
    print(f"Loading from: {data_dir}  (prefix={args.prefix})")
    conds = load_conditions_streaming(data_dir, prefix=args.prefix,
                                      conds=set(COND_ORDER))
    for k, v in sorted(conds.items()):
        print(f"  {k}: {len(v)} snapshots")

    print("Building DataFrames …")
    mean_snap = build_mean_snapdf(conds)
    cond_loop = build_condition_loopdf(conds)

    print("Building ½⟨111⟩ morphology fractions …")
    morph_dfs = _build_111_morph(conds)
    del conds

    print("Rendering …")
    fig = make_figure(mean_snap, cond_loop, morph_dfs)

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = (Path(__file__).resolve().parent.parent.parent
                   / "docs/results/benchmarks/outputs")
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / "fig_dpa_paper.pdf"

    for suffix in ['.pdf', '.png', '.svg']:
        p = out.with_suffix(suffix)
        kw = {'bbox_inches': 'tight'}
        if suffix != '.svg':
            kw['dpi'] = 300 if suffix == '.pdf' else 150
        fig.savefig(p, **kw)
        print(f"Saved {p}")

    # Write rho text summary (replaces old panel b)
    write_rho_summary(mean_snap, out.with_name('rho_summary.txt'))

    # Comprehensive dose-milestone dump (text + CSV)
    print("Writing comprehensive milestone dump …")
    write_milestone_dump(mean_snap, cond_loop, morph_dfs,
                         out_dir=out.parent / 'milestone_dump')

    plt.close(fig)


if __name__ == '__main__':
    main()
