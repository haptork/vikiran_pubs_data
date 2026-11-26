"""Graphical abstract for the CMS submission (13 x 5 in, 300 dpi).

Left: two contrasting microstructures cropped from figs/Fig8.png.
Middle: schematic of boundary vs interior defects in a loop.
Right: total (dotted) vs boundary (solid) defects with TGS points, from the cached
case means (new_plots/paper_figs/dfs_cache.pkl). Run in the kanad env.
"""
from pathlib import Path
import os
import pickle
os.environ.setdefault('MPLCONFIGDIR', '/tmp/wmddpa-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
SUB = HERE / 'CMS_submission'
CACHE = HERE.parent / 'new_plots' / 'paper_figs' / 'dfs_cache.pkl'
N_ATOMS = 2_000_000
STYLE = {'DND-20keV': ('#5E97D1', '--', 'DND-BN 20 keV'), 'DND-50keV': ('#1565C0', '-', 'DND-BN 50 keV'),
         'SNAP-20keV': ('#E57373', '--', 'SNAP 20 keV'), 'SNAP-50keV': ('#C62828', '-', 'SNAP 50 keV')}
TGS_X = [0.001, 0.003, 0.01, 0.02, 0.03, 0.06, 0.1]
TGS_Y = [0.00025, 0.0007, 0.00125, 0.00155, 0.0018, 0.0019, 0.00225]
INK = '#1A2430'
BOUND = '#E08E0B'


def crop(img, box):
    return np.asarray(img.crop(box))


def snapshot(ax, arr, title, sub, col):
    ax.imshow(arr)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor(col); s.set_linewidth(1.6)
    ax.set_title(title, fontsize=10.5, color=col, fontweight='bold', pad=3)
    ax.text(0.5, -0.04, sub, transform=ax.transAxes, ha='center', va='top', fontsize=9, color=INK)


def schematic(ax):
    ax.set_xlim(-1.25, 1.25); ax.set_ylim(-1.45, 1.3); ax.set_aspect('equal'); ax.axis('off')
    pts = []
    for i in range(-6, 7):
        for j in range(-6, 7):
            x, y = (i + 0.5 * (j % 2)) * 0.16, j * 0.14
            if x * x / 0.95 + y * y / 0.62 <= 1.0:
                pts.append((x, y))
    pts = np.array(pts)
    r = np.sqrt(pts[:, 0] ** 2 / 0.95 + pts[:, 1] ** 2 / 0.62)
    edge = r > 0.78
    ax.scatter(*pts[~edge].T, s=34, c='#9AA3AD', edgecolors='none', zorder=2)
    ax.scatter(*pts[edge].T, s=40, c=BOUND, edgecolors='none', zorder=3)
    ax.text(0, 1.18, 'Loop / cluster', ha='center', fontsize=10, color=INK, fontweight='bold')
    ax.text(0, -1.02, 'boundary defects:\nloop perimeters,\ncluster surfaces', ha='center', va='top',
            fontsize=9, color=BOUND, fontweight='bold')
    ax.text(0, 0.0, 'interior', ha='center', va='center', fontsize=9.5, color='white', fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.2', fc='#5A6673', ec='none'))


def curves(ax, ms):
    ax.axvspan(0.085, 0.3, color='#9467bd', alpha=0.10, lw=0, zorder=0)
    ax.text(0.16, 0.00035, 'TGS, TEM,\nPAS saturate', ha='center', va='bottom', fontsize=8.5, color='#6A4C93')
    ax.fill_between([0.05, 0.3], 0.0013, 0.0027, color='#2E7D32', alpha=0.13, lw=0, zorder=0)
    for k, (c, ls, lab) in STYLE.items():
        d = ms[k]
        d = d[d['dpa'] > 0]
        ax.plot(d['dpa'], d['n_defects_mean'] / N_ATOMS, color=c, ls=':', lw=1.4, alpha=0.75)
        ax.plot(d['dpa'], d['n_boundary_mean'] / N_ATOMS, color=c, ls=ls, lw=2.0, label=lab)
    ax.plot(TGS_X, TGS_Y, 'x', color='black', ms=7, mew=2, zorder=5, label='TGS (experiment)')
    ax.set_xscale('log'); ax.set_xlim(8e-4, 0.3); ax.set_ylim(0, 0.0088)
    ax.set_xlabel('Dose (dpa)', fontsize=9.5)
    ax.set_ylabel('Defects per atom', fontsize=9.5)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v * 1e3:g}'))
    ax.text(0.0, 1.01, r'$\times10^{-3}$', transform=ax.transAxes, fontsize=8.5, va='bottom')
    ax.tick_params(labelsize=8.5)
    ax.grid(True, which='major', ls='--', alpha=0.3)
    ax.annotate('Total defects:\nkeep growing,\n3.4$\\times$ spread', xy=(0.17, 0.0062), xytext=(0.0012, 0.0053),
                fontsize=9, color='#B6402A', fontweight='bold', va='center',
                arrowprops=dict(arrowstyle='->', color='#B6402A', lw=1.3))
    ax.annotate('Boundary defects:\nsaturate in one band\nthat contains TGS', xy=(0.05, 0.0023), xytext=(0.0012, 0.0036),
                fontsize=9, color='#2E7D32', fontweight='bold', va='center',
                arrowprops=dict(arrowstyle='->', color='#2E7D32', lw=1.3))
    ax.legend(loc='upper left', ncol=2, fontsize=7.5, frameon=False, handlelength=2.2, columnspacing=1.0)


def main():
    with CACHE.open('rb') as fh:
        ms, _, _ = pickle.load(fh)
    img = Image.open(SUB / 'figs' / 'Fig8.png').convert('RGB')
    dnd = crop(img, (2050, 1215, 3045, 2170))     # DND-BN 50 keV, 0.2 dpa
    snap = crop(img, (2965, 40, 3925, 995))       # SNAP 20 keV, 0.1 dpa

    fig = plt.figure(figsize=(13, 5))
    fig.text(0.5, 0.965, 'Tungsten under successive cascades: what saturates, and does it match experiment?',
             ha='center', va='top', fontsize=14, fontweight='bold', color=INK)
    a1 = fig.add_axes([0.015, 0.20, 0.19, 0.64])
    a2 = fig.add_axes([0.215, 0.20, 0.19, 0.64])
    snapshot(a1, dnd, 'DND-BN (EAM)', 'large dislocation loops', '#1565C0')
    snapshot(a2, snap, 'SNAP (ML)', 'many small C15-like rings', '#C62828')
    fig.text(0.21, 0.87, '2 potentials × 2 PKA energies × 5 runs, up to 0.2 dpa: very different damage',
             ha='center', fontsize=9.5, color=INK, style='italic')

    a3 = fig.add_axes([0.425, 0.20, 0.15, 0.64])
    schematic(a3)
    fig.text(0.50, 0.87, 'Graph-based morphology', ha='center', fontsize=9.5, color=INK, style='italic')

    a4 = fig.add_axes([0.635, 0.20, 0.355, 0.64])
    curves(a4, ms)
    fig.text(0.81, 0.87, 'Converges for EAM and ML potentials at 20 and 50 keV', ha='center', fontsize=9.5,
             color=INK, style='italic')

    for x0, x1 in ((0.405, 0.43), (0.578, 0.615)):
        fig.add_artist(FancyArrowPatch((x0, 0.52), (x1, 0.52), transform=fig.transFigure,
                                       arrowstyle='simple,head_width=10,head_length=10', color='#9AA3AD'))

    fig.add_artist(FancyBboxPatch((0.03, 0.025), 0.94, 0.085, transform=fig.transFigure,
                                  boxstyle='round,pad=0.005,rounding_size=0.01', fc='#EEF5EE', ec='#2E7D32', lw=1.2))
    fig.text(0.5, 0.068, 'Boundary defects (at the TGS level) and cluster density saturate near 0.1 dpa, '
             'while total defects and loop sizes keep growing.\nInvariance to PKA energy supports dpa as the dose '
             'metric; invariance to the potential makes the result robust.',
             ha='center', va='center', fontsize=10, color=INK)
    fig.savefig(SUB / 'graphical_abstract.png', dpi=300)
    fig.savefig(SUB / 'graphical_abstract.pdf')
    plt.close(fig)


if __name__ == '__main__':
    main()
