"""Defect-property trade-offs of DND-BN, SNAP and the RHEA NEP (CMS submission figure).

DND-BN and SNAP values are copied from the tables of the MLIP study
(~/naina/kanad-related/mlip_study/paper/tables: tab_vacancy, tab_sia;
EAM-DND = DND-BN, SNAP-WT = SNAP). RHEA NEP (Byggmastar 2026, nep-RHEA-large) values were
computed with the same battery blocks (r1_motifs.run, vacloop_suite.block_vacancies);
raw output in potential_props_rhea9_nep.json; E_f vacancy and E_f <111>
from the relaxed-lattice defects block (fast_suite), as in the MLIP tables: potential_props_rhea9_nep_fastsuite.json. Signed error is (potential - DFT)/tolerance,
with the tolerances of that study. Run in the kanad micromamba env.
"""
from pathlib import Path
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/wmddpa-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / 'CMS_submission' / 'figs'

# label, DFT, tolerance (abs), DND-BN, SNAP, RHEA NEP
ROWS = [
    ('Vacancy', r'$E_f$ vacancy',                          3.31, 0.30, 3.56, 3.23, 3.335),
    ('Vacancy', r'$V_2$ 1NN binding',                     -0.09, 0.30, 0.60, 0.54, 0.376),
    ('Vacancy', r'$V_6$ compact binding',                  2.44, 0.30, 6.38, 5.36, 4.167),
    ('Interstitial', r'$E_f$ $\langle111\rangle$ SIA',     10.34, 0.30, 9.55, 9.74, 11.126),
    ('Interstitial', r'$\langle100\rangle$–$\langle111\rangle$ gap', 2.02, 0.30, 2.12, 1.15, 0.677),
    ('Interstitial', r'$\langle110\rangle$–$\langle111\rangle$ gap', 0.28, 0.15, 0.48, 0.08, 0.267),
    ('Interstitial', r'$\langle100\rangle$ platelet penalty, $n$=4', 9.76, 0.25 * 9.76, 10.40, 4.99, 9.237),
    ('C15', 'C15 ring above compact pair',                 5.59, 0.25 * 5.59, 3.96, -0.17, 6.966),
]
POTS = [('DND-BN', '#1565C0', 'o'), ('SNAP', '#C62828', '^'), ('RHEA NEP', '#2E7D32', 'D')]
XMAX = 5.0


def main():
    plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9,
                         'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5,
                         'legend.fontsize': 8.5, 'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig, ax = plt.subplots(figsize=(6.7, 4.1))
    n = len(ROWS)
    y = np.arange(n)[::-1].astype(float)
    ax.axvspan(-1, 1, color='#E8E8E8', zorder=0, lw=0)
    ax.axvline(0, color='#888888', lw=0.8, zorder=1)
    offs = [0.27, 0.0, -0.27]
    for (name, col, mk), dy in zip(POTS, offs):
        for yi, row in zip(y, ROWS):
            ref, tol = row[2], row[3]
            v = row[4 + [p[0] for p in POTS].index(name)]
            e = (v - ref) / tol
            xe = np.clip(e, -XMAX, XMAX)
            ax.plot([0, xe], [yi + dy] * 2, color=col, lw=0.9, alpha=0.5, zorder=2)
            ax.plot(xe, yi + dy, marker=mk, color=col, ms=5, ls='none', zorder=3,
                    mfc=col if abs(e) <= XMAX else 'white', mew=1.1)
            if abs(e) > XMAX:
                ax.text(xe + (0.18 if e > 0 else -0.18), yi + dy, f'{e:.1f}', color=col,
                        fontsize=8.5, va='center', ha='left' if e > 0 else 'right')
    groups = [r[0] for r in ROWS]
    for i in range(1, n):
        if groups[i] != groups[i - 1]:
            ax.axhline((y[i] + y[i - 1]) / 2, color='#777777', lw=0.9, zorder=1)
    for i, yi in enumerate(y):
        if i % 2 == 0:
            ax.axhspan(yi - 0.5, yi + 0.5, color='#F5F5F5', lw=0, zorder=-1)
    ax.set_yticks(y)
    ax.set_yticklabels([r[1] for r in ROWS])
    ax.set_ylim(y[-1] - 0.5, y[0] + 0.5)
    ax.set_xlim(-XMAX - 1.6, XMAX + 1.6)
    ax.set_xticks(range(-5, 6))
    ax.set_xlabel('(potential $-$ DFT) / tolerance')
    ax.text(0, y[0] + 0.6, 'within tolerance', ha='center', va='bottom',
            fontsize=8.5, color='#555555')
    handles = [plt.Line2D([0], [0], marker=mk, color=col, ls='none', ms=5, label=name)
               for name, col, mk in POTS]
    fig.legend(handles=handles, loc='upper center', ncol=3, frameon=False,
               bbox_to_anchor=(0.52, 1.04))
    ax.grid(True, axis='x', ls='--', lw=0.6, alpha=0.5)
    ax.set_axisbelow(True)
    for suffix in ['pdf', 'png']:
        fig.savefig(OUT / f'fig_potentials.{suffix}', bbox_inches='tight',
                    pad_inches=.04, dpi=300)
    plt.close(fig)


if __name__ == '__main__':
    main()
